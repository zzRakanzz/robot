"""Exact original-triangle BVHs cached by outward-expanded robot part boxes.

Only triangle models are cached. Every pose is queried again against native
robot surface triangles. Each lookup independently verifies that all faces
relevant to the original part AABB occur in the expanded-box cached subset.
No native geometry is imported here; the source module/object are supplied.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter
from threading import RLock
import math

import numpy as np
from oriented_body_bounds import projected_box_lower_bounds


CACHE_RESOURCE_PROFILES = {
    'bounded_local': (300000,256),
    'balanced_local': (1500000,1024),
    'isolated_server_cpu': (6000000,4096),
}


class FaceCoverageError(ValueError):
    """The proposed cached model did not contain every original relevant face."""


def expanded_grid_bounds(lo,hi,grid_m=.05):
    """Finite outward enclosure, including negative and near-grid doubles.

    The integer lattice is canonical. One outward floating ULP on each computed
    lattice boundary ensures conversion back to doubles never shrinks a box.
    A final containment correction handles division/multiplication rounding.
    """
    lo=np.asarray(lo,dtype=float);hi=np.asarray(hi,dtype=float)
    if lo.shape!=(3,)or hi.shape!=(3,)or not np.isfinite(lo).all()or not np.isfinite(hi).all()or np.any(lo>hi):
        raise ValueError('Finite ordered 3D AABB bounds are required')
    if not math.isfinite(grid_m)or grid_m<=0:raise ValueError('Grid spacing must be positive and finite')
    scaled_lo=lo/grid_m;scaled_hi=hi/grid_m
    if not np.isfinite(scaled_lo).all()or not np.isfinite(scaled_hi).all()or np.any(abs(scaled_lo)>2**50)or np.any(abs(scaled_hi)>2**50):
        raise ValueError('AABB is outside the supported exact integer grid range')
    low=[math.floor(float(v))for v in scaled_lo];high=[math.ceil(float(v))for v in scaled_hi]
    for axis in range(3):
        while np.nextafter(float(low[axis])*grid_m,-np.inf)>lo[axis]:low[axis]-=1
        while np.nextafter(float(high[axis])*grid_m,np.inf)<hi[axis]:high[axis]+=1
    expanded_lo=np.nextafter(np.asarray(low,float)*grid_m,-np.inf)
    expanded_hi=np.nextafter(np.asarray(high,float)*grid_m,np.inf)
    if not (np.all(expanded_lo<=lo)and np.all(expanded_hi>=hi)):
        raise FaceCoverageError('Outward quantization failed to enclose the original box')
    return expanded_lo,expanded_hi,tuple(low+high)


@dataclass
class _Entry:
    model:object
    object:object
    packed_mask:np.ndarray
    face_count:int
    triangle_count:int
    expanded_lo:np.ndarray
    expanded_hi:np.ndarray


class _Lease:
    def __init__(self,cache,key,entry,*,cache_hit,transient=False,original_relevant_faces=0):
        self.cache=cache;self.key=key;self._entry=entry
        self.object=None if entry is None else entry.object
        self.triangle_count=0 if entry is None else entry.triangle_count
        self.cache_hit=cache_hit;self.transient=transient
        self.original_relevant_faces=original_relevant_faces;self.closed=False

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):self.release()
    def release(self):
        if self.closed:return
        with self.cache._lock:
            self.cache._active_leases-=1
            if self.transient:self.cache._transient_current-=self.triangle_count
            self.object=None;self._entry=None;self.closed=True


class ExpandedSubsetBVHCache:
    """Shared bounded single-worker LRU of exact source-triangle FCL models.

    Oversized subsets are temporary, never retained. A lease must finish before
    another lookup, making retained/transient peak accounting unambiguous.
    Triangle-AABB metadata has a separate bounded LRU with the same face budget
    and at most 256 buckets; no whole-car duplicate triangle array is created.
    """
    def __init__(self,geometry_module,geometry,source_hash,*,max_triangles=300000,max_models=256,grid_m=.05,
                 resource_profile='bounded_local'):
        if not isinstance(source_hash,str)or not source_hash:raise ValueError('A bound source scene hash is required')
        if type(max_triangles)is not int or max_triangles<1 or type(max_models)is not int or max_models<1:
            raise ValueError('Positive integer model and triangle budgets are required')
        if resource_profile not in CACHE_RESOURCE_PROFILES:
            raise ValueError('An explicitly registered cache resource profile is required')
        triangle_ceiling,model_ceiling=CACHE_RESOURCE_PROFILES[resource_profile]
        if max_triangles>triangle_ceiling or max_models>model_ceiling:
            raise ValueError('Cache limits exceed the selected resource profile')
        if not math.isfinite(grid_m)or grid_m<=0:raise ValueError('Positive finite grid spacing is required')
        self.module=geometry_module;self.geometry=geometry;self.source_hash=source_hash
        self.max_triangles=max_triangles;self.max_models=max_models;self.grid_m=float(grid_m)
        self.resource_profile=resource_profile
        self._entries=OrderedDict();self._boxes=OrderedDict();self._resident=0;self._box_resident=0
        self._lock=RLock();self._active_leases=0;self._transient_current=0
        self.hits=self.misses=self.evictions=self.model_builds=self.coverage_checks=self.missing_faces=0
        self.superset_hits=0
        self.peak_resident_triangles=self.peak_resident_models=self.peak_transient_triangles=0
        self.peak_total_model_triangles=self.transient_builds=self.empty_original_queries=0
        self.cold_build_s=self.triangle_box_build_s=self.coverage_check_s=0.
        self.box_hits=self.box_misses=self.box_evictions=self.peak_box_triangles=0

    def _triangle_boxes(self,index):
        if index in self._boxes:
            self.box_hits+=1;self._boxes.move_to_end(index);return self._boxes[index]
        started=perf_counter();self.box_misses+=1;bucket=self.geometry.vehicle[index]
        n=len(bucket.face_ids);lo=np.empty((n,3),float,order='F');hi=np.empty_like(lo)
        for start in range(0,n,65536):
            ids=bucket.face_ids[start:start+65536]
            triangles=bucket.vertices[bucket.faces[ids]]
            lo[start:start+len(ids)]=triangles.min(axis=1);hi[start:start+len(ids)]=triangles.max(axis=1)
        lo.flags.writeable=False;hi.flags.writeable=False;self.triangle_box_build_s+=perf_counter()-started
        if n<=self.max_triangles:
            while self._boxes and (self._box_resident+n>self.max_triangles or len(self._boxes)>=self.max_models):
                _,removed=self._boxes.popitem(last=False);self._box_resident-=len(removed[0]);self.box_evictions+=1
            self._boxes[index]=(lo,hi);self._box_resident+=n
            self.peak_box_triangles=max(self.peak_box_triangles,self._box_resident)
        return lo,hi

    @staticmethod
    def _mask(triangle_lo,triangle_hi,lo,hi,margin):
        separation=np.maximum(0.,np.maximum(triangle_lo-hi,lo-triangle_hi))
        # This is exactly the source adapter's squared AABB selection test.
        return np.einsum('ij,ij->i',separation,separation)<=margin**2

    def _coverage(self,entry,original_mask):
        started=perf_counter();self.coverage_checks+=1
        stored=np.unpackbits(entry.packed_mask,count=entry.face_count,bitorder='little').astype(bool)
        missing=original_mask&~stored;count=int(np.count_nonzero(missing));self.missing_faces+=count
        self.coverage_check_s+=perf_counter()-started
        if count:raise FaceCoverageError(f'Expanded cached subset omitted {count} original cap-relevant faces')

    def _evict(self):
        _,entry=self._entries.popitem(last=False);self._resident-=entry.triangle_count;self.evictions+=1

    def _build(self,index,mask,expanded_lo,expanded_hi):
        started=perf_counter();bucket=self.geometry.vehicle[index]
        selected_faces=bucket.faces[bucket.face_ids[mask]]
        vertex_ids,local_faces=np.unique(selected_faces,return_inverse=True)
        coordinates=np.ascontiguousarray(bucket.vertices[vertex_ids],dtype=np.float64)
        faces=np.ascontiguousarray(local_faces.reshape(-1,3),dtype=np.int32)
        model=self.module._bvh(coordinates,faces)
        obj=self.module.fcl.CollisionObject(model)
        packed=np.packbits(mask,bitorder='little');packed.flags.writeable=False
        entry=_Entry(model,obj,packed,len(mask),int(np.count_nonzero(mask)),expanded_lo,expanded_hi)
        self.model_builds+=1;self.cold_build_s+=perf_counter()-started;return entry

    def acquire(self,bucket_id,lo,hi,cap_m,guard_m=None,*,face_groups=None):
        with self._lock:
            if self._active_leases:raise RuntimeError('Finish the previous subset lease before the next single-worker lookup')
            if type(bucket_id)is not int or not 0<=bucket_id<len(self.geometry.vehicle):raise ValueError('Invalid original bucket index')
            guard=self.module.NUMERICAL_GUARD_M if guard_m is None else guard_m
            if not math.isfinite(cap_m)or cap_m<=0 or not math.isfinite(guard)or guard<0:
                raise ValueError('Finite positive cap and finite nonnegative guard are required')
            margin=float(cap_m+guard+1e-8)
            if not math.isfinite(margin):raise ValueError('Distance margin overflow')
            lo=np.asarray(lo,float);hi=np.asarray(hi,float)
            expanded_lo,expanded_hi,lattice=expanded_grid_bounds(lo,hi,self.grid_m)
            bucket=self.geometry.vehicle[bucket_id]
            key=(self.source_hash,bucket_id,bucket.name,lattice,self.grid_m,float(cap_m),float(guard))
            whole_bucket=False
            if face_groups is None:
                triangle_lo,triangle_hi=self._triangle_boxes(bucket_id)
                original_mask=self._mask(triangle_lo,triangle_hi,lo,hi,margin)
            else:
                group_ids,nearby=face_groups
                original_mask=nearby[group_ids]
                # Dense regions fluctuate by a handful of leaves at each pose.
                # Keep one stable superset only if three such models fit.
                if (10000<=len(group_ids)<=self.max_triangles//3 and
                        np.count_nonzero(nearby)*4>=len(nearby)):
                    whole_bucket=True
                    nearby=np.ones_like(nearby)
                # A union of full spatial leaves is independent of the position
                # that requested it. Coverage is still checked on every hit.
                key=(self.source_hash,bucket_id,bucket.name,'leaf',np.packbits(nearby).tobytes())
            relevant=int(np.count_nonzero(original_mask))
            if not relevant:
                self.empty_original_queries+=1;self.coverage_checks+=1;self._active_leases+=1
                return _Lease(self,key,None,cache_hit=False,original_relevant_faces=0)
            # A nearby pose can require fewer leaves of the same CAD bucket.
            # Keep the smallest covering model and verify its face mask below.
            if face_groups is not None and key not in self._entries:
                bits=int.from_bytes(key[-1],'little')
                limit=2*bits.bit_count()
                for candidate in reversed(self._entries):
                    if candidate[1]!=bucket_id or candidate[3]!='leaf':
                        continue
                    previous=int.from_bytes(candidate[-1],'little')
                    size=previous.bit_count()
                    if size<=limit and (bits & previous)==bits:
                        key=candidate
                        limit=size-1
                if key in self._entries:
                    self.superset_hits+=1
            if key in self._entries:
                entry=self._entries[key];self._coverage(entry,original_mask)
                self._entries.move_to_end(key);self.hits+=1;self._active_leases+=1
                return _Lease(self,key,entry,cache_hit=True,original_relevant_faces=relevant)
            self.misses+=1
            expanded_mask=(self._mask(triangle_lo,triangle_hi,expanded_lo,expanded_hi,margin)
                           if face_groups is None else original_mask)
            if whole_bucket:
                expanded_mask=np.ones_like(original_mask)
            count=int(np.count_nonzero(expanded_mask))
            # Check before allocating a BVH, so a coverage failure cannot cause
            # an unverified or incomplete geometric model to be queried.
            missing=original_mask&~expanded_mask;self.coverage_checks+=1
            absent=int(np.count_nonzero(missing));self.missing_faces+=absent
            if absent:raise FaceCoverageError(f'Quantized enclosure omitted {absent} original relevant faces')
            if count>self.max_triangles:
                while self._entries:self._evict()
                entry=self._build(bucket_id,expanded_mask,expanded_lo,expanded_hi)
                self.transient_builds+=1;self._transient_current=count
                self.peak_transient_triangles=max(self.peak_transient_triangles,count)
                self.peak_total_model_triangles=max(self.peak_total_model_triangles,self._resident+count)
                self._active_leases+=1
                return _Lease(self,key,entry,cache_hit=False,transient=True,original_relevant_faces=relevant)
            while self._entries and (self._resident+count>self.max_triangles or len(self._entries)>=self.max_models):self._evict()
            entry=self._build(bucket_id,expanded_mask,expanded_lo,expanded_hi)
            self._entries[key]=entry;self._resident+=count
            self.peak_resident_triangles=max(self.peak_resident_triangles,self._resident)
            self.peak_resident_models=max(self.peak_resident_models,len(self._entries))
            self.peak_total_model_triangles=max(self.peak_total_model_triangles,self._resident)
            self._active_leases+=1
            return _Lease(self,key,entry,cache_hit=False,original_relevant_faces=relevant)

    def clear(self):
        with self._lock:
            if self._active_leases:raise RuntimeError('Cannot clear while an exact model lease is active')
            self._entries.clear();self._resident=0;self._boxes.clear();self._box_resident=0

    def diagnostics(self):
        return dict(source_scene_hash=self.source_hash,grid_m=self.grid_m,max_triangles=self.max_triangles,max_models=self.max_models,
            resource_profile=self.resource_profile,
            hit=self.hits,superset_hits=self.superset_hits,miss=self.misses,evict=self.evictions,model_builds=self.model_builds,
            resident_triangles=self._resident,resident_models=len(self._entries),
            peak_resident_triangles=self.peak_resident_triangles,peak_resident_models=self.peak_resident_models,
            transient_builds=self.transient_builds,transient_triangles=self._transient_current,
            peak_transient_triangles=self.peak_transient_triangles,peak_total_model_triangles=self.peak_total_model_triangles,
            cold_build_s=self.cold_build_s,coverage_checks=self.coverage_checks,missing_faces=self.missing_faces,
            empty_original_queries=self.empty_original_queries,active_leases=self._active_leases,
            triangle_box_build_s=self.triangle_box_build_s,coverage_check_s=self.coverage_check_s,
            triangle_box_cache_hit=self.box_hits,triangle_box_cache_miss=self.box_misses,triangle_box_cache_evict=self.box_evictions,
            resident_triangle_box_faces=self._box_resident,peak_triangle_box_faces=self.peak_box_triangles,
            original_triangle_vertices_unchanged=True,model_cache_only=True,cached_distance_observations=0,
            value_semantics='capped_lower_bound; original surface queries are required for each pose')


def triangle_enclosures(vertices,faces,leaf_count,*,with_groups=False):
    """Partition by centres, enclose all three vertices even for long faces."""
    points=np.asarray(vertices)[faces]
    low=points.min(axis=1)
    high=points.max(axis=1)
    centers=(low+high)*.5
    indices=np.arange(len(faces))
    ranges=[(0,len(indices))]
    while len(ranges)<leaf_count:
        children=[]
        for start,end in ranges:
            block=indices[start:end]
            if len(block)<2:
                children.append((start,end))
                continue
            values=centers[block]
            axis=np.argmax(np.ptp(values,axis=0))
            mid=len(block)//2
            block[:]=block[np.argpartition(values[:,axis],mid)]
            children.extend(((start,start+mid),(start+mid,end)))
        if len(ranges)==len(children):break
        ranges=children
    splits=[a for a,b in ranges]
    lo=np.minimum.reduceat(low[indices],splits,axis=0)
    hi=np.maximum.reduceat(high[indices],splits,axis=0)
    boxes=((lo+hi)*.5,(hi-lo)*.5)
    if not with_groups:return boxes
    group_ids=np.empty(len(indices),dtype=np.min_scalar_type(len(splits)-1))
    group_ids[indices]=np.repeat(np.arange(len(splits),dtype=group_ids.dtype),np.diff(splits+[len(indices)]))
    return boxes,group_ids


def placed_enclosures(boxes,transform):
    center,half=boxes
    R=transform[:3,:3]
    world=center@R.T+transform[:3,3]
    radius=half@np.abs(R.T)
    # Account for signed cancellation in the rigid transform.
    pad=64*np.finfo(float).eps*(1.+np.abs(center)@np.abs(R.T)+np.abs(transform[:3,3])+radius)
    return world,radius+pad


def separated_enclosures(placed,body,margin):
    """Discard only if every box pair has an axis gap beyond the search cap."""
    a,ra=placed
    b,rb=body
    eps=64*np.finfo(float).eps
    gap=np.abs(a[:,None,:]-b)-ra[:,None,:]-rb
    guard=eps*(1.+np.max(np.abs(b))+np.max(rb)+np.max(np.abs(a))+np.max(ra))
    return not np.any(np.all(gap<=margin+guard,axis=2))


def triangle_hierarchy(vertices,faces,*,with_groups=False):
    """Group adjacent leaves of the same spatial split, including short tails."""
    (c,h),group_ids=triangle_enclosures(vertices,faces,256,with_groups=True)
    # The extra slots in a short final group repeat its last real box.
    indices=np.minimum(np.arange(((len(c)+7)//8)*8),len(c)-1)
    lower=(c-h)[indices].reshape(-1,8,3).min(axis=1)
    upper=(c+h)[indices].reshape(-1,8,3).max(axis=1)
    tree=(((lower+upper)*.5,(upper-lower)*.5),(c[indices],h[indices]))
    return (tree,group_ids) if with_groups else tree


def nearby_leaves(placed,body,margin):
    """Reject only when all potentially close parent pairs have separated leaves."""
    (a,ra),(p,rp)=placed
    (b,rb),(q,rq)=body
    guard=128*np.finfo(float).eps*(1.+np.max(np.abs(a))+np.max(ra)+np.max(np.abs(b))+np.max(rb))
    limit=margin+guard
    delta=np.abs(a[:,None,:]-b)-ra[:,None,:]-rb
    i,j=np.nonzero(np.all(delta<=limit,axis=2))
    keep=np.zeros(len(q),dtype=bool)
    if not len(i):return keep
    if len(i)>128:return None
    px=p.reshape(-1,8,3)[i,:,None,:]
    qx=q.reshape(-1,8,3)[j,None,:,:]
    gap=np.abs(px-qx)-rp.reshape(-1,8,3)[i,:,None,:]-rq.reshape(-1,8,3)[j,None,:,:]
    candidates=np.any(np.all(gap<=limit,axis=3),axis=1)
    # Multiple moving boxes may touch the same stationary parent.
    np.logical_or.at(keep.reshape(-1,8),j,candidates)
    return keep


class ExpandedSubsetBodySurfaces:
    """Source-compatible exact surface checks using the shared expanded LRU."""
    def __init__(self,module,geometry,cap_m,cache):
        if not math.isfinite(cap_m)or cap_m<=0:raise ValueError('Finite positive body cap is required')
        if cache.geometry is not geometry or cache.module is not module:raise ValueError('The shared cache belongs to another source geometry/module')
        self.module=module;self.geometry=geometry;self.cap=float(cap_m);self.cache=cache
        self.contact=module.fcl.CollisionRequest(num_max_contacts=1,enable_contact=False)
        self.distance=module.fcl.DistanceRequest(enable_nearest_points=False,enable_signed_distance=False)
        self.calls=self.hull_queries=self.surface_queries=0;self.wall_s=0.
        self.AABB_candidates=self.projected_exclusions=0;self.projected_bound_wall_s=0.
        self._robot_boxes={};self._body_boxes=OrderedDict()
        self.cluster_tests=self.cluster_exclusions=0

    def clearance(self,pose):
        started=perf_counter();module=self.module;guard=module.NUMERICAL_GUARD_M
        self.calls+=1;best=self.cap;witness=None
        try:
            for part in pose.parts:
                lower=np.linalg.norm(np.maximum(0.,np.maximum(self.geometry._lo-part.hi,part.lo-self.geometry._hi)),axis=1)
                indices=np.flatnonzero(lower<=best+guard+1e-8)
                self.AABB_candidates+=len(indices)
                if len(indices)and part.part is not None and part.transform is not None:
                    tick=perf_counter()
                    projected=projected_box_lower_bounds(part.part.lo,part.part.hi,part.transform,
                        self.geometry._lo[indices],self.geometry._hi[indices])
                    selected=projected<=best+guard+1e-8
                    self.projected_exclusions+=int(np.sum(~selected));indices=indices[selected]
                    self.projected_bound_wall_s+=perf_counter()-tick
                placed=None
                mesh=getattr(part.part,'mesh',None)
                if len(indices) and mesh is not None and part.transform is not None:
                    cached=self._robot_boxes.get(part.name)
                    if cached is None or cached[0] is not mesh:
                        cached=(mesh,triangle_hierarchy(*mesh))
                        self._robot_boxes[part.name]=cached
                    placed=tuple(placed_enclosures(boxes,part.transform) for boxes in cached[1])
                for index in indices:
                    face_groups=None
                    if placed is not None:
                        if index not in self._body_boxes:
                            bucket=self.geometry.vehicle[index]
                            self._body_boxes[index]=triangle_hierarchy(
                                bucket.vertices,bucket.faces[bucket.face_ids],with_groups=True)
                            if len(self._body_boxes)>256:self._body_boxes.popitem(last=False)
                        self._body_boxes.move_to_end(index)
                        self.cluster_tests+=1
                        tree,groups=self._body_boxes[index]
                        nearby=nearby_leaves(placed,tree,best+guard+1e-8)
                        if nearby is not None:
                            if not nearby.any():
                                self.cluster_exclusions+=1
                                continue
                            face_groups=(groups,nearby)
                    with self.cache.acquire(int(index),part.lo,part.hi,self.cap,guard,face_groups=face_groups)as lease:
                        if lease.object is None:continue
                        body=lease.object
                        try:
                            self.hull_queries+=1;hull=self.geometry._narrow_distance(part.obj,body)
                            if not np.isfinite(hull):raise ValueError('Nonfinite expanded-subset hull rejection distance')
                            if hull>best+guard:continue
                            surface=part.surface_obj()
                            if surface is None:raise ValueError('Original robot surface triangles are missing')
                            self.surface_queries+=1
                            if module.fcl.collide(surface,body,self.contact,module.fcl.CollisionResult()):
                                return 0.,(part.name,self.geometry.vehicle[int(index)].name),'surface_contact'
                            gap=float(module.fcl.distance(surface,body,self.distance,module.fcl.DistanceResult()))
                            if not np.isfinite(gap)or gap<=guard:
                                return 0.,(part.name,self.geometry.vehicle[int(index)].name),'numerically_unresolved'
                            guarded=max(0.,gap-guard)
                            if guarded<best:best,witness=guarded,(part.name,self.geometry.vehicle[int(index)].name)
                        finally:body=None
            return best,witness,'separated'
        finally:self.wall_s+=perf_counter()-started

    def diagnostics(self):
        return dict(body_calls=self.calls,hull_rejection_queries=self.hull_queries,exact_surface_queries=self.surface_queries,
            AABB_candidate_pairs=self.AABB_candidates,projected_excluded_pairs=self.projected_exclusions,
            cluster_tests=self.cluster_tests,cluster_exclusions=self.cluster_exclusions,
            projected_bound_wall_s=self.projected_bound_wall_s,
            body_wall_s=self.wall_s,capped_lower_bound_m=self.cap,cached_distance_observations=0,
            cache=self.cache.diagnostics())
