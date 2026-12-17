"""Generate gun-off access hypotheses from current body and nozzle geometry.
These point-cloud scores order candidates only. All motion needs full CAD checks.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def surface_samples(verts,faces,centers,radius,step):
    for start in range(0,len(faces),25000):
        batch=verts[faces[start:start+25000]]
        lo,hi=batch.min(axis=1),batch.max(axis=1)
        mask=np.zeros(len(lo),bool)
        for c in centers:
            d=np.maximum(np.maximum(lo-c,c-hi),0.)
            mask|=(d*d).sum(1)<radius**2
        sub=batch[mask]
        if not len(sub):continue
        # Bisect the longest triangle side, including long sparse sheet sections.
        while len(sub):
            lengths=np.sum((sub-np.roll(sub,-1,axis=1))**2,axis=2)
            large=lengths.max(1)>step**2
            if not large.all():yield sub[~large].mean(1)
            if not large.any():break
            i=np.argmax(lengths[large],axis=1)
            x,y,z=sub[large][np.arange(len(i))[:,None],(i[:,None]+np.arange(3))%3].transpose(1,0,2)
            mid=(x+y)/2
            sub=np.vstack([np.stack((x,mid,z),1),np.stack((mid,y,z),1)])
def reduce_pts(groups,step):
    parts=[]
    for v in groups:
        if len(v):
            _,idx=np.unique(np.floor(v/step).astype('i4'),axis=0,return_index=True)
            parts.append(v[idx])
    return np.vstack(parts)

def local_tree(center,clouds,radius):
    """Build the local index from body surface samples in station coordinates."""
    parts=[]
    for pts in clouds:
        for start in range(0,len(pts),50000):
            v=pts[start:start+50000]
            near=v[np.sum((v-center)**2,1)<radius**2]
            if not len(near):continue
            _,index=np.unique(np.floor((near-center)/.004).astype('i4'),axis=0,return_index=True)
            parts.append(near[index])
    return cKDTree(np.vstack(parts)) if parts else None

def envelope(xyz,tri):
    # Cross sections infer a sparse tool centreline and body radius from supplied CAD.
    samples=reduce_pts(surface_samples(xyz,tri,[xyz.mean(0)],2.,.008),.004)
    bins=np.arange(xyz[:,2].min()+.009,xyz[:,2].max(),.016)
    centers=[];radii=[]
    for z in bins:
        group=samples[np.abs(samples[:,2]-z)<.0081]
        if len(group)<3:continue
        lo=group.min(0);hi=group.max(0)
        mid=(lo+hi)*.5
        centers.append(mid)
        radii.append(max(.007,np.min((hi-lo)[:2])*.5))
    return np.array(centers),np.array(radii)
def corridors(center,tree,nt=128):
    # Rank unobstructed rays of the tool shaft. Keep spatially distinct cones.
    i=np.arange(nt)+.5;z=1-2*i/nt
    h=np.sqrt(1-z*z);angle=i*np.pi*(3-np.sqrt(5))
    axes=np.array([h*np.cos(angle),h*np.sin(angle),z]).T
    lengths=np.linspace(.065,.58,29)
    gap=tree.query(center+axes[:,None]*lengths[None,:,None],distance_upper_bound=.095)[0]
    score=np.minimum(.09,gap)-np.interp(lengths,[.065,.18,.34,.58],[.018,.012,.05,.03])
    chosen=[]
    for j in np.argsort(-np.minimum(.01,score).mean(axis=1)):
        if any(d@axes[j]>.85 for d in chosen):continue
        chosen.append(axes[j])
        if len(chosen)==5:break
    return chosen
def ranked_orientations(pts,tree,tools,prior,body,radii,*,available):
    mid=pts.mean(0)
    axes=corridors(mid,tree)
    axes.insert(0,-prior[:3,2])
    stock=[]
    for t,arm in tools.items():
        shifted=body-arm.physical_tip-arm.virtual_extension_m*arm.spray_axis
        def residual(R):
            v=pts[:,None,:]+shifted@R.T
            dist=tree.query(v,distance_upper_bound=.12)[0]
            return np.minimum(0.,dist-radii-.008).ravel()
        for d in axes:
            if not available():return sorted(stock,key=lambda row:row["cost"]+.002*row["turn"])
            x=prior[:3,0]-d*(d@prior[:3,0])
            if np.linalg.norm(x)<1e-8:x=prior[:3,1]-d*(d@prior[:3,1])
            x/=np.linalg.norm(x)
            B=np.column_stack((x,np.cross(-d,x),-d))
            rolls=[B@Rotation.from_rotvec([0.,0.,a]).as_matrix() for a in np.arange(8)*np.pi/4]
            seed=min(rolls,key=lambda R:np.linalg.norm(residual(R)))
            def penalty(rv):
                R=Rotation.from_rotvec(rv).as_matrix()@seed
                return np.r_[residual(R),rv*.002]
            rot=least_squares(penalty,np.zeros(3),max_nfev=22).x
            R=Rotation.from_rotvec(rot).as_matrix()@seed
            score=float(np.linalg.norm(residual(R)))
            stock.append(dict(tool=t,R=R.tolist(),cost=score,axis=(R@arm.spray_axis).tolist(),turn=Rotation.from_matrix(R.T@prior[:3,:3]).magnitude()))
    return sorted(stock,key=lambda x:x['cost']+.002*x['turn'])

def project_target(arm,R,q,target):
    lo,hi=arm.axis_bounds.T
    def residual(v):
        T=arm.transforms(v)[-1]@arm.mount
        p=T[:3,3]+T[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)
        return np.r_[10.*(p-target),.09*Rotation.from_matrix(T[:3,:3]@R.T).as_rotvec(),.003*(v-q)]
    opt=least_squares(residual,np.clip(q,lo,hi),bounds=(lo,hi),max_nfev=55)
    T=arm.transforms(opt.x)[-1]@arm.mount
    return opt.x,float(np.linalg.norm(arm.process_point(opt.x)[0]-target)),float(Rotation.from_matrix(T[:3,:3]@R.T).magnitude())

def projected_curves(points,orientations,arms,initial,*,available,position_tol_m=.0005):
    """Solve from either end, always restore original source order before returning."""
    for suggestion in orientations:
        t=suggestion['tool']
        for robot,arm_map in arms.items():
            if not available():return
            if t not in arm_map:continue
            arm=arm_map[t]
            lo,hi=arm.axis_bounds.T
            seed=np.clip(initial[robot],lo,hi)
            R=np.asarray(suggestion['R'])
            for reverse in (True,False):
                states=[]
                q=seed
                for point in (points[::-1] if reverse else points):
                    if not available():return
                    q,error,turn=project_target(arm,R,q,point)
                    if error>position_tol_m:break
                    states.append((q.tolist(),error,turn))
                if not states or len(states)!=len(points):continue
                if reverse:states.reverse()
                yield dict(robot_id=robot,tool_symbol=t,reverse_search=reverse,
                           q7=[x[0] for x in states],max_position_error_m=max(x[1] for x in states),
                           max_tool_rotation_error_rad=max(x[2] for x in states),
                           orientation_score=suggestion['cost'],accepted=False)


def alternate_arm_entries(row,arms,initial,points,*,available):
    """Re-solve the same world tool poses within each eligible carriage interval."""
    tool=row['tool_symbol'];origin=row['robot_id']
    source=arms[origin][tool]
    for rid,ports in arms.items():
        if rid==origin or tool not in ports:continue
        arm=ports[tool]
        lo,hi=arm.axis_bounds.T
        shared=np.allclose(source.base_zero,arm.base_zero) and source.rail_sign==arm.rail_sign
        for reverse in (True,False):
            path=[]
            for i in (reversed(range(len(points))) if reverse else range(len(points))):
                if not available():return
                ref=np.asarray(row['q7'][i])
                R=(source.transforms(ref)[-1]@source.mount)[:3,:3]
                start=path[-1] if path else np.clip(ref if shared else initial[rid],lo,hi)
                q,error,turn=project_target(arm,R,np.asarray(start),points[i])
                if not (error<=.0005 and turn<=np.deg2rad(3.) and np.all((lo<=q)&(q<=hi))):break
                path.append(q.tolist())
            if len(path)!=len(points):continue
            if reverse:path.reverse()
            yield dict(robot_id=rid,tool_symbol=tool,q7=path,reverse_search=reverse,
                       projected_from_robot=origin,accepted=False)


def from_current_surfaces(geometry,points,targets,ports,prior,*,available,max_checks):
    """Form retry seeds only from the current body, endpoints and registered axes."""
    points=np.asarray(points,float)
    if max_checks<1 or not available():return {},[]
    rid=prior['robot_id'];t=prior['tool_symbol']
    if rid not in {p['robot_id']for p in targets} or t not in ports:return {},[]
    geometry.ensure_body()
    mesh=geometry.full_geometry
    part=next(p for p in mesh.parts if p.name==geometry.geometry_module.TOOL)
    body,radii=envelope(*part.mesh)
    center=points.mean(0)
    radius=max(.72,float(np.max(np.linalg.norm(body,axis=1)))+.15)+float(np.max(np.linalg.norm(points-center,axis=1)))
    groups={}
    for bucket in mesh.vehicle:
        gap=np.maximum(np.maximum(bucket.lo-center,center-bucket.hi),0.)
        if gap@gap>radius**2:continue
        groups.setdefault(id(bucket.vertices),[]).append(bucket)
    def samples():
        for buckets in groups.values():
            if not available():return
            b=buckets[0]
            faces=b.faces[np.unique(np.concatenate([u.face_ids for u in buckets]))]
            for pts in surface_samples(b.vertices,faces,[center],radius,.008):
                if not available():return
                yield pts
    tree=local_tree(center,samples(),radius)
    if tree is None or not available():return {},[]
    ref=geometry.arm(rid,t)
    arms={p['robot_id']:{port:geometry.arm(p['robot_id'],port)for port in ports}for p in targets}
    # Limit the same-posture initialization to robots with identical registered bases.
    initial={}
    for p in targets:
        r=p['robot_id'];arm=arms[r][t]
        shared=np.allclose(arm.base_zero,ref.base_zero)and arm.rail_sign==ref.rail_sign
        initial[r]=prior['q7'] if shared else p['seed_q7']
    rotations=ranked_orientations(points,tree,arms[rid],ref.tool(prior['q7']),body,radii,available=available)
    proposals={};checks=[]
    def candidates():
        for row in projected_curves(points,rotations,arms,initial,available=available):
            yield row
            r=row['robot_id'];port=row['tool_symbol']
            if len(checks)>=max_checks:return
            if proposals.get(r,{}).get(port,{}).get('q7')!=row['q7'][0]:continue
            other={k:v for k,v in arms.items() if k==r or port not in proposals.get(k,{})}
            if len(other)>1:
                yield from alternate_arm_entries(row,other,initial,points,available=available)
    for row in candidates():
        robot=row['robot_id'];tool=row['tool_symbol']
        if tool in proposals.get(robot,{}):continue
        q=row['q7'][0]
        if len(checks)>=max_checks or not available():break
        z=geometry.check_static(robot,tool,q)
        checks.append(dict(robot_id=robot,tool_symbol=tool,source_u=0.,rail_m=q[0],valid=bool(z['valid']),
            position_error_m=float(np.linalg.norm(arms[robot][tool].process_point(q)[0]-points[0])),
            body_scenarios=z['body_scenarios'],self_pair=z.get('limiting_self_parts'),surface_projected=True,
            projected_from_robot=row.get('projected_from_robot')))
        if z['valid']:
            proposals.setdefault(robot,{})[tool]=dict(q7=q,entry_source_u=0.,predicted_error_m=checks[-1]['position_error_m'],
                reoriented_after_contact=True,both_endpoints_checked=False,surface_projected=True,
                reverse_search=row['reverse_search'],geometry_inherited=False,
                projected_from_robot=row.get('projected_from_robot'))
    return proposals,checks
