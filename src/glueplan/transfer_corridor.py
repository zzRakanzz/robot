"""Reconstruct a valve-off entry on the other side of the current workpiece.

Source motions supply a guide only. A target stroke keeps its own coordinates,
knot order and allowed owners. No input here is a route from an earlier job.
"""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from .opening_modes import dry_indices
from .opposite_entry import _mirror_trace
from .rail_seeds import follow_target
from .reflected_seeds import reflected_neighbors
from .route_recovery import recover_trip

_SCALE=np.array([1.5,1.,1.,1.,.45,.55,.35])


def _fit_links(a,x,dy,dz,*,target=None):
    # A rail and six moving joints. Translate the long link at both ends,
    # and preserve the jet point. Once attached to the curve, fit the actual
    # target in the vehicle frame, retaining the link reference as a soft cost.
    shift=np.array([0.,dy,dz])
    lo,hi=a.axis_bounds.T
    def pose(q):
        c=a.transforms(q)
        piv=np.array([t[:3,:3]@u+t[:3,3]for t,u in zip(c,a.pivots)])
        axes=np.array([t[:3,:3]@u for t,u in zip(c,a.axes)])
        pts=np.array([piv[2],piv[4],a.process_point_from_chain(c)[0]])
        J=np.zeros((3,3,7))
        J[:,0,0]=a.rail_sign
        for i,k in enumerate((2,4,6)):
            J[i,:,1:k+1]=np.cross(axes[:k],pts[i]-piv[:k]).T
        return pts,J.reshape(9,7)
    p=np.array(x,copy=True)
    src,J=pose(p)
    ref=src+shift
    if target is not None:ref[-1]=target
    D=np.diag([.003]*4+[.005,.004,.009])
    weights=np.repeat([.22,1.,1. if target is None else 64.],3)
    for i in range(6 if target is not None else 3):
        if i:src,J=pose(p)
        err=(ref-src).ravel()
        A=J.T*weights
        dq=np.linalg.solve(A@J+D,A@err+D@(x-p))
        p=np.clip(p+np.clip(dq,-.12,.12),lo,hi)
    return follow_target(a,p,target) if target is not None else p


def _guide_pairs(paths,curves,pending,arms,plane,allowed):
    donors={e['task']:(r,e) for r,p in paths.items() for e in p['events']
            if e['phase']=='glue' and e['task'] in curves}
    pairs=defaultdict(list)
    for d,k,s in reflected_neighbors(curves,donors,pending,centre_y=plane,radius=.18):
        src,e=donors[s]
        t=e['tool']
        if (src,t) not in arms:continue
        a=arms[src,t]
        if getattr(a,'joint_count',None)!=6:continue
        p=paths[src]
        ts=p['time_s']
        i,j=ts.index(e['start']),ts.index(e['end'])
        q=np.asarray(p['q7'][i:j+1])
        for dest in sorted(paths):
            if dest==src or (dest,t) not in arms:continue
            if allowed is not None and dest not in allowed[k]:continue
            b=arms[dest,t]
            if (a.base_zero[1,3]-plane)*(b.base_zero[1,3]-plane)>=0:continue
            if not b.rail_sign:continue
            test=_mirror_trace(q,a,b)
            if test is None:continue
            if np.min(abs(test[:,0]-np.clip(test[:,0],*b.axis_bounds[0])))>.05:continue
            pairs[src,dest].append((d,k,s,i,j,t))
    return sorted(pairs.items(),key=lambda row:-len(row[1]))


def _refine_bridge(samples,valid,lo,hi):
    """Reinsert a bend removed by a rejected shortcut, in source order."""
    kept=[]
    stack=[(lo,hi)]
    while stack:
        i,j=stack.pop()
        x,y=samples[i],samples[j]
        n=max(10,int(np.ceil(max(abs(y-x)/np.array([.012]+[.018]*6)))))
        if all(valid(x+(k/n)*(y-x)) for k in sorted(range(1,n),key=lambda k:abs(k-n/2))):
            kept.append(j)
            continue
        if j<=i+1:return None
        delta=(y-x)*_SCALE
        off=(samples[i+1:j]-x)*_SCALE
        err=np.linalg.norm(off-np.outer(np.clip(off@delta/(delta@delta+1e-20),0,1),delta),axis=1)
        mid=next((i+1+k for k in np.argsort(-err)[:5] if valid(samples[i+1+k])),None)
        if mid is None:return None
        stack.extend(((mid,j),(i,mid)))
    return kept


def _shorten(trace,valid):
    i=0
    cuts=[]
    while i<len(trace)-1:
        for j in range(len(trace)-1,i,-1):
            if not valid(trace[j]):continue
            if all(valid(trace[i]+f*(trace[j]-trace[i])) for f in (.5,.25,.75,.1,.9,.375,.625,.875,.125)):
                cuts.append(j)
                i=j
                break
        else:return None
    return cuts


def _options(paths,curves,arms,src,dst,neighbors,plane):
    source,recipient=paths[src],paths[dst]
    ids=dry_indices(recipient)
    if not len(ids):return
    tree=cKDTree(np.array(recipient['q7'])[ids]*_SCALE)
    ref=next(e['tool'] for e in source['events'] if e['phase']=='glue')
    if (dst,ref) not in arms or (src,ref) not in arms:ref=neighbors[0][-1]
    a,b=arms[src,ref],arms[dst,ref]
    q=np.asarray(source['q7'])
    mirrored=_mirror_trace(q,a,b)
    if mirrored is None:return
    y=np.clip(mirrored,*b.axis_bounds.T)
    delta=(2*plane-a.base_zero[1,3]-b.base_zero[1,3],a.base_zero[2,3]-b.base_zero[2,3])
    phase=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(y,axis=0)*_SCALE,axis=1))]
    sampled=np.unique(np.r_[np.searchsorted(phase,np.arange(0,phase[-1],.055)),len(y)-1])
    guide=np.array([_fit_links(b,y[i],*delta) for i in sampled])
    cost,h=tree.query(guide*_SCALE)
    if min(cost)>.28:return
    options=[]
    trees={}
    for d,k,s,i,j,t in neighbors:
        if s not in trees:
            xyz=np.array([arms[src,t].process_point(x)[0] for x in q[i:j+1]])
            xyz[:,1]=2*plane-xyz[:,1]
            trees[s]=cKDTree(xyz)
        for n in (0,len(curves[k])-1):
            gap,m=trees[s].query(curves[k][n])
            end=i+m
            stretch=abs(phase[sampled]-phase[end])
            gain=np.where(cost<=.28,cost+stretch*.14,np.inf)
            u=np.argmin(gain)
            score=gain[u]+3*gap+d+.3*stretch[u]
            options.append((score,k,s,n,end,u,t))
    @lru_cache(maxsize=8192)
    def fitted(i):
        # With the valve closed the guide belongs to the carrier, not to an
        # outlet. Use one joint sequence across the fixed nozzle assembly.
        return _fit_links(b,y[i],*delta)
    for score,k,s,n,end,u,t in sorted(options):
        if not np.array_equal(arms[dst,t].mount,b.mount):continue
        yield k,s,n,t,score,int(ids[h[u]]),int(sampled[u]),int(end),y,delta,sampled,guide,fitted


def _approach(start,end,anchor,goal,sampled,guide,fitted,clear):
    way=np.flatnonzero((sampled>=min(start,end)) & (sampled<=max(start,end)) & (sampled!=end))
    if end<start:way=way[::-1]
    cuts=_shorten([anchor,*guide[way],goal],clear)
    if cuts is None:return
    step=1 if end>=start else -1
    trace=np.array([anchor,*[fitted(i) for i in range(start,end+step,step)],goal])
    marks=[0,*[1+abs(int(sampled[way[j-1]])-start) for j in cuts[:-1]],len(trace)-1]
    if any(not clear(trace[i])for i in marks[1:-1]):return
    via=[]
    for i,j in zip(marks,marks[1:]):
        part=_refine_bridge(trace,clear,i,j)
        if part is None:return
        via.extend(part)
    return trace[via[:-1]].tolist(),len(via)-len(cuts)


def corridor_trials(paths,curves,pending,arms,clearance,duration,*,plane,allowed,limit,progress=None):
    """Yield only complete static trips. The reservation layer checks peers."""
    if plane is None or limit<=0 or not pending:return
    tried=set()
    remaining=limit*8
    for (src,dst),neighbors in _guide_pairs(paths,curves,pending,arms,plane,allowed):
        for k,s,n,t,score,i,start,end,y,delta,sampled,guide,fitted in _options(
                paths,curves,arms,src,dst,neighbors,plane):
            if k in tried:continue
            if remaining<=0:return
            remaining-=1
            a=arms[dst,t]
            def safe(x):return clearance(dst,t,x)
            def valid(x):return safe(x)>=.001
            q=_fit_links(a,y[end],*delta,target=curves[k][n])
            if q is None or not valid(q):continue
            entry=_approach(start,end,np.asarray(paths[dst]['q7'][i]),q,sampled,guide,fitted,valid)
            if entry is None:continue
            via,bends=entry
            tried.add(k)
            seed=dict(robot=dst,tool=t,q=q.tolist(),goal=n,index=i,approach_path=via)
            row=dict(task=k,robot=dst,tool=t,donor=s,source_robot=src,restored_bends=bends)
            if progress:progress(dict(row,stage='corridor_probe'))
            trial=recover_trip(k,curves[k],paths[dst],a,seed,safe,
                    lambda x,z,on:duration(dst,t,x,z,on),anchors=0,
                    clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
            if progress:progress(dict(row,stage='corridor_result',result=trial['stage'],
                                      blocked_u=trial.get('feedback',{}).get('blocked_u')))
            if trial['stage']=='static_pass':yield trial
            if len(tried)>=limit:return

def restore_entries(fleet,curves,arms,clearance,duration,pose,distance,*,plane,allowed,
                    limit,forecast=None,air_duration=None,progress=None):
    from .fleet_repair import retry_peer_conflicts
    trips=list(corridor_trials(fleet['paths'],curves,fleet['pending'],arms,clearance,duration,
                               plane=plane,allowed=allowed,limit=limit,progress=progress))
    if not trips:return fleet
    return retry_peer_conflicts(fleet,trips,pose,distance,forecast=forecast,limit=limit,
                                qualified_air_duration=air_duration,arms=arms)
