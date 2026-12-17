"""Extend a current-run process trace to another nearby curve."""
import hashlib
import json
import numpy as np
from .rail_seeds import follow_target
from .reflected_seeds import reflected_seeds


def trace_proposals(mode, source, target, curve, *, reflect=False,
                    centre_y=0., spacing=.012, radius=.16, roll_count=3,
                    allow_joint_reach=False):
    """Project new targets from a nearby process. Keep the new task's order.

    All proposals require separate FK, timing, body, self and fleet checks.
    """
    from scipy.spatial import cKDTree
    p=np.asarray(curve,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if arc[-1]<=0 or spacing<=0:
        raise ValueError('Nonzero curve and positive spacing required')
    knots=np.unique(np.r_[arc,np.linspace(0.,arc[-1],int(np.ceil(arc[-1]/spacing))+1)])
    refs=np.column_stack([np.interp(knots,arc,v) for v in p.T])
    old=np.asarray(mode['process']['q7'],float)
    xyz=np.array([source.process_point(x)[0] for x in old])
    if reflect:
        xyz[:,1]=2*centre_y-xyz[:,1]
    dist,indices=cKDTree(xyz).query(refs)
    if dist.max()>radius:
        return
    start=int(dist.argmin())
    parent=old[indices[start]]
    if reflect:
        seeds=reflected_seeds(source,target,parent,refs[start],centre_y=centre_y)
    elif source is not target and (source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)>0:
        # Project the target TCP onto the receiving carriage's own rail.
        # This only proposes an IK seed. No donor command is accepted as evidence.
        lo,hi=np.asarray(target.axis_bounds).T
        if parent.shape!=lo.shape:return
        seed=np.clip(parent,lo,hi)
        point,_,jac,_=target.point_and_jacobian(seed)
        direction=jac[:,0]
        length2=float(direction@direction)
        if length2>0:
            seed[0]=np.clip(seed[0]+(refs[start]-point)@direction/length2,lo[0],hi[0])
        residual=refs[start]-target.process_point(seed)[0]
        gap=float(np.linalg.norm(residual))
        if gap>radius:
            if not allow_joint_reach:return
            # Estimate how far the revolute joints can compensate at the rail
            # stop. The original curve proximity filter remains unchanged.
            _,_,jac,_=target.point_and_jacobian(seed)
            gradient=(residual/gap)@jac[:,1:]
            room=np.where(gradient>=0,hi[1:]-seed[1:],seed[1:]-lo[1:])
            reach=float(np.abs(gradient)@np.minimum(room,.17))
            if gap>radius+reach:return
        seeds=[follow_target(target,seed,refs[start])]
    else:
        seeds=[follow_target(target,parent,refs[start])]
    for rank,q0 in enumerate(seeds):
        if rank>=roll_count:
            break
        if q0 is None:
            continue
        q={start:q0}
        for j in [*range(start-1,-1,-1),*range(start+1,len(refs))]:
            prev=q[j+1 if j<start else j-1]
            y=follow_target(target,prev,refs[j])
            if y is None or np.max(abs(y-prev))>.17:
                break
            q[j]=y
        if len(q)!=len(refs):
            continue
        trace=np.array([q[j]for j in range(len(refs))])
        yield dict(distance=float(dist.max()),source_index=int(indices[start]),
                   target_index=start,reflected=bool(reflect),roll_rank=rank,
                   process=dict(source_u=(knots/arc[-1]).tolist(),q7=trace.tolist()))


def local_starts(mode, arms, curve, *, radius=.20):
    """Use partial overlap. Recompute the outlet and rail at the target knot."""
    from scipy.spatial import cKDTree
    r=mode['robot']
    source=arms[r,mode['tool']]
    q=np.asarray(mode['process']['q7'],float)
    line=np.asarray(curve,float)
    xyz=np.array([source.process_point(x)[0] for x in q])
    d,indices=cKDTree(xyz).query(line)
    if d.min()>radius:
        return
    closest=int(indices[d.argmin()])
    for h in sorted({closest,0,len(q)-1,len(q)//2}):
        for (robot,t),target in arms.items():
            if robot!=r:
                continue
            point=target.process_point(q[h])[0]
            j=int(np.argmin(np.linalg.norm(line-point,axis=1)))
            shifts=[0.]
            if hasattr(target,'rail_sign') and target.rail_sign:
                shifts.append((line[j,0]-point[0])/target.rail_sign)
            for shift in shifts:
                z=q[h].copy()
                z[0]=np.clip(z[0]+shift,*target.axis_bounds[0])
                seed=follow_target(target,z,line[j])
                if seed is not None:
                    yield dict(robot=r,tool=t,donor=mode['task'],q=seed.tolist(),goal=j,
                               cost=float(np.linalg.norm(seed-q[h])))


def reflected_starts(mode, arms, curve, *, centre_y, radius, owners=None):
    """Match a local point even when the opposite stroke has a different extent."""
    from scipy.spatial import cKDTree
    source=arms[mode['robot'],mode['tool']]
    q=np.asarray(mode['process']['q7'],float)
    xyz=np.array([source.process_point(x)[0] for x in q],float)
    xyz[:,1]=2*centre_y-xyz[:,1]
    d,indices=cKDTree(xyz).query(curve)
    j=int(d.argmin())
    if d[j]>radius:
        return
    start=q[indices[j]]
    direction=source.process_point(start)[1]
    for (r,t),target in arms.items():
        if owners is not None and r not in owners:
            continue
        if (source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)>=0:
            continue
        rail=(source.base_zero[0,3]+source.rail_sign*start[0]-target.base_zero[0,3])/target.rail_sign
        if abs(rail-np.clip(rail,*target.axis_bounds[0]))>.15:
            continue
        for z in reflected_seeds(source,target,start,curve[j],centre_y=centre_y):
            diff=np.linalg.norm(target.process_point(z)[1]-direction*[1,-1,1])
            yield dict(robot=r,tool=t,donor=mode['task'],q=z.tolist(),goal=j,
                       cost=float(d[j]+.07*diff),reflected=True)


def propagate_traces(paths, curves, modes, arms, *, centre_y, clearance, duration,
                     limit, radius=.19, progress=None, completed=None, on_finish=None,
                     connect_to=None, allowed_owners=None):
    """Propagate from current-run strokes only. Each wave requires fresh checks."""
    from scipy.spatial import cKDTree
    from .route_recovery import recover_trip
    frontier=list(modes)
    for r,p in paths.items():
        times=np.asarray(p['time_s'])
        q=np.asarray(p['q7'])
        for e in p['events']:
            if e['phase']=='glue':
                section=q[(times>=e['start'])&(times<=e['end'])]
                frontier.append(dict(task=e['task'],robot=r,tool=e['tool'],process=dict(q7=section)))
    # All traces can supply geometry. Only eligible owners cover a target.
    pending=set(curves)-{m['task'] for m in frontier if m['task'] in curves
                         and (allowed_owners is None or m['robot'] in allowed_owners[m['task']])}
    wave=0
    while frontier and pending:
        wave+=1
        history={} if completed is None else completed.get(str(wave),{})
        prior={k:v for k,v in history.items() if k in pending and
               (not v or ('rejected_prefix' not in v and
                (allowed_owners is None or v['robot'] in allowed_owners[k])))}
        proposals={task:[] for task in sorted(pending) if task not in prior}
        partial={task:[] for task in proposals}
        for m in frontier:
            source=arms[m['robot'],m['tool']]
            xyz=np.array([source.process_point(np.asarray(q))[0] for q in m['process']['q7']],float)
            for mirror in (False,True):
                points=xyz.copy()
                if mirror:
                    points[:,1]=2*centre_y-points[:,1]
                tree=cKDTree(points)
                for task,pool in proposals.items():
                    owners=None if allowed_owners is None else allowed_owners[task]
                    distances=tree.query(curves[task])[0]
                    if mirror and distances.min()<=min(radius,.14):
                        partial[task].extend(reflected_starts(m,arms,curves[task],
                                             centre_y=centre_y,radius=min(radius,.14),owners=owners))
                    if (not mirror and (owners is None or m['robot'] in owners)
                            and distances.min()<=radius and distances.max()>radius):
                        partial[task].extend(local_starts(m,arms,curves[task],radius=radius))
                    if distances.max()>radius:
                        continue
                    for (r,t),target in arms.items():
                        if r not in paths or (owners is not None and r not in owners):
                            continue
                        opposite=(source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)<0
                        if opposite!=mirror:
                            continue
                        if not mirror and m['robot']!=r:
                            if t!=m['tool'] or (source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)<=0:
                                continue
                        for x in trace_proposals(m,source,target,curves[task],reflect=mirror,
                                                 centre_y=centre_y,radius=radius):
                            pool.append(dict(robot=r,tool=t,donor=m['task'],**x))
        frontier=[]
        def attempts(task):
            if task in prior:
                item=prior[task]
                if item is not None:
                    for _ in range(item['rank']):yield None
                    pending.remove(task)
                    frontier.append(item)
                    yield item
                return
            pool=proposals[task]
            pool.sort(key=lambda x:x['distance']+.02*x['roll_rank'])
            starts=[]
            for v in sorted(partial[task],key=lambda x:x['cost']):
                if any(v['robot']==w['robot'] and v['tool']==w['tool'] and
                       np.linalg.norm(np.subtract(v['q'],w['q']))<.018 for w in starts):
                    continue
                starts.append(v)
                if len(starts)>=max(1,limit//4,limit-len(pool)):
                    break
            if starts:
                cut=max(0,limit-len(starts))
                pool=pool[:cut]+starts
            candidates=pool[:limit]
            skip=0
            if on_finish and candidates:
                payload=json.dumps(candidates,sort_keys=True,allow_nan=False,
                                   default=lambda x:x.tolist()).encode()
                signature=hashlib.sha256(payload).hexdigest()
                cursor=history.get(task) or {}
                if cursor.get('pool_sha256')==signature:
                    skip=cursor['rejected_prefix']
                    if not 0<skip<len(candidates):
                        raise ValueError('Invalid candidate checkpoint')
                    if progress:
                        progress(dict(task=task,wave=wave,stage='trace_resumed',
                                      skipped=skip,total=len(candidates)))
            def rejected(n):
                if on_finish and n<len(candidates):
                    on_finish(wave,task,dict(rejected_prefix=n,pool_sha256=signature))
            for rank,row in enumerate(candidates):
                if rank<skip:
                    yield None
                    continue
                r,t=row['robot'],row['tool']
                if progress:
                    progress(dict(task=task,robot=r,tool=t,stage='trace_attempt',
                                  donor=row['donor'],wave=wave,rank=rank,total=min(limit,len(pool))))
                cache={}
                def check(q):
                    k=tuple(q)
                    if k not in cache:
                        cache[k]=clearance(r,t,q)
                    return cache[k]
                hint=row.get('process')
                trace=np.asarray(hint['q7'] if hint else [row['q']])
                if hint and not all(check(trace[i])>=.001 for i in (0,-1,len(trace)//2)):
                    cache.clear()
                    rejected(rank+1)
                    yield None
                    continue
                hits=[]
                # Only the current live clock can supply a splice index. A replayed
                # trace from the checkpoint must take the ordinary review path.
                live=connect_to(task,r) if connect_to else None
                trial=recover_trip(task,curves[task],paths[r] if live is None else live,arms[r,t],row,check,
                             lambda a,b,g:duration(r,t,a,b,g),process_hint=hint,
                             anchors=0 if live is None else 1,on_trace=hits.append,
                             clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
                cache.clear()
                if hits:
                    item=dict(hits[0],donor=row['donor'],wave=wave,rank=rank,
                              method='full_projection' if hint else 'local_continuation',
                              reflected=bool(row.get('reflected')),
                              mode_id=f"projected/{wave}/{task}/{rank}")
                    pending.remove(task)
                    frontier.append(item)
                    if on_finish:on_finish(wave,task,item)
                    if progress:
                        progress(dict(task=task,robot=r,tool=t,stage='along_only',
                                      donor=row['donor'],wave=wave,rank=rank))
                    # Keep the one-shot connection out of the persistent trace
                    # and the donor pool. Peer timing has not yet been tested.
                    yield item if live is None else dict(item,initial_trip=trial)
                    break
                rejected(rank+1)
                yield None
            else:
                if on_finish:on_finish(wave,task,None)
        # Try each task's best remaining candidate before spending another
        # search round on the same task. Resume preserves the yield order.
        from collections import deque
        queue=deque(attempts(task) for task in sorted(pending))
        while queue:
            stream=queue.popleft()
            try:
                item=next(stream)
            except StopIteration:
                continue
            if item is None:
                queue.append(stream)
            else:
                yield item
