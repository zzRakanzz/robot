"""Generate IK proposals by reflecting current-run geometry across the body."""
import numpy as np
from .rail_seeds import follow_target


def reflected_neighbors(curves, source_ids, missing, *, centre_y=0., radius=.12):
    """Match geometry independent of IDs and original execution direction."""
    from scipy.spatial import cKDTree
    source={k:np.asarray(curves[k],float) for k in source_ids}
    trees={k:cKDTree(c) for k,c in source.items()}
    pairs=[]
    for task in missing:
        p=np.array(curves[task],float,copy=True)
        p[:,1]=2*centre_y-p[:,1]
        tree=cKDTree(p)
        for k,c in source.items():
            distance=max(trees[k].query(p)[0].max(),tree.query(c)[0].max())
            if distance<=radius:
                pairs.append((float(distance),task,k))
    return sorted(pairs)


def reflected_seeds(source,target,q,goal,*,centre_y=0.):
    """Mirror compatible serial axes and recover the non-symmetric nozzle roll.

    Yield guesses only. The target IK, static, swept and fleet checks are
    required, including when working with geometrically identical curves.
    """
    mirror=np.diag([1.,-1.,1.])
    local=target.base_zero[:3,:3].T@mirror@source.base_zero[:3,:3]
    if source.axes.shape!=target.axes.shape:
        return
    reflected=-source.axes@local.T
    signs=np.sign((reflected*target.axes).sum(axis=1))
    if not np.allclose(reflected,target.axes*signs[:,None]):
        return
    lo,hi=target.axis_bounds.T
    x=np.asarray(q,float).copy()
    x[0]=(source.base_zero[0,3]+source.rail_sign*x[0]-target.base_zero[0,3])/target.rail_sign
    x[1:]*=signs
    x=np.clip(x,lo,hi)
    # Choose a rotation about the flange axis that best preserves the
    # direction of the reflected nozzle and the requested virtual point.
    point,axis,_=source.process_point(q)
    desired=mirror@point+np.array([0.,2*centre_y,0.])
    offsets=np.linspace(-np.pi,np.pi,25)
    variants=[]
    for offset in offsets:
        y=x.copy()
        y[-1]+=offset
        if not lo[-1]<=y[-1]<=hi[-1]:
            continue
        pos,direction,_=target.process_point(y)
        cost=np.linalg.norm(pos-desired)+.04*np.linalg.norm(direction-mirror@axis)
        variants.append((cost+.003*abs(offset),y))
    seen=[]
    for _,y in sorted(variants,key=lambda pair:pair[0]):
        if any(abs(y[-1]-old)<.47 for old in seen):
            continue
        z=follow_target(target,y,goal)
        if z is None:
            continue
        seen.append(y[-1])
        yield z


def reflected_bridges(path, event, arm, other, target_path, q, *, limit=4):
    """Match a mirrored current-run movement to target-arm air anchors."""
    from scipy.spatial import cKDTree
    times=np.asarray(target_path['time_s'])
    mask=np.zeros(len(times),bool)
    for e in target_path['events']:
        if e['phase'] in ('air','enter','exit'):
            mask|=(times>=e['start'])&(times<=e['end'])
    if not mask.any():
        return
    indices=np.flatnonzero(mask)
    scale=1./np.ptp(other.axis_bounds,axis=1).clip(.1)
    tree=cKDTree(np.asarray(target_path['q7'])[indices]*scale)
    local=other.base_zero[:3,:3].T@np.diag([1.,-1.,1.])@arm.base_zero[:3,:3]
    reflected=-arm.axes@local.T
    signs=np.sign((reflected*other.axes).sum(axis=1))
    if not np.allclose(reflected,other.axes*signs[:,None]):
        return
    rows=np.asarray(path['q7'])
    a=path['time_s'].index(event['start'])
    b=path['time_s'].index(event['end'])
    choices=[]
    for trace in (rows[:a+1][::-1],rows[b:]):
        x=trace.copy()
        x[:,0]=(arm.base_zero[0,3]+arm.rail_sign*x[:,0]-other.base_zero[0,3])/other.rail_sign
        x[:,1:]*=signs
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0)*scale,axis=1))]
        delta=q-x[0]
        for fade in (.08,.35):
            y=x+(np.maximum(0.,1-arc/fade)**2)[:,None]*delta
            y=np.clip(y,*other.axis_bounds.T)
            d,j=tree.query(y*scale)
            for h in np.argsort(d+.08*arc):
                if arc[h]<.025 or arc[h]>1.2:
                    continue
                choices.append((d[h]+.08*arc[h],int(indices[j[h]]),y,h))
    selected=[]
    for cost,index,y,h in sorted(choices,key=lambda z:z[0]):
        anchor=np.asarray(target_path['q7'][index])
        if any(np.linalg.norm((anchor-z)*scale)<.04 for z in selected):
            continue
        selected.append(anchor)
        via=[]
        for v in y[h:0:-1]:
            if np.linalg.norm((v-(via[-1] if via else anchor))*scale)>.012:
                via.append(v.tolist())
        if via:
            yield index,via
        if len(selected)>=limit:
            return


def reflected_pool(paths, curves, missing, arms, *, centre_y, radius=.18):
    """Use glue events in this fleet only. Return proposals, never verified routes."""
    from scipy.spatial import cKDTree
    planned={e['task']:(r,e) for r,p in paths.items() for e in p['events']
             if e['phase']=='glue'}
    anchors={}
    for r,p in paths.items():
        times=np.asarray(p['time_s'])
        mask=np.zeros(len(times),bool)
        for e in p['events']:
            if e['phase'] in ('air','enter','exit'):
                mask|=(times>=e['start'])&(times<=e['end'])
        if mask.any():
            q=np.asarray(p['q7'],float)
            weights=np.ones(q.shape[1])
            weights[0]=1.5
            if len(weights)==7:
                weights[4:]=(.45,.55,.35)
            anchors[r]=np.flatnonzero(mask),weights,cKDTree(q[mask]*weights)
    pools={k:[] for k in missing}
    for d,task,donor in reflected_neighbors(curves,planned,pools,centre_y=centre_y,radius=radius):
        r,e=planned[donor]
        arm=arms[r,e['tool']]
        p=paths[r]
        times=np.asarray(p['time_s'])
        section=np.asarray(p['q7'],float)[(times>=e['start'])&(times<=e['end'])]
        xyz=np.array([arm.process_point(x)[0] for x in section],float)
        xyz[:,1]=2*centre_y-xyz[:,1]
        donor_x=arm.base_zero[0,3]+arm.rail_sign*section[:,0]
        for (rid,t),model in arms.items():
            if rid not in anchors or (arm.base_zero[1,3]-centre_y)*(model.base_zero[1,3]-centre_y)>=0:
                continue
            shift=(donor_x-model.base_zero[0,3])/model.rail_sign
            if np.min(abs(shift-np.clip(shift,*model.axis_bounds[0])))>.25:
                continue
            indices,weights,tree=anchors[rid]
            for j,goal in enumerate(np.asarray(curves[task],float)):
                source=section[np.argmin(np.linalg.norm(xyz-goal,axis=1))]
                for z in reflected_seeds(arm,model,source,goal,centre_y=centre_y):
                    cost,i=tree.query(z*weights)
                    pools[task].append(dict(task=task,donor=donor,robot=rid,tool=t,goal=j,
                        index=int(indices[i]),score=float(cost+d),q=z.tolist()))
    for pool in pools.values():
        pool.sort(key=lambda s:s['score'])
    return pools
