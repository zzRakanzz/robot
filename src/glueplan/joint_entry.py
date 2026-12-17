"""Joint search from air boundaries and multiple isolated process traces."""
import numpy as np
from .frontiers import extend_air_frontiers
from .opening_modes import dry_indices


_AXIS_SCALE=np.array([1.5,1.,1.,1.,.45,.55,.35])


def suggest_relays(path, modes, *, radius=.30):
    """Propose a short detour on a current dry move before a full excursion.

    Rebuild after each accepted insertion. Only recover_trip and schedule_trip
    can accept a proposal. A failed shortcut leaves earlier entries intact.
    """
    from scipy.spatial import cKDTree
    if not modes:
        return
    ids=dry_indices(path)
    if len(ids)<2:
        return
    tree=cKDTree(np.asarray(path['q7'])[ids]*_AXIS_SCALE)
    for mode in modes:
        stroke=mode['process']
        gaps,near=tree.query(np.asarray(stroke['q7'])*_AXIS_SCALE)
        j=int(gaps.argmin())
        if gaps[j]>radius:
            continue
        i=int(ids[near[j]])
        u=float(stroke['source_u'][j])
        links=mode.get('bridges',[])
        if not any(x['index']==i and x['u']==u and not x['via'] for x in links):
            mode['bridges']=[dict(index=i,via=[],u=u),*links]


def entry_groups(modes, *, radius=.22):
    """Group nearby starts for budget allocation only, never for acceptance."""
    from scipy.spatial import cKDTree
    scale=_AXIS_SCALE
    clouds=[np.asarray(m['process']['q7'])*scale for m in modes]
    trees=[cKDTree(q) for q in clouds]
    remaining=set(range(len(modes)))
    groups=[]
    while remaining:
        i=min(remaining)
        remaining.remove(i)
        stack=[i]
        group=[]
        while stack:
            j=stack.pop()
            group.append(modes[j])
            for k in sorted(remaining):
                if (modes[j]['robot']!=modes[k]['robot'] or
                        modes[j].get('tool')!=modes[k].get('tool')):
                    continue
                if np.isfinite(trees[k].query(clouds[j],distance_upper_bound=radius)[0]).any():
                    stack.append(k)
                    remaining.remove(k)
        groups.append(group)
    return sorted(groups,key=lambda g:-len(g))


def lift_path(nodes, i, observe):
    """Translate before and during a blocked dry lift, within the gate interval."""
    x,y,z=np.asarray(nodes[i-1:i+2],float)
    def clear(a,b):
        return all(observe((a+f*(b-a)).tolist())['valid']
                   for f in (.5,.25,.75,.1,.9,.375,.625,.05,.95))
    if clear(x,y):
        return nodes,i
    if not (x[0]==y[0] and z[0]!=y[0] and np.array_equal(y[1:],z[1:])):
        return None,i
    for fraction in (.25,.125,.5,.75):
        delta=fraction*(z-y)
        raised=y+delta
        for lead in (.5,0.,1.):
            base=x+lead*delta
            if (observe(base.tolist())['valid'] and observe(raised.tolist())['valid']
                    and clear(base,raised) and (not lead or clear(x,base))):
                via=[base.tolist()] if lead else []
                return nodes[:i]+via+[raised.tolist()]+nodes[i+1:],i+len(via)
    return None,i


def offset_shoulder_turn(nodes, start, rail_bounds, observe):
    """Move a blocked shoulder sweep along the rail, preserving both end poses."""
    lo,hi=rail_bounds
    result=nodes[:start+1]
    for a,b in zip(nodes[start:],nodes[start+1:]):
        x,y=np.asarray(a,float),np.asarray(b,float)
        if x[0]==y[0] and abs(x[1]-y[1])>.1 and np.array_equal(x[2:],y[2:]):
            samples=np.linspace(0.,1.,max(41,int(np.ceil(abs(x[1]-y[1])/.04))+1))
            def valid(q):
                return observe(q.tolist())['valid']
            bad=next((x+f*(y-x) for f in samples if not valid(x+f*(y-x))),None)
            if bad is not None:
                for delta in (.025,.05,.1,.2,.4):
                    for sign in (-1.,1.):
                        d=np.zeros_like(x)
                        d[0]=sign*delta
                        if not lo<=x[0]+d[0]<=hi or not valid(bad+d):
                            continue
                        if not all(valid(z+f*d) for z in (x,y)
                                   for f in np.linspace(0.,1.,int(np.ceil(delta/.01))+1)):
                            continue
                        if all(valid(x+d+f*(y-x)) for f in samples):
                            result.extend([(x+d).tolist(),(y+d).tolist()])
                            break
                    else:
                        continue
                    break
                else:
                    return None
        result.append(b)
    return result


def folded_endpoint_entry(path, modes, geo, limit):
    """Propose a dry traversal from the more accessible end. No edge is certified here."""
    from aperture_pivot import folded_withdrawals, _BudgetSpent
    from types import SimpleNamespace
    used=0
    observations={}
    geo.ensure_body()
    vertices=list({id(b.vertices):b.vertices for b in geo.full_geometry.vehicle}.values())
    def observe(q):
        nonlocal used
        key=robot,tool,tuple(q)
        if key in observations:
            return observations[key]
        if used>=limit:
            raise _BudgetSpent
        used+=1
        observations[key]=geo.check_static(robot,tool,q)
        return observations[key]
    cb=SimpleNamespace(observe=observe,budget=lambda:used<limit)
    try:
        for k in (-1,0):
            for m,mode in enumerate(modes):
                robot,tool=mode['robot'],mode['tool']
                arm=geo.arm(robot,tool)
                process=mode['process']
                start=process['q7'][k]
                for prop in folded_withdrawals(arm,start,path['q7'][0],vertices,cb.budget,callbacks=cb):
                    nodes=prop['q7']
                    i=prop['withdrawal_steps']+prop['wrist_lift_steps']
                    # Keep the approach and the folding motion at the gate.
                    # Move only the folded arm to the alternate turning point.
                    gate=prop['gate']['end_rail']
                    if len(nodes)>=i+6 and prop['turn_rail_m']!=gate:
                        fold,aligned=nodes[-3:-1]
                        nodes=nodes[:-3]+[[gate,*fold[1:]],fold,aligned,
                                         [gate,*aligned[1:]],nodes[-1]]
                    # A clear wrist pose at both ends may sweep through a
                    # door during the lift. Keep searching other withdrawal
                    # lengths and the other endpoint before returning a seed.
                    if i and prop['wrist_lift_steps']:
                        nodes,i=lift_path(nodes,i,observe)
                        if nodes is None:
                            continue
                    a,b=np.asarray(nodes[i:i+2])
                    if any(not observe((a+(b-a)*f).tolist())['valid']
                           for f in np.linspace(0.,1.,41)):
                        continue
                    if any(not observe(q)['valid'] for q in nodes[i+2:]):
                        continue
                    nodes=offset_shoulder_turn(nodes,i+1,arm.axis_bounds[0],observe)
                    if nodes is None:
                        continue
                    # Probe the rotation and the fold before settling on a
                    # rail position. The generator tries shorter travel first.
                    if len(nodes)>=i+6 and any(
                            not observe((x+f*(y-x)).tolist())['valid']
                            for x,y in zip(np.asarray(nodes[i+1:-1]),np.asarray(nodes[i+2:]))
                            for f in (np.linspace(.01,.99,51) if abs(x[1]-y[1])>np.pi
                                      else (.5,.25,.75,.125,.375,.625,.875))):
                        continue
                    return dict(task=mode['task'],mode_index=m,joined=True,method='folded_endpoint',
                                index=0,closest=0.,escapes=0,calls=used,
                                bridge=dict(index=0,via=nodes[-2:0:-1],u=process['source_u'][k])),used
    except _BudgetSpent:
        pass
    return None,used


def joint_entry(path, modes, *, arm, clearance, weights, budget, seed=299,
                progress=None, margin=.001, gates=(), geometry=None):
    """Use only current-run modes for one robot and the same physical mount.

    The hit supplies an entry hypothesis. recover_trip must check timing,
    swept geometry, ordered dispensing, return, and downstream reservations.
    """
    if not modes or len({m['robot'] for m in modes})!=1:
        raise ValueError('Expected modes on one robot')
    indices=dry_indices(path)
    if not len(indices):
        return None
    air=np.asarray(path['q7'])[indices]
    used=0
    gates=tuple(gates)
    exits=[v for v in gates if len(v)==4 and v[3]=='return']
    if exits:
        gates=[v for v in gates if len(v)!=4 or v[3]!='return']
        if budget>=96 and np.array_equal(air[0],path['q7'][0]):
            from .opposite_entry import reverse_entry
            hit,spent=reverse_entry(exits,modes,arm,air[0],int(indices[0]),
                                    lambda x:clearance(x)>=margin,min(240,budget*4//5))
            used+=spent
            if hit:
                hit['calls']=used
                if progress:
                    progress(hit)
                return hit
    # A launch delay keeps the arm at park. Attach the excursion to the
    # first dry node after that wait, never inside the stationary interval.
    if geometry is not None and budget-used>=512:
        from .opening_sweep import body_sweep_entry
        hit,spent=body_sweep_entry(path,modes,arm,clearance,geometry,(budget-used)//3,margin)
        used+=spent
        if hit:
            hit['calls']=used
            if progress:
                progress(hit)
            return hit
    if geometry is not None and budget-used>=512 and np.array_equal(air[0],path['q7'][0]):
        hit,spent=folded_endpoint_entry(path,modes,geometry,(budget-used)//4)
        used+=spent
        if hit:
            hit['calls']=used
            hit['index']=hit['bridge']['index']=int(indices[0])
            if progress:
                progress(hit)
            return hit
    if gates and budget-used>=96:
        from .opposite_entry import staged_roots
        # Split only the queries left after the body and folded-entry probes.
        # Root screening and tree extension share the first half.
        gate_budget=(budget-used)//2
        roots,consumed=staged_roots(gates,arm,air,indices,lambda q:clearance(q)>=margin,gate_budget//2)
        used+=consumed
        if roots:
            right=[(m,k,q) for m,mode in enumerate(modes)
                   for k,q in enumerate(mode['process']['q7'])]
            result=extend_air_frontiers([v[-1] for _,_,_,v in roots],[q for _,_,q in right],
                arm=arm,check_static=lambda q:clearance(q)>=margin,weights=weights,
                budget=gate_budget-consumed,seed=seed)
            used+=result['calls']
            a,b=result['roots']
            _,donor,index,prefix=roots[a]
            m,k,_=right[b]
            data=dict(task=modes[m]['task'],mode_index=m,process_index=k,index=index,
                      calls=used,method='opposite_entry',donor=donor,**{key:result[key]
                      for key in ('closest','joined','escapes')})
            if result['joined']:
                left,tail=result['paths']
                data['bridge']=dict(index=index,via=(prefix[:-1]+left[::-1]+tail[1:])[:-1],
                                    u=modes[m]['process']['source_u'][k])
            if progress:
                progress(data)
            if result['joined']:
                return data
    traces=[]
    ids=[]
    for m,mode in enumerate(modes):
        process=mode['process']
        for k,q in enumerate(process['q7']):
            ids.append((m,k))
            traces.append(q)
    # Multiple sites can reach a common pose. Retain the original source
    # index for each distinct root, never reconstruct by task number.
    if all(mode.get('method') in ('opening','opening_rail','opening_turn','opening_rail_turn')
           for mode in modes):
        from scipy.spatial import cKDTree
        scale=np.array([1.5,1.,1.,1.,.45,.55,.35])
        traces=np.asarray(traces)
        it=np.arange(len(traces))
        near=cKDTree(traces*scale).query(air*scale)[0]
        chosen=[]
        for idx in np.argsort(near):
            if all(np.linalg.norm((air[idx]-air[j])*scale)>.055 for j in chosen):
                chosen.append(idx)
                if len(chosen)==20:
                    break
        ia=np.asarray(chosen)
        air=air[ia]
    else:
        air,ia=np.unique(air,axis=0,return_index=True)
        traces,it=np.unique(traces,axis=0,return_index=True)
    def describe(row):
        a,b=row['roots']
        source=int(indices[ia[a]])
        m,k=ids[it[b]]
        mode=modes[m]
        data=dict(task=mode['task'],mode_index=m,process_index=k,
                  index=source,calls=used+row['calls'],closest=row['closest'],
                  joined=row['joined'],escapes=row['escapes'])
        if row['joined']:
            left,right=row['paths']
            route=left[::-1]+right[1:]
            data['bridge']=dict(index=source,via=route[1:-1],
                                u=mode['process']['source_u'][k])
        return data
    # Reserve part of a deep search for a shoulder fold at the rail end.
    # Short interactive probes retain the whole budget for local connections.
    reserve=(budget-used)//2 if budget-used>=1200 else 0
    result=extend_air_frontiers(air,traces,arm=arm,
        check_static=lambda q:bool(clearance(np.asarray(q))>=margin),
        weights=weights,budget=budget-used-reserve,seed=seed,
        progress=(lambda row:progress(describe(row))) if progress else None)
    data=describe(result)
    if reserve and not data['joined']:
        from .folded_turns import folded_entry
        hit,calls=folded_entry(path,modes,arm,lambda q:clearance(q)>=margin,
                               budget-data['calls'],seed=seed)
        data['calls']+=calls
        if hit:
            data.update(hit,joined=True,closest=0.,index=hit['bridge']['index'],
                        task=modes[hit['mode_index']]['task'],method='folded_turn')
        if progress:
            progress(data)
    return data
