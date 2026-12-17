"""Recover a set of excursions through one window of an ABB station.

Only stroke and trajectory data from the present solve are used. Clearances
are distances in metres. Speeds, arm limits and initial pose come from the
registered installation. Output requires a separate all-pairs timing check.
"""
from functools import lru_cache

import numpy as np
from glueplan.frontiers import extend_air_frontiers
from glueplan.pose_ranking import OnlineAirRanker
from glueplan.rail_seeds import follow_target
from glueplan.route_recovery import follow_seed, recover_trip
from glueplan.wrist_reservation import branches
from stroke_repair import repair_process
from bridge_local import repair_bridge
from aperture import shorten, Portal, strokes

def through(nodes, modes, arm, allowed, *, budget=4400, seed=299):
    """Connect the inside of a portal to a group with different active outlets.

    The idle assembly must be identical across outlets. Every proposal still
    needs a full recovery pass using the selected outlet and the source curve.
    """
    roots = []
    for mode in modes:
        q = np.asarray(mode['process']['q7'])
        for j in np.unique(np.linspace(0, len(q)-1, min(len(q),7), dtype=int)):
            roots.append((mode, int(j), q[j]))
    if not roots:
        return
    net = OnlineAirRanker()
    tail = min(8, len(nodes))
    v = extend_air_frontiers(nodes[-tail:], [v[-1] for v in roots],
                             arm=arm, check_static=lambda q:allowed(np.asarray(q)),
                             weights=net, budget=budget, seed=seed)
    if not v['joined']:
        return
    i,j = v['roots']
    mode,k,_ = roots[j]
    left,right = v['paths']
    path = nodes[:len(nodes)-tail+i]+left[::-1]+right[1:]
    pts = np.asarray([q for h,q in enumerate(path) if not h or not np.array_equal(q,path[h-1])])
    shorter = shorten(pts,allowed)
    if shorter is not None:
        return dict(task=mode['task'], tool=mode['tool'], process=mode['process'],
                    bridge=dict(index=0,via=[q.tolist() for q in shorter[1:-1]],
                                u=mode['process']['source_u'][k]),
                    ranked=net.ranked, changed=net.changed)


def branch_options(routes, mode, arm, speeds, limit=12):
    """Order joins to already accepted dry prefixes by predicted joint time."""
    lo,hi=arm.axis_bounds.T
    bases={}
    for row in routes:
        via=row['bridge']['via']
        for j in range(max(0,len(via)-4),len(via)):
            bases.setdefault(tuple(via[j]),via[:j+1])
    if not bases:
        return
    b=np.asarray(list(bases))
    traces=[]
    source=mode['process']
    points=np.asarray(source['q7'])
    for h in (0,1,-1):
        z=points.copy()
        z[:,6]+=h*2*np.pi
        if not ((z>=lo)&(z<=hi)).all():
            continue
        cost=np.max(np.abs((b[:,None,:]-z)/speeds),axis=2)
        for i in range(len(b)):
            for j in {0,len(z)-1,int(cost[i].argmin()),len(z)//2}:
                traces.append((float(cost[i,j]),i,j,h))
    for _,i,j,h in sorted(traces)[:limit]:
        q=points.copy()
        q[:,6]+=h*2*np.pi
        prefix=bases[tuple(b[i])]
        yield b[i],q[j],dict(mode,process=dict(source,q7=q.tolist()),
               bridge=dict(index=0,via=prefix,u=source['source_u'][j]))


def nearby_seeds(target, modes, tools, *, per_tool=5):
    result=[]
    goals=np.asarray(target)
    for symbol,m in tools.items():
        sources=[]
        for row in modes:
            q=np.array(row['process']['q7'])
            # Include both ends and the centre of each source segment.
            for i in {0,len(q)-1,len(q)//2}:
                xyz=m.process_point(q[i])[0]
                d=np.linalg.norm(goals-xyz,axis=1)
                j=int(np.argmin(d))
                sources.append((float(d[j]),j,q[i]))
        taken=[]
        for cost,j,seed in sorted(sources,key=lambda v:v[0]):
            if any(np.max(abs(seed-s))<.12 for s in taken):continue
            taken.append(seed)
            result.append((cost,j,symbol,seed))
            if len(taken)==per_tool:break
    return sorted(result,key=lambda v:v[0])


def transfer(target, modes, tools, margin, *, limit=14):
    """Follow each original curve anew. A local dead end only rejects its seed."""
    for _,j,tool,q in nearby_seeds(target,modes,tools)[:limit]:
        m=tools[tool]
        x=follow_target(m,q,target[j])
        if x is None:continue
        result=follow_seed(m,target,dict(goal=j,q=x),lambda a:margin(tool,a),
                           clearance_cap=.0012)
        if result['failed'] is None:
            return dict(process=dict(q7=result['q7'],source_u=result['u']),tool=tool)


def _candidates(robot, opening, plane, curves, tools, margin, *, direction=1):
    def portal(t):
        return Portal(tools[t], opening, plane, lambda q:margin(t,q)>=.001, direction=direction)

    ordered = sorted(tools, key=lambda t:abs(1-tools[t].spray_axis[2]))
    primary = ordered[0]
    p = portal(primary)
    modes = {}
    def collect(t, targets, seed):
        for k, trace in strokes(portal(t), targets, len(targets), len(targets), upper_seed=seed):
            modes[k] = dict(task=k, robot=robot, tool=t, process=trace)
    collect(primary, curves, None)
    high = {k for k,pts in curves.items() if np.mean(pts,axis=0)[2] > p.z-3.5*p.r}
    for j,t in enumerate(ordered):
        missing = {k:v for k,v in curves.items() if k in high and k not in modes}
        if not missing:
            break
        collect(t, missing, 918+j)
    for k in sorted(set(curves)-set(modes),key=lambda k:(k not in high,len(curves[k]),k)):
        if not modes:
            break
        hit = transfer(curves[k],list(modes.values()),tools,margin)
        if hit:
            modes[k] = dict(hit,task=k,robot=robot)
    return p, primary, modes, high


def entry_modes(arm,opening,direction):
    """Try both outside folds. Use physical travel, independent of E1 sign."""
    if direction<0:
        # For negative entry Portal.outside already folds at the upper world end.
        return (False,)
    high=max(arm.base_zero[0,3]+arm.rail_sign*np.asarray(arm.axis_bounds[0]))
    beyond=bool(opening[0]>high)
    return (beyond,not beyond)


def recover_window_group(robot, opening, plane, curves, tools, parked, speeds,
                         clearance, duration, *, notify=None, rounds=4,
                         stroke_direction=1, entry_direction=1, learning=None):
    """Recover selected source curves for one permitted arm and common mount.

    clearance(tool,q) must include the complete tool, body shifts and self
    collisions. duration(tool,a,b,gun) must qualify the whole edge or raise.
    parked is an unassigned SDK hold. Returned trips retain their own timing.
    """
    from glueplan.insertions import unassigned_park
    if not unassigned_park(parked):
        raise ValueError('Expected a stationary start and return')
    first = next(iter(tools.values()))
    if any(not np.array_equal(first.mount,a.mount) or
           not np.array_equal(first.axis_bounds,a.axis_bounds) or
           not np.array_equal(first.base_zero,a.base_zero) for a in tools.values()):
        raise ValueError('A group requires a single registered arm and mount')
    speeds = np.asarray(speeds)
    if speeds.shape != (7,) or not np.isfinite(speeds).all() or np.any(speeds<=0):
        raise ValueError('Expected seven positive speed limits')

    @lru_cache(maxsize=52000)
    def cached(tool, state):
        return min(clearance(tool,np.array(state)),.0012)

    def gap(tool,q):
        return cached(tool,tuple(q))

    p, primary, modes, high = _candidates(robot,opening,plane,curves,tools,gap,direction=stroke_direction)
    output = dict(trips={}, proposals={}, attempts=[], pending=list(curves),
                  missing_strokes=sorted(set(curves)-set(modes)))
    if not modes:
        return output
    alternate = entry_direction != stroke_direction
    output['entry_trials']=[]
    for front in entry_modes(tools[primary],opening,entry_direction):
        p=Portal(tools[primary],opening,plane,lambda q:gap(primary,q)>=.001,
                 direction=entry_direction,front=front)
        if not alternate and not front:
            p.check=lambda q:gap(primary,q)>=.001 and p.m.process_point(q)[2][-1]>p.m.base_zero[2,3]+.07
        stage=p.connect(np.asarray(parked['q7'][0]),64,2200)
        output['entry_trials'].append(dict(fold=front,connected=bool(stage)))
        if stage:break
    if not stage:
        output['failure']='entry'
        return output
    output['entry_ranking']=dict(ranked=stage[1],changed=stage[2])
    nodes = stage[0]
    p.check = lambda q:gap(primary,q)>=.001
    accepted = output['trips']
    known = output['proposals']
    tried = set()
    broken = set()

    def check(row, method):
        task,t,b = row['task'],row['tool'],row['bridge']
        key=(task,t,b['u'],np.asarray(b['via']).tobytes(),
             np.asarray(row['process']['q7']).tobytes())
        if task in accepted or key in tried:
            return False
        tried.add(key)
        result = recover_trip(task,curves[task],parked,tools[t],
                    dict(robot=robot,tool=t,bridges=[b]),lambda q:gap(t,q),
                    lambda a,z,on:duration(t,a,z,on),anchors=0,
                    process_hint=row['process'],clearance_cap=.0012)
        rec = dict(task=task,tool=t,stage=result['stage'],method=method)
        output['attempts'].append(rec)
        if result['stage']=='refine':
            broken.add(task)
        if result['stage']=='static_pass':
            accepted[task]=result['trip']
            known[task]=row
        if notify:
            notify(rec)
        if result['stage']=='connection' and method=='portal':
            adjusted=repair_bridge(parked['q7'][0],row,tools[t],lambda q:gap(t,q),
                                   lambda a,b:duration(t,a,b,False))
            if adjusted:
                return check(adjusted,'bridge_repair')
        return task in accepted

    def seed_group(group, seed):
        if group:
            proposal = through(nodes,group,p.m,p.allowed,seed=seed,budget=7000 if alternate else 4400)
            if proposal:
                return check(proposal,'portal')
        return False

    def branch(row,limit,method):
        t = row['tool']
        options=list(branch_options(known.values(),row,tools[t],speeds,limit))
        scored=(learning.joins(options,curves[row['task']],tools[t],speeds)
                if learning is not None else [(item,None)for item in options])
        for (a,b,item),features in scored:
            clear=all(gap(t,a+f*(b-a))>=.001 for f in (.5,.85,.15,.96,.03,.25,.75))
            before=len(output['attempts'])
            accepted=clear and check(item,method)
            if learning is not None and (not clear or len(output['attempts'])>before):
                learning.observe('recovery',features,accepted)
            if accepted:return True
            if clear and method=='shared' and (alternate or row['task'] in broken):
                return False
        return False

    groups=[[v for k,v in modes.items() if k in high],
            [v for k,v in modes.items() if len(curves[k])>=8],list(modes.values())]
    if alternate:
        # Keep already successful prefixes and grow to adjacent tasks.
        # A single unsuitable local shortcut cannot invalidate an aperture.
        for i in range(rounds):
            remainder=[modes[k] for k in modes if k not in accepted]
            if not remainder:break
            if not seed_group(remainder,299+i):
                continue
            while True:
                previous=len(accepted)
                for k in modes:
                    if k in accepted or k in broken:continue
                    branch(modes[k],18,'shared')
                if previous==len(accepted):break
        groups=[]
    for group in groups:
        if seed_group(group,299):
            break
    order = sorted(modes,key=lambda k:(-np.mean(curves[k],axis=0)[2],-len(curves[k])))
    if alternate:order=list(modes)
    for i in range(0 if alternate else rounds):
        while True:
            previous=len(accepted)
            for k in order:
                if k not in accepted:
                    branch(modes[k],18,'shared')
            if len(accepted)==previous:
                break
        pending = [modes[k] for k in order if k not in accepted]
        if not pending:
            break
        seed_group(pending,299+i)
    for k in order:
        if k in accepted:
            continue
        row=modes[k]
        t=row['tool']
        if k in broken:
            fixed=repair_process(row['process'], curves[k], tools[t],
                                 lambda q:gap(t,q)>=.001)
            if fixed and branch(dict(row, process=fixed),50,'stroke_repair'):
                continue
        for ident,z in branches(row['process']['q7'],tools[t]):
            if ident==(0,0,0) or any(gap(t,q)<.001 for q in z):
                continue
            alt=dict(row,process=dict(row['process'],q7=z.tolist()))
            if branch(alt,12 if alternate else 70,'wrist'):
                break
    output['pending']=sorted(set(curves)-set(accepted))
    return output
