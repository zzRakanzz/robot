"""Pre-check short connections between isolated strokes of one physical arm."""
from itertools import combinations
import numpy as np


def excursion_order(paths, speeds, allowed_waits):
    """Estimate clock extension and dry travel for a closed insertion.

    Query only gun-off nodes. For a return through the same stroke knot,
    the two dry traversals together retrace the whole bead once.
    """
    from scipy.spatial import cKDTree
    from .opening_modes import dry_anchors
    speeds=np.asarray(speeds,float)
    if speeds.ndim!=1 or not np.isfinite(speeds).all() or np.any(speeds<=0):
        raise ValueError('Positive axis rates required')
    horizon=max(path['time_s'][-1] for path in paths.values())
    from .insertions import unassigned_park
    roots={}
    def estimate(mode):
        robot=mode['robot']
        path=paths[robot]
        if robot not in roots:
            # Shifting a distant pause changes already reserved movements.
            # Only adjacent idle time can absorb a closed excursion in place.
            adjacent={}
            waits=0.
            for j in set(allowed_waits(robot,path)):
                event=path['events'][j]
                if event.get('task') is not None or event['phase'] not in ('wait','hold'):
                    continue
                length=event['end']-event['start']
                waits+=length
                for when in (event['start'],event['end']):
                    adjacent[when]=adjacent.get(when,0.)+length
            free=horizon-path['time_s'][-1]
            if unassigned_park(path):
                free=horizon
                adjacent={}
                waits=0.
            roots[robot]=(cKDTree(dry_anchors(path)/speeds),free,waits,adjacent)
        tree,free,waits,adjacent=roots[robot]
        stroke=mode['process']
        q=np.asarray(stroke['q7'],float)/speeds
        back=float(np.max(np.abs(np.diff(q,axis=0)),axis=1).sum())
        process=sum(stroke['durations_s']) if 'durations_s' in stroke else back
        if mode.get('bridges'):
            # Each connection traverses the approach twice and the bead once
            # with the valve closed, independent of the entry knot.
            def cost(bridge):
                j=int(np.argmin(np.abs(np.asarray(stroke['source_u'])-bridge['u'])))
                i=bridge['index']
                approach=np.asarray([path['q7'][i],*bridge['via']],float)/speeds
                travel=np.diff(np.vstack([approach,q[j]]),axis=0)
                dry=back+2.*float(np.max(np.abs(travel),axis=1).sum())
                local=adjacent.get(path['time_s'][i],0.)
                return max(0.,dry+process-free-local),dry+process,dry
            return min(map(cost,mode['bridges']))
        link=float(tree.query(q,p=np.inf)[0].min())
        dry=2*link+back
        return max(0.,dry+process-free-waits),dry
    return estimate


def nearby_strokes(modes, speed_limits, *, horizon_s=.25):
    """Rank by a joint/rail travel time lower bound in seconds."""
    pairs=[]
    for a,b in combinations(modes,2):
        r=a['robot']
        if r!=b['robot'] or a['task']==b['task']:
            continue
        speeds=np.asarray(speed_limits[r],float)
        if not np.isfinite(speeds).all() or np.any(speeds<=0):
            raise ValueError('Positive registered axis speeds required')
        u=np.asarray(a['process']['q7'])
        v=np.asarray(b['process']['q7'])
        if u.shape[1:]!=speeds.shape or v.shape[1:]!=speeds.shape:
            raise ValueError('Axis count mismatch')
        # Avoid a quadratic allocation for long strokes.
        from scipy.spatial import cKDTree
        dt,j=cKDTree(v/speeds).query(u/speeds,p=np.inf)
        i=int(dt.argmin())
        if dt[i]<=horizon_s:
            pairs.append((float(dt[i]),a,i,b,int(j[i])))
    return sorted(pairs,key=lambda x:x[0])


def shared_bridge(source, bridge, target, i, j):
    """Propose a gun-off path, leaving the original stroke order unchanged.

    Input modes must refer to the same physical mount and station. Recheck the
    entire proposal in the target tool context, including swept return motion.
    """
    if source['robot']!=target['robot'] or source['task']==target['task']:
        raise ValueError('Expected different strokes on one arm')
    process=source['process']
    entry=int(np.argmin(abs(np.asarray(process['source_u'])-bridge['u'])))
    step=1 if entry<=i else -1
    via=list(bridge['via'])
    for k in range(entry,i+step,step):
        q=process['q7'][k]
        if not via or not np.array_equal(via[-1],q):
            via.append(q)
    if via and np.array_equal(via[-1],target['process']['q7'][j]):
        via.pop()
    return dict(index=bridge['index'],via=via,u=target['process']['source_u'][j])


def local_cycle(modes, links, *, duration, entry=None):
    """Join single-outlet strokes through dry moves at interior points.

    The returned cycle is a proposal only. Its first state is on a stroke.
    A station planner must attach the entry and departure, check the full
    geometry in both directions, and qualify the resulting fleet clock.
    """
    from heapq import heappop, heappush
    from .shared_entry import shared_entry_cycle
    if not modes or len({(m['robot'],m['tool']) for m in modes})!=1:
        raise ValueError('Expected one robot and outlet')
    by_id={m['task']:m['process'] for m in modes}
    if len(by_id)!=len(modes):
        raise ValueError('Duplicate task')
    graph={}
    def connect(a,b,points):
        for u,v,line in ((a,b,points),(b,a,points[::-1])):
            edges=[]
            for x,y in zip(line,line[1:]):
                if np.array_equal(x,y):
                    continue
                dt=float(duration(x,y))
                if not np.isfinite(dt) or dt<=0:
                    raise ValueError('Invalid dry duration')
                edges.append((y,dt))
            graph.setdefault(u,[]).append((v,sum(t for _,t in edges),edges))
    ends={}
    for k,p in by_id.items():
        q=p['q7']
        if len(q)<2:
            raise ValueError('Expected continuous stroke')
        ends[k]=(k,len(q)-1)
        for i in range(len(q)-1):
            connect((k,i),(k,i+1),q[i:i+2])
    for e in links:
        a,b=e['a'],e['b']
        route=e.get('route')
        if not route or a not in by_id or b not in by_id:
            continue
        for task,i,x in ((a,e['i'],route[0]),(b,e['j'],route[-1])):
            if i<0 or i>=len(by_id[task]['q7']) or not np.array_equal(by_id[task]['q7'][i],x):
                raise ValueError('Link endpoints do not match this execution mode')
        connect((a,e['i']),(b,e['j']),route)
    costs={};routes={}
    for k,source in ends.items():
        queue=[(0.,source)]
        best={source:0.};pred={}
        while queue:
            d,u=heappop(queue)
            if d>best[u]:continue
            for v,w,line in graph[u]:
                if d+w<best.get(v,np.inf):
                    best[v]=d+w
                    pred[v]=u,line
                    heappush(queue,(d+w,v))
        for dest in by_id:
            v=(dest,0)
            if v not in best:
                raise ValueError('Unconnected task group')
            if k==dest and len(modes)>1:continue
            costs[k,dest]=best[v]
            chunks=[]
            while v!=source:
                v,leg=pred[v]
                chunks.append(leg)
            routes[k,dest]=[x for chunk in reversed(chunks) for x in chunk]
    first=entry if entry is not None else min(by_id)
    if first not in by_id:
        raise ValueError('Unknown entry task')
    order,air_s=shared_entry_cycle(first,costs)
    times=[0.];joints=[by_id[first]['q7'][0]];events=[]
    tool=modes[0]['tool']
    def append(phase,task,steps):
        start=times[-1]
        for q,dt in steps:
            if not np.isfinite(dt) or dt<=0:
                raise ValueError('Invalid duration')
            times.append(times[-1]+float(dt));joints.append(q)
        if times[-1]>start:
            events.append(dict(phase=phase,task=task,tool=tool,start=start,end=times[-1]))
    for k,nxt in zip(order,order[1:]+order[:1]):
        p=by_id[k]
        dt=p['durations_s'] if 'durations_s' in p else np.diff(p['time_s'])
        append('glue',k,zip(p['q7'][1:],dt,strict=True))
        append('air',nxt,routes[k,nxt])
    return dict(robot=modes[0]['robot'],tool=tool,order=list(order),air_s=air_s,
                time_s=times,q7=joints,events=events,joint_verified=False)

def attach_cycle(recovery, cycle):
    """Wrap a checked closed local cycle in an already checked reversible approach.

    Caller verifies direction-independent air constraints and all fleet pairs.
    """
    if recovery['stage']!='static_pass' or recovery['robot']!=cycle['robot']:
        raise ValueError('Different robot or unchecked approach')
    path=recovery['trip']
    approach,bead,_=path['events']
    events=cycle['events']
    first=next(i for i,e in enumerate(events) if e['task']==bead['task'] and e['phase']=='glue')
    if any(e['tool']!=bead['tool'] for e in events):
        raise ValueError('Tool mismatch')
    n=path['time_s'].index(approach['end'])
    q=path['q7'][:n+1]
    t=path['time_s'][:n+1]
    seq=[approach]
    for e in events[first:]+events[:first]:
        a,b=(cycle['time_s'].index(e[k]) for k in ('start','end'))
        if tuple(q[-1])!=tuple(cycle['q7'][a]):
            raise ValueError('Disconnected local cycle')
        start=t[-1]
        t.extend(start+(x-e['start']) for x in cycle['time_s'][a+1:b+1])
        q.extend(cycle['q7'][a+1:b+1])
        seq.append(dict(e,start=start,end=t[-1]))
    if tuple(q[-1])!=tuple(q[n]) or seq[-1]['phase']!='air':
        raise ValueError('Missing return to approach')
    start=t[-1]
    t.extend(start+(t[n]-t[i]) for i in reversed(range(n)))
    q.extend(q[:n][::-1])
    seq[-1]=dict(seq[-1],phase='exit',task=seq[-2]['task'],end=t[-1])
    return dict(stage='static_pass',robot=cycle['robot'],anchor=recovery['anchor'],
                trip=dict(time_s=t,q7=q,events=seq),joint_verified=False)

def expand_trip(candidate, modes, bounds, edge, *, process, limit=8):
    """Try one connected subset of this solve's already checked traces.

    Rank neighbours in fractions of available axis travel. Distances only
    prioritize checks. Every inserted dry motion needs a separate approval.
    """
    r=candidate['robot']
    event=candidate['trip']['events'][1]
    first=event['task']
    same={m['task']:m for m in modes if (m['robot'],m['tool'])==(r,event['tool'])}
    # The approach ends on this exact stroke. A cached sibling may use a
    # different wrist posture even when the first process pose is identical.
    same[first]=dict(task=first,robot=r,tool=event['tool'],process=process)
    if len(same)<2:
        return None
    span=np.ptp(np.asarray(bounds,float),axis=1)
    span[span==0]=1.
    pairs=nearby_strokes(list(same.values()),{r:span},horizon_s=.06)
    selected={first:same[first]}
    links=[]
    tested=set()
    while len(selected)<limit:
        for _,a,i,b,j in pairs:
            left,right=a['task'],b['task']
            if (left in selected)==(right in selected) or (left,right) in tested:
                continue
            tested.add((left,right))
            x,y=a['process']['q7'][i],b['process']['q7'][j]
            if not np.array_equal(x,y) and edge(None,None,x,y)[1]:
                continue
            links.append(dict(a=left,b=right,i=i,j=j,route=[x,y]))
            selected.update({left:a,right:b})
            break
        else:
            break
    if not links:
        return None
    class Rejected(Exception):
        pass
    def dry(x,y):
        dt,failed=edge(None,None,x,y)
        if failed:
            raise Rejected
        return dt
    try:
        cycle=local_cycle(list(selected.values()),links,duration=dry,entry=first)
        if len(cycle['events'])!=2*len(selected):
            return None
        batch=attach_cycle(candidate,cycle)
        # The original single-stroke exit may use a different interior knot.
        path=candidate['trip']
        end=path['time_s'].index(path['events'][0]['end'])
        for i in range(end,0,-1):
            dt=dry(path['q7'][i],path['q7'][i-1])
            if dt>path['time_s'][i]-path['time_s'][i-1]+1e-10:
                return None
    except Rejected:
        return None
    batch.update(history=candidate['history'],bridge_nodes=candidate['bridge_nodes'],
                 group_tasks=cycle['order'])
    return batch
