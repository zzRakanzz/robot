"""Generate alternative execution modes from the current station's air moves."""
from collections import Counter
import numpy as np
from .rail_seeds import rail_seeds
from .continuation import continue_curve
from .insertions import unassigned_park


def recovery_seeds(paths, curves, arms, *, travel_weight=.45, limit=5, interior=False, nearest_if_empty=False,
                   allowed_owners=None):
    """Rank seeds per curve. arms maps (robot, outlet) to registered models.

    Provide only paths from the current solve. A seed is an IK initial value,
    not an authorization to connect to the original path.
    """
    pools = {key: [] for key in curves}
    for robot, path in paths.items():
        q = np.asarray(path['q7'], float)
        index = {time: i for i, time in enumerate(path['time_s'])}
        mask = np.zeros(len(q), bool)
        if unassigned_park(path):
            mask[0]=True
        for e in path['events']:
            if e['phase'] in ('air','enter','exit'):
                mask[index[e['start']]:index[e['end']]+1] = True
        branches = {}
        if interior:
            for e in path['events']:
                if e['phase'] != 'glue':
                    continue
                a,b = index[e['start']],index[e['end']]
                ends = [i for i in (a,b) if mask[i]]
                if ends:
                    for j in range(a+1,b):
                        branches[j] = sorted(ends,key=lambda i:abs(i-j))
            mask[:] = False
            mask[list(branches)] = True
        if not mask.any():
            continue
        for (rid, tool),arm in arms.items():
            if rid != robot:
                continue
            # Preserve the original command indices for dry splice boundaries.
            # Only eligible rows can be selected by rail_seeds.
            points = np.zeros((len(q),3))
            points[mask] = [arm.process_point(x)[0] for x in q[mask]]
            axis = arm.point_and_jacobian(q[0])[2][:,0]
            for task,curve in curves.items():
                if allowed_owners is not None and rid not in allowed_owners[task]:
                    continue
                seeds = rail_seeds(q, points, curve, travel=arm.axis_bounds[0],
                    direction=axis, available=mask, travel_weight=travel_weight,
                    separation=.16, limit=limit,nearest_if_empty=nearest_if_empty)
                keep = []
                for s in seeds:
                    x = q[s['index']].copy()
                    # Adding a bounded delta back to its anchor can round one
                    # ULP outside the stop. Only project the generated E1 seed.
                    x[0] = np.clip(x[0] + s['displacement_m'], *arm.axis_bounds[0])
                    if any(np.linalg.norm(x-y)<.13 for y in keep):
                        continue
                    keep.append(x)
                    if interior:
                        s = dict(s, air_ends=branches[s['index']])
                    pools[task].append(dict(s, robot=rid, tool=tool, q=x.tolist()))
    for key, pool in pools.items():
        counts = Counter()
        ranked = []
        while pool:
            row = min(pool,key=lambda z:z['score']+.09*counts[z['robot'],z['tool']])
            counts[row['robot'],row['tool']] += 1
            pool.remove(row)
            ranked.append(row)
        pools[key] = ranked
    return pools


def rank_local_entries(paths,curves,arms,pools,axis_speeds,limit):
    """Prefer short joint moves to reachable targets before attempting a full stroke."""
    from .rail_seeds import follow_target
    speeds=np.asarray(axis_speeds,float)
    for task,seeds in pools.items():
        ranked=[]
        for i,s in enumerate(seeds[:min(24,limit*4)]):
            r,t=s['robot'],s['tool']
            arm=arms[r,t]
            q=follow_target(arm,s['q'],curves[task][s['goal']])
            if q is None:continue
            delta=q-paths[r]['q7'][s['index']]
            ranked.append((float(np.linalg.norm(delta/speeds)),i,float(np.linalg.norm(delta))))
        # A fast large wrist change can leave the local IK branch. Retain
        # low-displacement seeds alongside the minimum-time proposals.
        first=[]
        for pair in zip(sorted(ranked),sorted(ranked,key=lambda x:x[2])):
            for _,i,_ in pair:
                if i not in first:first.append(i)
            if len(first)>=min(limit,6):break
        first=first[:min(limit,6)]
        pools[task]=[seeds[i] for i in first]+[s for i,s in enumerate(seeds) if i not in first]


def local_entry_pools(paths, curves, arms, axis_speeds, limit, *, allowed_owners=None):
    """Use nearby process postures as IK seeds, retaining dry splice boundaries."""
    dry=recovery_seeds(paths,curves,arms,travel_weight=.16,limit=3 if axis_speeds is not None else 6,
                       allowed_owners=allowed_owners)
    if axis_speeds is None or not limit:
        return dry
    rank_local_entries(paths,curves,arms,dry,axis_speeds,limit)
    if limit<2:
        return dry
    interior=recovery_seeds(paths,curves,arms,travel_weight=.16,limit=3,interior=True,allowed_owners=allowed_owners)
    rank_local_entries(paths,curves,arms,interior,axis_speeds,limit)
    for task,rows in dry.items():
        alternatives=interior[task][:min(6,limit//2)]
        for i,seed in enumerate(alternatives):
            rows.insert(2*i+1,seed)
    return dry


def reproject_air_seeds(path, arm, curve, mode, clearance, *, limit=8, margin=.001):
    """Use a disconnected stroke to locate nearby dry poses, then solve anew."""
    if len(curve)<2:return
    from scipy.spatial import cKDTree
    from .rail_seeds import follow_target
    pts=np.asarray(curve,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    if not arc[-1]>0 or limit<1:return
    arc/=arc[-1]
    q=np.asarray(path['q7'],float)
    times=np.asarray(path['time_s'])
    dry=np.zeros(len(q),bool)
    for e in path['events']:
        if e['phase'] in ('air','enter','exit'):
            dry|=(times>=e['start'])&(times<=e['end'])
    ids=np.flatnonzero(dry)
    if not len(ids):return
    process=mode['process']
    trace=np.asarray(process['q7'],float)
    scale=np.array([1.5,1.,1.,1.,.45,.55,.35])
    distances,nearest=cKDTree(trace*scale).query(q[ids]*scale)
    chosen=[]
    for rank in np.argsort(distances):
        i=int(ids[rank])
        if any(np.linalg.norm((q[i]-q[h])*scale)<.18 for h,_ in chosen):continue
        chosen.append((i,int(nearest[rank])))
        if len(chosen)>=limit:break
    for blend in (0.,.5,.8,.25):
        for i,h in chosen:
            j=int(np.argmin(abs(arc-process['source_u'][h])))
            seed=(1-blend)*q[i]+blend*trace[h]
            target=follow_target(arm,seed,pts[j])
            if target is None:continue
            if all(clearance(q[i]+f*(target-q[i]))>=margin for f in (1.,.5,.25,.75,.1,.9)):
                yield dict(robot=mode['robot'],tool=mode['tool'],q=target.tolist(),
                           goal=j,index=i,blend=blend,
                           bridges=[dict(index=i,u=float(arc[j]),via=[])])



def probe_entry(path, arm, curve, seed, clearance, *, margin=.001):
    """Check local IK, an approach chord and the two ends before dense recovery.

    A miss rejects this direct proposal only. Keep indirect and repaired
    candidates in the search pool. No result replaces the final swept review.
    """
    from .rail_seeds import follow_target
    points=np.asarray(curve,float)
    origin=np.asarray(path['q7'][seed['index']],float)
    j=seed['goal']
    q=follow_target(arm,seed['q'],points[j])
    if q is None:
        return dict(stage='ik')
    for f in (1.,.5,.25,.75):
        if not clearance(origin+f*(q-origin))>=margin:
            return dict(stage='blocked',fraction=f)
    for k in sorted({0,len(points)-1}-{j}):
        end=follow_target(arm,q,points[k])
        if end is None or not clearance(end)>=margin:
            return dict(stage='endpoint',goal=k)
    return dict(stage='candidate',seed=dict(seed,q=q.tolist()),
                travel_m=abs(float(q[0]-origin[0])))


def follow_seed(arm, curve, seed, clearance, *, spacing=.012, margin=.001, clearance_cap=np.inf):
    """Follow the original ordered polyline starting at the selected knot."""
    p = np.asarray(curve, float)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if not np.isfinite(spacing) or spacing<=0 or arc[-1]<=0:
        raise ValueError('Positive spacing and a nonzero curve are required')
    grid = np.unique(np.r_[arc,np.linspace(0.,arc[-1],1+int(np.ceil(arc[-1]/spacing)))])
    ref = np.array([np.interp(grid,arc,col)for col in p.T]).T
    start = int(np.searchsorted(grid,arc[seed['goal']]))
    result = continue_curve(arm,ref,start,np.asarray(seed['q']),clearance,
                            margin=margin,radii=(.02,.055,.11,.16,.26),clearance_cap=clearance_cap)
    if result['failed'] is None:
        result['u'] = (grid/arc[-1]).tolist()
    else:
        result['blocked_u']=float(grid[result['failed']]/arc[-1])
    return result


def recover_trip(task, curve, path, arm, seed, clearance, duration_for, *,
                 margin=.001, tolerance=.0015, rounds=4, anchors=16,
                 accept_trip=None, max_connections=4, process_hint=None,
                 staged_anchors=0, on_trace=None, nearby=(), clearance_cap=np.inf):
    """Reconstruct a closed excursion from a current-run air move.

    clearance(q) returns metres, negative on any static rejection.
    duration_for(x,y,gun_on) must certify timing or raise. All motion is
    linear in joint space between knots. Peer checks remain mandatory.
    """
    from math import ceil
    from .continuation import repair_curve

    pts = np.asarray(curve, float)
    bounds = np.asarray(arm.axis_bounds)
    memo = {}
    def gap(q):
        key = tuple(q)
        if key not in memo:
            v = np.asarray(q)
            inside = ((bounds[:,0]<=v)&(v<=bounds[:,1])).all()
            memo[key] = float(clearance(v)) if inside else -1.
        return memo[key]

    if process_hint is None:
        nodes = follow_seed(arm, pts, seed, gap, margin=margin, clearance_cap=clearance_cap)
    else:
        # Use the current solve's disconnected segment as a proposal only.
        # Recheck knots and all interpolated edges against the requested curve.
        u=np.asarray(process_hint['source_u'],float)
        knots=np.asarray(process_hint['q7'],float)
        if (u.ndim!=1 or len(u)<2 or u[0]!=0. or u[-1]!=1. or
                not np.all(np.diff(u)>0) or knots.shape!=(len(u),len(bounds))
                or not np.isfinite(knots).all()):
            raise ValueError('Invalid process hint')
        nodes=dict(failed=None,u=u.tolist(),q7=knots.tolist())
    if nodes['failed'] is not None:
        return dict(stage='follow', feedback=nodes)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    arc /= arc[-1]
    def target(u):
        return np.array([np.interp(u,arc,col) for col in pts.T])
    def edge(u,v,x,y):
        gun = u is not None
        dt = float(duration_for(x,y,gun))
        if not np.isfinite(dt) or dt<=0:
            raise ValueError('Invalid segment duration')
        d = abs(np.subtract(x,y))
        step = (.005,.001,.002) if gun else (.025,.004,.01)
        n = max(2,ceil(dt/step[0]),ceil(d[0]/step[1]),ceil(d[1:].max()/step[2]))
        failed = []
        def sample(f):
            # At a joint stop, recomputing x + (y - x) can overshoot y
            # by one ulp. Check the commanded endpoint exactly.
            q = np.asarray(y) if f==1. else x+f*np.subtract(y,x)
            d=gap(q)
            if not d>=margin or (gun and not np.linalg.norm(
                    arm.process_point(q)[0]-target(u+f*(v-u)))<=tolerance):
                failed.append(float(f))
            return d
        # Refine near the acceptance boundary. This remains a discrete check.
        prev=sample(0.)
        for k in range(1,n+1):
            if failed and not gun:
                break
            now=sample(k/n)
            if margin<=min(prev,now)<=margin+.0001:
                mid=sample((k-.5)/n)
                if margin<=mid<=margin+.0001:
                    sample((k-.75)/n)
                    sample((k-.25)/n)
            prev=now
        failed.sort()
        return dt,failed

    if process_hint is not None:
        for k,(u,x) in enumerate(zip(nodes['u'],nodes['q7'])):
            if not np.linalg.norm(arm.process_point(np.asarray(x))[0]-target(u))<=tolerance:
                return dict(stage='refine',feedback=dict(reason='source_mismatch',failed=k))
            if not gap(x)>=margin:
                return dict(stage='refine',feedback=dict(reason='static',failed=k))
    process = repair_curve(arm,nodes['u'],nodes['q7'],target,gap,edge,
                           margin=margin,rounds=rounds,clearance_cap=clearance_cap)
    if process['failed'] is not None:
        return dict(stage='refine', feedback=process)
    if on_trace is not None:
        from copy import deepcopy
        on_trace(dict(task=task,robot=seed['robot'],tool=seed['tool'],
                      process=deepcopy(dict(q7=process['q7'],source_u=process['u'],
                                            durations_s=process['durations_s'])),
                      samples=len(memo),joint_verified=False))
    q = np.asarray(path['q7'],float)
    times = np.asarray(path['time_s'])
    air = np.zeros(len(times),bool)
    if unassigned_park(path):
        air[0]=True
    for e in path['events']:
        if e['phase'] in ('air','enter','exit'):
            air |= (times>=e['start'])&(times<=e['end'])
    line = process['q7']
    options = []
    for j in np.unique(np.linspace(0,len(line)-1,9,dtype=int)):
        cost = np.linalg.norm((q-line[j])*[.7,1,1,1,.6,.6,.35],axis=1)
        keep = []
        for i in np.argsort(cost):
            if len(keep)>=anchors:
                break
            if air[i] and cost[i]>0 and all(np.linalg.norm(q[i]-q[k])>=.18 for k in keep):
                keep.append(i)
                options.append((cost[i],int(i),int(j)))
    rejected=[]
    def connectors():
        ordered=sorted(options)
        for bridge in seed.get('bridges',()):
            i=bridge['index']
            if not air[i] or not 0<=bridge['u']<=1:
                continue
            j=int(np.argmin(np.abs(np.asarray(process['u'])-bridge['u'])))
            via=bridge['via']
            if all(gap(x)>=margin for x in via):
                yield i,j,via
        # Retrace part of a current-run stroke with the valve closed.
        # Only splice at air boundaries and recheck every edge for this tool.
        if seed.get('air_ends') and process_hint is None:
            k=seed['index']
            j=int(np.argmin(np.abs(np.asarray(process['u'])-arc[seed['goal']])))
            for i in seed['air_ends']:
                if not air[i] or i==k:
                    continue
                step=1 if i<k else -1
                via=[q[h].tolist() for h in range(i+step,k+step,step)]
                if np.array_equal(via[-1],line[j]):
                    via.pop()
                if all(gap(x)>=margin for x in via):
                    yield i,j,via
        if 'approach_path' in seed and process_hint is None:
            i=seed['index']
            j=int(np.argmin(np.abs(np.asarray(process['u'])-arc[seed['goal']])))
            via=seed['approach_path']
            if air[i] and all(gap(x)>=margin for x in via):
                yield i,j,via
        if 'approach_mid' in seed and process_hint is None:
            i=seed['index']
            j=int(np.argmin(np.abs(np.asarray(process['u'])-arc[seed['goal']])))
            mid=np.asarray(seed['approach_mid'],float)
            if air[i] and gap(mid)>=margin:
                yield i,j,[mid.tolist()]
        for _,i,j in ordered:
            yield i,j,[]
        if not staged_anchors:
            return
        from .bridge import staged_bridges
        seen=set()
        for _,i,j in ordered:
            if i in seen:
                continue
            seen.add(i)
            if len(seen)>staged_anchors:
                break
            for mid in staged_bridges(q[i],line[j],bounds,group_ends=(1,4,len(bounds))):
                if gap(mid)>=margin:
                    yield i,j,[mid.tolist()]
    for i,j,via in connectors():
        if i in rejected:
            continue
        a = q[i]
        route=[a,*via,line[j]]
        if any(not gap(np.asarray(x)+f*np.subtract(y,x))>=margin
               for x,y in zip(route,route[1:]) for f in (.1,.9,.5,.25,.75)):
            continue
        trip = dict(time_s=[0.], q7=[a.tolist()], events=[])
        for phase,points in [('air',via+line[:j+1][::-1]),('glue',line[1:]),
                             ('exit',line[j:-1][::-1]+via[::-1]+[a.tolist()])]:
            start = trip['time_s'][-1]
            for k,y in enumerate(points):
                if phase=='glue':
                    dt = process['durations_s'][k]
                else:
                    dt,failed = edge(None,None,trip['q7'][-1],y)
                    if failed:
                        break
                trip['time_s'].append(trip['time_s'][-1]+dt)
                trip['q7'].append(y)
            else:
                trip['events'].append(dict(phase=phase,task=task,tool=seed['tool'],
                                           start=start,end=trip['time_s'][-1]))
                continue
            break
        else:
            candidate=dict(stage='static_pass', robot=seed['robot'], anchor=i, trip=trip,
                           bridge_nodes=len(via),
                           history=process['history'], samples=len(memo),joint_verified=False)
            if nearby and accept_trip is not None:
                from .nearby_strokes import expand_trip
                batch=expand_trip(candidate,nearby,bounds,edge,process=process)
                if batch:
                    batch['samples']=len(memo)
                    if accept_trip(batch):
                        return batch
            if accept_trip is None or accept_trip(candidate):
                return candidate
            rejected.append(i)
            if len(rejected)>=max_connections:
                break
    if rejected:
        return dict(stage='peer_conflict',rejected_anchors=rejected,history=process['history'])
    return dict(stage='connection', attempts=len(options),history=process['history'])
