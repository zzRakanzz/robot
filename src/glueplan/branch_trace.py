"""Backtrack before loss of clearance on a continuous bead."""
import numpy as np
from .rail_seeds import follow_target
from .body_field import WIDE_RADII


def wrist_order(directions,weight):
    """Blend original and wrist-priority ranks while keeping the same proposals."""
    if not 0.<=weight<=1.:raise ValueError('Invalid wrist priority')
    ids=np.arange(len(directions))
    if not weight:return ids
    score=np.linalg.norm(directions[:,-3:],axis=1)-np.abs(directions[:,0])
    ranked=np.argsort(-score,kind='stable')
    if weight==1.:return ranked
    rank=np.empty_like(ids)
    rank[ranked]=ids
    return np.argsort((1.-weight)*ids+weight*rank,kind='stable')


def _targets(curve, seed, spacing):
    pts = np.asarray(curve, float)
    if (pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2
            or not np.isfinite(pts).all() or not 0 <= seed['goal'] < len(pts)
            or not np.isfinite(spacing) or spacing <= 0):
        raise ValueError('Invalid stroke or search spacing')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if not arc[-1] > 0:
        raise ValueError('Zero-length stroke')
    grid = np.unique(np.r_[arc, np.linspace(0., arc[-1], 1 + int(np.ceil(arc[-1]/spacing)))])
    refs = np.array([np.interp(grid, arc, col) for col in pts.T]).T
    start = int(np.searchsorted(grid, arc[seed['goal']]))
    return arc, grid, refs, start


def _directions(arm, q, weight):
    # Project unit joint directions onto the null space of the point Jacobian.
    jac = arm.point_and_jacobian(q)[2]
    basis = np.linalg.svd(jac, full_matrices=True)[2][3:]
    projected = basis.T @ basis
    usable = projected[np.linalg.norm(projected, axis=1) > .05]
    usable /= np.linalg.norm(usable, axis=1)[:, None]
    return usable[wrist_order(usable, weight)]


def _repair_turn(arm, refs, i, step, prev, q, weight, valid):
    lo, hi = np.asarray(arm.axis_bounds).T
    dirs = _directions(arm, q, weight)
    best_depth, best = -1, None
    for radius in (.025, .06, .12, .16):
        for direction in dirs:
            for sign in (1, -1):
                guess = np.clip(q + (sign * radius) * direction, lo, hi)
                candidate = follow_target(arm, guess, refs[i])
                if not valid(prev, candidate):
                    continue
                a = candidate
                depth = 0
                for k in (i + step, i + 2 * step):
                    if not 0 <= k < len(refs):
                        break
                    b = follow_target(arm, a, refs[k])
                    if not valid(a, b):
                        break
                    depth += 1
                    a = b
                if depth == 2:
                    return candidate
                if depth > best_depth:
                    best_depth, best = depth, candidate
    return best


def local_trace(arm, curve, seed, clearance, turn, stats, spacing=.005, margin=.001):
    """Follow both directions in arc length, retaining all original targets.

    seed['goal'] indexes an input point. A measured blocked interval can be
    supplied by diagnose_turn. A None result is an exhausted local search.
    """
    arc, grid, refs, start = _targets(curve, seed, spacing)
    stats['turns'] = []
    centre = follow_target(arm, seed['q'], refs[start])
    if centre is None or not clearance(centre) >= margin:
        return None

    def valid(prev, x):
        return (x is not None and np.max(abs(x - prev)) <= .17
                and clearance(x) >= margin and clearance((x + prev)/2) >= margin)

    path = np.empty((len(refs), len(centre)))
    path[start] = centre
    for step in (-1, 1):
        stop = -1 if step < 0 else len(refs)
        for i in range(start + step, stop, step):
            prev = path[i - step]
            q = follow_target(arm, prev, refs[i])
            if q is None:
                return None
            if not valid(prev, q):
                weight = 0.
                if turn is not None:
                    j = turn['edge']
                    if arc[j] <= grid[i] <= arc[j + 1]:
                        weight = turn['turn_score']
                stats['turns'].append([i, float(weight)])
                q = _repair_turn(arm, refs, i, step, prev, q, weight, valid)
                if q is None:
                    return None
            path[i] = q
    return dict(q7=path.tolist(), source_u=(grid/arc[-1]).tolist())


def _direct_trace(arm,refs,start,pose,clearance,margin):
    """Follow a newly accessible seed before spending queries on alternatives."""
    path=np.empty((len(refs),len(pose)))
    path[start]=pose
    for step in (-1,1):
        for i in range(start+step,-1 if step<0 else len(refs),step):
            prev=path[i-step]
            x=follow_target(arm,prev,refs[i])
            if x is None or np.max(abs(x-prev))>.17:return None
            if not clearance(x)>=margin or not clearance((prev+x)/2)>=margin:return None
            path[i]=x
    return path


def _merge_traces(traces, *, lead=0):
    """Allow a short first attempt, then merge outstanding scores lazily."""
    from heapq import heappush, heappop
    heap=[]
    for rank,steps in traces:
        try:
            score=next(steps)
            if not heap:
                for _ in range(lead):
                    score=next(steps)
        except StopIteration as result:
            yield rank,result.value
        else:
            heappush(heap,(-score,rank,steps))
    while heap:
        _,rank,steps=heappop(heap)
        try:
            score=next(steps)
        except StopIteration as result:
            yield rank,result.value
        else:
            heappush(heap,(-score,rank,steps))


def competing_traces(curve, branches, arms, clearance, order):
    """Return one result per blocked entry on this curve, in completion order.

    Keep each robot, nozzle, goal and local random stream together. Do not
    discard a second entry when the first trace cannot join the fleet.
    """
    from functools import partial
    def streams():
        for rank,b in branches.items():
            seed=b['proposal']
            r,t=seed['robot'],seed['tool']
            stats=b['stats']
            stats['competing_branches']=len(branches)
            check=partial(clearance,r,t)
            yield rank,_trace_steps(arms[r,t],curve,seed,check,expand_blocked=True,
                          stats=stats,score_expansion=order.scores,
                          turn_score=b['turn']['turn_score'] if b['turn'] else 0.)
    yield from _merge_traces(streams(),lead=24)


def branch_trace(arm,curve,seed,clearance,*,width=5,spacing=.005,margin=.001,
                 seed_number=0,progress=None,turn=None,continuous_priority=False,
                 expand_blocked=False,stats=None,rank_expansion=None,turn_score=0.):
    """Generate knots. Connections, tracking, timing and peers remain unchecked."""
    steps=_trace_steps(arm,curve,seed,clearance,width=width,spacing=spacing,margin=margin,
        seed_number=seed_number,progress=progress,turn=turn,continuous_priority=continuous_priority,
        expand_blocked=expand_blocked,stats=stats,rank_expansion=rank_expansion,turn_score=turn_score)
    return next(_merge_traces([(0,steps)]))[1]


def _trace_steps(arm,curve,seed,clearance,*,width=5,spacing=.005,margin=.001,
                 seed_number=0,progress=None,turn=None,continuous_priority=False,
                 expand_blocked=False,stats=None,rank_expansion=None,turn_score=0.,
                 score_expansion=None):
    """Yield priority only when about to query an expanded initial pose."""
    if stats is not None:
        stats.update(expanded=False,order_changed=False,seed_queries=0,first_hit=None)
    if width < 1:
        raise ValueError('Invalid branch width')
    arc,grid,refs,start=_targets(curve,seed,spacing)
    lo,hi=np.asarray(arm.axis_bounds).T
    rng=np.random.default_rng(seed_number)
    order=[start,*range(start-1,-1,-1),*range(start+1,len(grid))]
    states=[(0.,[np.asarray(seed['q'])])]
    for depth,i in enumerate(order):
        priority=0.
        if turn:
            j=turn['edge']
            if arc[j]<=grid[i]<=arc[j+1]:
                priority=turn['turn_score'] if continuous_priority else float(turn['adjust_wrist'])
        candidates=[]
        seen=[]
        for cost,history in states:
            prev=history[1] if depth and i==start+1 else history[-1]
            centre=follow_target(arm,prev,refs[i])
            if centre is None:continue
            J=arm.point_and_jacobian(centre)[2]
            null=np.linalg.svd(J,full_matrices=True)[2][3:]
            dirs=rng.normal(size=(24 if depth else 90,len(null)))@null
            dirs/=np.linalg.norm(dirs,axis=1)[:,None]
            # Keep the expansion decision on the same 24 local proposals.
            # Within each radius regime the network changes only their order.
            if expand_blocked and not depth:
                order_ids=np.r_[wrist_order(dirs[:24],priority),
                                24+wrist_order(dirs[24:],priority)]
            else:
                order_ids=wrist_order(dirs,priority)
            found=0
            # Keep each direction paired with its original perturbation radius.
            widen=False
            trials=[-1,*order_ids]
            for trial in range(len(trials)):
                # Only the unconnected seed can change posture freely. Keep the
                # same proposal count and solve back onto the original target.
                if expand_blocked and depth==0 and trial==25 and not found:
                    widen=True
                    if stats is not None:stats['expanded']=True
                    if rank_expansion is not None or score_expansion is not None:
                        if score_expansion is not None:
                            scores=np.asarray(score_expansion(arm,centre,refs[i],dirs[24:],turn_score))
                            if scores.shape!=(len(dirs)-24,) or not np.isfinite(scores).all():
                                raise ValueError('Expected a finite score for every wide probe')
                            order_wide=np.argsort(-scores,kind='stable')
                        else:
                            order_wide=np.asarray(rank_expansion(arm,centre,refs[i],dirs[24:],turn_score))
                        if not np.array_equal(np.sort(order_wide),np.arange(len(dirs)-24)):
                            raise ValueError('Expected a permutation of all wide probes')
                        trials[trial:]=(24+order_wide).tolist()
                        if stats is not None:
                            stats['field_ranked']=True
                            stats['order_changed']=not np.array_equal(order_wide,np.arange(len(order_wide)))
                n=trials[trial]
                if widen and score_expansion is not None:
                    yield float(scores[n-24])
                radius=WIDE_RADII[n%4] if widen else (.018,.046,.095,.155 if depth else .32)[(n+1)%4]
                guess=np.clip(centre if n<0 else centre+radius*dirs[n],lo,hi)
                x=follow_target(arm,guess,refs[i])
                if x is None or (depth and max(abs(x-prev))>.17):continue
                if any(np.linalg.norm(x-y)<.009 for y in seen):continue
                seen.append(x)
                if stats is not None:
                    if priority and n!=trial-1:stats['order_changed']=True
                    if not depth:stats['seed_queries']+=1
                if not clearance(x)>=margin:continue
                if not depth and stats is not None and stats['first_hit'] is None:
                    stats['first_hit']=stats['seed_queries']
                if depth and not clearance((prev+x)/2)>=margin:continue
                if widen and not found:
                    direct=_direct_trace(arm,refs,start,x,clearance,margin)
                    if direct is not None:
                        return dict(q7=direct.tolist(),source_u=(grid/arc[-1]).tolist())
                candidates.append((cost+np.linalg.norm(x-prev),history+[x]))
                found+=1
                if found>=(width*2 if len(states)==1 else 3):break
        if progress:progress(i,len(candidates),depth)
        if not candidates:return None
        candidates.sort(key=lambda c:c[0])
        states=[candidates.pop(0)]
        while candidates and len(states)<width:
            def value(c):
                separation=min(np.linalg.norm(c[1][-1]-s[1][-1]) for s in states)
                return separation-.12*c[0]
            j=max(range(len(candidates)),key=lambda n:value(candidates[n]))
            states.append(candidates.pop(j))
    q=states[0][1][1:]
    q[:start+1]=reversed(q[:start+1])
    return dict(q7=np.asarray(q).tolist(),source_u=(grid/arc[-1]).tolist())


def extend_partial(arm,curve,hint,clearance,*,width=3,spacing=.005,seed_number=0,overlap=0):
    """Extend a continuous interior trace at both ends in source order."""
    pts=np.asarray(curve,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    if arc[-1]<=0:return None
    arc/=arc[-1]
    u=np.asarray(hint['source_u'],float)
    q=np.asarray(hint['q7'],float)
    if q.shape!=(len(u),7) or not np.isfinite(q).all():return None
    if len(u)<2 or not np.all(np.diff(u)>0) or not 0<=u[0]<u[-1]<=1:return None
    if overlap<0:raise ValueError('Expected a nonnegative retreat')
    i=overlap if u[0]>0 else 0
    j=len(u)-1-(overlap if u[-1]<1 else 0)
    if i>=j:return None
    def at(s):return np.array([np.interp(s,arc,col)for col in pts.T])
    if any(np.linalg.norm(arm.process_point(x)[0]-at(s))>.0015 for x,s in zip(q[i:j+1],u[i:j+1])):return None
    nodes=q[i:j+1].tolist();progress=u[i:j+1].tolist()
    for k,head in sorted([(i,True),(j,False)],key=lambda z:u[i] if z[1] else 1-u[j]):
        s=u[k]
        if (head and s==0) or (not head and s==1):continue
        sub=np.vstack([pts[arc<s],at(s)]) if head else np.vstack([at(s),pts[arc>s]])
        if head:sub=sub[::-1]
        part=branch_trace(arm,sub,dict(goal=0,q=q[k]),clearance,width=width,
                          spacing=spacing,seed_number=seed_number)
        if not part:return None
        if np.max(abs(np.asarray(part['q7'][0])-q[k]))>.04:return None
        extra=part['q7'][1:]
        steps=[s*(1-x) if head else s+(1-s)*x for x in part['source_u'][1:]]
        if head:
            nodes=extra[::-1]+nodes
            progress=steps[::-1]+progress
        else:
            nodes+=extra
            progress+=steps
    if min(np.diff(progress))<=0:return None
    return dict(q7=nodes,source_u=progress)
