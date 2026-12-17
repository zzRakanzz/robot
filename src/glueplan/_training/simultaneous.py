from bisect import bisect_right
from math import ceil,floor


def require_overlap(clock, seconds, horizon):
    """Require one continuous valve-on interval shared by every assigned arm.

    _PassingOrder inserts waits only at valve-off nodes. Each bead therefore
    experiences a single delay, which shifts both ends by the same amount.
    Integer bounds round inwards. Feasibility is tested on the final clock.
    """
    if not 0<seconds<=horizon:
        raise ValueError('Invalid overlap interval')
    m=clock.model
    span=ceil(seconds*1000)
    tick=round(clock.tick*1000)
    start=m.new_int_var(0,floor(horizon*1000)-span,'common_start_ms')
    for r,p in clock.paths.items():
        alternatives=[]
        for e in p['events']:
            if e['phase']!='glue':
                continue
            left=ceil(e['start']*1000)
            right=floor(e['end']*1000)
            if right-left<span:
                continue
            i=bisect_right(clock.grid[r],e['start'])-1
            delay=clock.variables[r][i]*tick
            active=m.new_bool_var('')
            m.add(start>=left+delay).only_enforce_if(active)
            m.add(start+span<=right+delay).only_enforce_if(active)
            alternatives.append(active)
        m.add_exactly_one(alternatives)
    return start

from itertools import combinations, permutations, product
from math import factorial
import numpy as np
from glueplan.progress_retiming import _PassingOrder, _probe
from glueplan.fleet_repair import check_peers
from glueplan.insertions import _check_clock
from glueplan.window_schedule import _slice, _join


def _blocks(path):
    """Split only between independent excursions at the common parked state."""
    times=path['time_s']
    q=path['q7']
    cuts=[0.]
    for prev,nxt in zip(path['events'],path['events'][1:]):
        t=prev['end']
        if prev['phase']=='exit' and nxt['phase']=='air' and q[times.index(t)]==q[0]:
            cuts.append(t)
    return cuts+[times[-1]]


def _change(path,times,cuts,order):
    if order==tuple(range(len(order))):
        return path,times,np.arange(len(times))
    parts=[];time=[];indices=[];elapsed=0.
    for j in order:
        lo,hi=cuts[j:j+2]
        parts.append(_slice(path,lo,hi))
        idx=np.flatnonzero((times>=lo)&(times<hi))
        indices.extend(idx)
        time.extend(elapsed+(times[idx]-lo))
        elapsed+=hi-lo
    time.append(elapsed)
    indices.append(len(times)-1)
    return _join(parts),np.array(time),np.array(indices)


def _orders(cuts,limit,seed):
    sizes=[len(x)-1 for x in cuts.values()]
    identity=tuple(tuple(range(n)) for n in sizes)
    if limit==1:
        return [identity]
    rng=np.random.default_rng(seed)
    choices=1
    for n in sizes:
        choices*=factorial(n)
        if choices>4096:
            break
    if choices<=4096:
        orders=list(product(*[permutations(range(n)) for n in sizes]))
        rng.shuffle(orders)
        # Keep the original sequence as a wait-only candidate.
        orders.remove(identity)
        return [identity]+orders[:limit-1]
    orders={identity:None}
    for i in range(limit*2):
        if len(orders)==limit:
            break
        orders[tuple(tuple(map(int,rng.permutation(n)))for n in sizes)]=None
    return list(orders)


def synchronize(paths, pose, distance, *, horizon, common_s=0., rounds=48,
                probe=None, notify=None, order_limit=1, reviews=5, seed=56, learning=None):
    """Schedule one reviewed path per arm, without stretching any stroke.

    With order_limit>1 the caller authorizes reordering free, closed
    excursions from the same initial park. No mandatory precedence, waits
    or external interlocks may be present in that case. A zero common_s
    permits idle arms. Broad probes guide timing only. A missing result
    means no accepted schedule in this budget.
    """
    from ortools.sat.python import cp_model
    if (not paths or not np.isfinite(horizon) or not 0<=common_s<=horizon
            or min(order_limit,reviews,rounds)<1):
        raise ValueError('Invalid schedule request')
    for path in paths.values():
        _check_clock(path)
        if path['time_s'][-1]>horizon:
            return
        if order_limit>1 and (path['q7'][0]!=path['q7'][-1] or any(
                e['phase'] not in ('air','glue','exit') for e in path['events'])):
            raise ValueError('Expected freely reorderable closed excursions')
    broad_pose,broad_distance=(pose,distance) if probe is None else probe
    pairs=list(combinations(paths,2))
    times={};near={}
    for a,b in pairs:
        times[a],left=_probe(a,paths[a],broad_pose)
        times[b],right=_probe(b,paths[b],broad_pose)
        near[a,b]=np.array([[broad_distance(x,y)<.008 for y in right] for x in left])
        if learning:learning.collect(paths,(a,b),times[a],times[b],near[a,b])
        del left,right
    if learning:learning.state.fit('coordination')
    if not pairs:
        r=next(iter(paths))
        times[r]=np.asarray(paths[r]['time_s'])
    cuts={r:_blocks(p) for r,p in paths.items()}

    def prepare(order):
        moved={};t={};ix={}
        for r,seq in zip(paths,order):
            moved[r],t[r],ix[r]=_change(paths[r],times[r],cuts[r],seq)
        # One ULP prevents e.g. 4.45 s of slack becoming 88 instead of 89 ticks.
        clock=_PassingOrder(moved,float(np.nextafter(horizon,np.inf)))
        for a,b in pairs:
            clock.reserve(a,b,t[a],t[b],near[a,b][np.ix_(ix[a],ix[b])])
        if common_s:
            require_overlap(clock,common_s,horizon)
        if learning:learning.hints(clock)
        return clock

    orders=_orders(cuts,order_limit,seed)
    if len(orders)>1:
        ranked=[]
        for order in orders:
            clock=prepare(order)
            solver=cp_model.CpSolver()
            solver.parameters.num_search_workers=1
            solver.parameters.max_time_in_seconds=1.4
            status=solver.solve(clock.model)
            if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
                ranked.append((solver.objective_value,order))
        original=orders[0]
        orders=[o for _,o in sorted(ranked)[:reviews]]
        if common_s and original not in orders:
            orders=[original]+orders[:reviews-1]
    for order in orders:
        clock=prepare(order)
        for i in range(rounds):
            proposed=clock.propose()
            if not proposed:
                break
            conflicts=[]
            for a,b in pairs:
                result=check_peers({a:proposed[a],b:proposed[b]},pose,distance,step=.025)
                if not result['passed']:
                    conflicts.append(result)
            if not conflicts:
                result=check_peers(proposed,pose,distance,step=.005)
                if result['passed']:
                    return dict(paths=proposed,report=result,rounds=i+1,
                                required_s=common_s,block_order=dict(zip(paths,order)))
                conflicts.append(result)
            if learning:
                for fail in conflicts:learning.contact(proposed,fail)
                learning.state.fit('coordination')
            if notify:
                notify(dict(round=i+1,order=order,conflicts=conflicts))
            if not all(clock.feedback(*x['pair'],x['time_s']) for x in conflicts):
                break
            # propose() keeps only hints for the cumulative wait variables.
            # Refresh the crossing-order hints with the new parameters too.
            if learning and i+1<rounds:
                learning.hints(clock)

def improve_schedule(paths, prior, pose, distance, *, probe=None, notify=None, learning=None):
    """Keep coverage fixed. Try exchanging complete excursions at identical park poses."""
    if not prior or not prior['report']['passed'] or len(paths)<2:
        return prior
    if not any(len(_blocks(p))>2 for p in paths.values()):
        return prior
    if any(p['q7'][0]!=p['q7'][-1] or any(e['phase'] not in ('air','glue','exit')
               for e in p['events']) for p in paths.values()):
        return prior
    horizon=prior['report']['makespan_s']
    longest=min(max((e['end']-e['start'] for e in p['events'] if e['phase']=='glue'),
                    default=0.) for p in paths.values())
    overlap=.2 if longest>=.2 else 0.
    candidate=synchronize(paths,pose,distance,horizon=horizon,common_s=overlap,
            probe=probe,notify=notify,learning=learning,order_limit=8,reviews=4,rounds=16)
    if not candidate or not candidate['report']['passed']:
        return prior
    from glueplan.fleet_export import execution_summary
    def score(result):
        metrics=execution_summary(result['paths'])['execution_metrics']
        return metrics['makespan_s'],-metrics['simultaneous_all_s']
    return min((prior,candidate),key=score)
