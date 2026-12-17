"""Schedule current-run chains by reserving motion on a common clock."""
from bisect import bisect_right
from functools import lru_cache
from itertools import combinations
from math import isfinite
import numpy as np
from .fleet_repair import check_peers
from .insertions import _check_clock


def delayed(path, seconds):
    if not isfinite(seconds) or seconds<0:
        raise ValueError('Invalid delay')
    if not seconds:
        return path
    wait=dict(start=0.,end=seconds,phase='wait',task=None,tool=path['events'][0]['tool'])
    events=[dict(e,start=e['start']+seconds,end=e['end']+seconds) for e in path['events']]
    return dict(time_s=[0.]+[t+seconds for t in path['time_s']],
                q7=[path['q7'][0]]+path['q7'],events=[wait]+events)


def _separate(bounds, before, after, delay):
    """Close one bound start[after] >= start[before] + delay in integer ticks.

    bounds is an all-pairs longest-path closure. Any improving path uses
    the new arc once, unless there is a positive cycle (no feasible clock).
    """
    if bounds[after][before]+delay>0:
        return None
    if bounds[before][after]>=delay:
        return bounds
    tail=bounds[after]
    return tuple(tuple(max(v,row[before]+delay+tail[j]) for j,v in enumerate(row))
                 if row[before]!=float('-inf') else row for row in bounds)


def _earliest(bounds):
    """Componentwise earliest nonnegative release times in a closed graph."""
    return tuple(map(max,zip(*bounds)))


def reserve_chains(chains, pose, distance, *, step_s=.5, screen_s=.25,
                   margin=.007, max_trials=1000, on_conflict=None, prior_witnesses=(),
                   finish_limit_s=None,forecast=None,shift_guide=None):
    """Search launch offsets. Every accepted clock gets a full all-pairs pass.

    Coarse screens can only reject. If one arm is parked at a conflict,
    extending that same hold preserves the conflict at the other arm's
    local time. All offsets with both arms moving are checked individually.
    """
    paths=chains['paths']
    if not paths or not all(isfinite(x) and x>0 for x in (step_s,screen_s,margin)):
        raise ValueError('Invalid reservation inputs')
    for p in paths.values():
        _check_clock(p)
    order=sorted(paths,key=lambda r:-paths[r]['time_s'][-1])
    lengths={r:paths[r]['time_s'][-1] for r in order}
    pairs=list(combinations(order,2))
    # Prioritize longest chains. Test the nearest still-unblocked delay on
    # each conflicting arm; never postpone an entire fleet as a repair.
    from heapq import heappush,heappop
    initial=(0,)*len(order)
    index={r:i for i,r in enumerate(order)}
    root=tuple(tuple(0 if a==b else float('-inf') for b in order) for a in order)
    queue=[(max(lengths.values()),0,.5,initial,root)]
    unranked={}
    visited={root}
    blocked=set()
    lower={pair:float('-inf') for pair in pairs}
    upper={pair:float('inf') for pair in pairs}
    def forbidden(a,b,k):
        return (a,b,k) in blocked or not lower[a,b]<k<upper[a,b]
    screened=set()
    hints={key:[] for key in pairs}
    probes={}
    for row in prior_witnesses:
        pair=tuple(row['pair'])
        if pair in hints:
            probes[pair,float(row['shift_s'])]=float(row['time_a_s'])
    @lru_cache(maxsize=768)
    def at(r,t):
        p=paths[r]
        T,Q=p['time_s'],p['q7']
        j=bisect_right(T,t)
        if j==0 or j==len(T):
            return pose(r,np.asarray(Q[0 if not j else -1],float))
        x=np.asarray(Q[j-1],float)
        return pose(r,x+(Q[j]-x)*((t-T[j-1])/(T[j]-T[j-1])))
    def probe(a,b,delta):
        def failed(t):
            gap=distance(at(a,t),at(b,t-delta))
            if not isfinite(gap):
                raise ValueError('Missing peer evidence')
            return gap<margin
        start=min(0.,delta)
        end=max(lengths[a],lengths[b]+delta)
        prior=probes.get(((a,b),delta))
        if prior is not None and start<=prior<=end and failed(prior):
            return prior
        for x,y in reversed(hints[a,b][-24:]):
            for t in (x,y+delta):
                if start<=t<=end and failed(t):
                    return t
        for t in np.arange(start,end,screen_s):
            if failed(t):
                return float(t)
        if failed(end):
            return end
    trials=0
    checks=0
    while queue and trials<max_trials:
        finish,wait,risk,ticks,bounds=heappop(queue)
        if finish_limit_s is not None and finish>finish_limit_s:
            break
        # A forecast can only change the order at equal finish and delay.
        # Postpone it until such a tie actually reaches the queue head.
        if bounds in unranked:
            pair,when=unranked.pop(bounds)
            if queue and queue[0][:2]==(finish,wait):
                pair_paths={k:delayed(paths[k],ticks[order.index(k)]*step_s) for k in pair}
                value=forecast(pair_paths,pair,when)
                risk=float(value) if value is not None and isfinite(value) else .5
                heappush(queue,(finish,wait,risk,ticks,bounds))
                continue
        trials+=1
        shifts=dict(zip(order,ticks))
        keys=[(a,b,shifts[b]-shifts[a]) for a,b in pairs]
        conflict=next((k for k in keys if forbidden(*k)),None)
        witness=None
        if conflict is None:
            for key in keys:
                if key in screened:
                    continue
                a,b,offset=key
                witness=probe(a,b,offset*step_s)
                if witness is not None:
                    conflict=key
                    break
                screened.add(key)
        if conflict is None:
            starts={r:v*step_s for r,v in shifts.items()}
            fleet={r:delayed(p,starts[r]) for r,p in paths.items()}
            report=check_peers(fleet,pose,distance,margin=margin)
            checks+=1
            if report['passed']:
                switches=[dict(e,time_s=e['time_s']+starts[e['robot_id']])
                          for e in chains['source_selections']]
                pending=chains['pending_connections']
                return dict(paths=fleet,starts=starts,peer_pass=True,report=report,
                            trials=trials,full_checks=checks,excluded=len(blocked),
                            pending_connections=list(pending),joint_verified=not pending,
                            selections=switches)
            conflict=next(k for k in keys if set(k[:2])==set(report['pair']))
            witness=report['time_s']-starts[conflict[0]]
        a,b,offset=conflict
        if witness is not None:
            blocked.add(conflict)
            tb=witness-offset*step_s
            if witness<=0 or tb>=lengths[b]:
                lower[a,b]=max(lower[a,b],offset)
            if tb<=0 or witness>=lengths[a]:
                upper[a,b]=min(upper[a,b],offset)
            hints[a,b].append((witness,witness-offset*step_s))
            if on_conflict:
                on_conflict(dict(pair=[a,b],shift_s=offset*step_s,time_a_s=witness,
                                 trial=trials,full_checks=checks))
        for r,sign in ((a,-1),(b,1)):
            if sign<0:
                delta=min(offset,upper[a,b])-1
            else:
                delta=max(offset,lower[a,b])+1
            while lower[a,b]<delta<upper[a,b] and (a,b,delta) in blocked:
                delta+=sign
            if witness is not None and shift_guide is not None:
                # Keep the peer at the witnessed time while delaying one arm.
                # Prediction decides whether to probe, never whether to exclude.
                when=witness+shifts[a]*step_s
                for _ in range(8):
                    if forbidden(a,b,delta):
                        break
                    extra=abs(delta-offset)*step_s
                    ta=witness-(extra if sign<0 else 0.)
                    tb=ta-delta*step_s
                    if ta<0 and tb<0:
                        break
                    shifted={k:delayed(paths[k],shifts[k]*step_s+(extra if k==r else 0.))
                             for k in (a,b)}
                    prediction=shift_guide(shifted,(a,b),when)
                    if prediction is None or not isfinite(prediction) or prediction<.5:
                        break
                    measured=distance(at(a,ta),at(b,tb))
                    if not isfinite(measured):
                        raise ValueError('Missing peer evidence')
                    if measured>=margin:
                        break
                    blocked.add((a,b,delta))
                    if on_conflict:
                        on_conflict(dict(pair=[a,b],shift_s=delta*step_s,time_a_s=ta,
                                         trial=trials,full_checks=checks))
                    delta+=sign
                    while lower[a,b]<delta<upper[a,b] and (a,b,delta) in blocked:
                        delta+=sign
            if forbidden(a,b,delta):
                continue
            # Split on opposite sides of the forbidden relative offset.
            # Preserve every previous separation, including indirect ones.
            i,j=(index[a],index[b]) if sign>0 else (index[b],index[a])
            child=_separate(bounds,i,j,sign*delta)
            if child is None or child in visited:
                continue
            visited.add(child)
            candidate=_earliest(child)
            finish=max(lengths[k]+v*step_s for k,v in zip(order,candidate))
            if finish_limit_s is not None and finish>finish_limit_s:
                continue
            risk=.5
            if forecast is not None and witness is not None:
                launch=candidate[index[a if sign>0 else b]]
                local=witness if sign>0 else witness-offset*step_s
                unranked[child]=((a,b),max(0.,local+launch*step_s))
                risk=float('-inf')
            heappush(queue,(finish,sum(candidate),risk,candidate,child))
    return dict(peer_pass=False,joint_verified=False,trials=trials,
                full_checks=checks,excluded=len(blocked))


def retime_chains(chains,edge_duration):
    """Rescale reviewed air edges before any inter-arm timing is assumed."""
    from .solo_timing import retime_solo
    paths={}
    clocks={}
    savings={}
    for r,p in chains['paths'].items():
        update=retime_solo({r:p},edge_duration)
        paths[r]=update['paths'][r]
        clocks[r]=dict(zip(p['time_s'],paths[r]['time_s']))
        if update['changed_edges']:
            savings[r]=update['saved_s']
    if not savings:
        return chains
    horizon=max(p['time_s'][-1] for p in paths.values()
                if any(e['phase']!='hold' for e in p['events']))
    for r,p in paths.items():
        if len(p['time_s'])==2 and len(p['events'])==1 and p['events'][0]['phase']=='hold':
            paths[r]=dict(p,time_s=[0.,horizon],events=[dict(p['events'][0],end=horizon)])
            clocks[r][p['time_s'][-1]]=horizon
    switches=[dict(e,time_s=clocks[e['robot_id']][e['time_s']])
              for e in chains['source_selections']]
    return dict(chains,paths=paths,source_selections=switches,joint_verified=False,
                air_saved_s=savings)


def reserve_with_returns(chains,pose,distance,duration,clearance,*,step_s,max_trials,progress,forecast=None,
                         edge_duration=None):
    """Compare launch clocks on the same task set, retaining a qualified incumbent."""
    from .park_links import compact_returns
    base=reserve_chains(chains,pose,distance,step_s=step_s,max_trials=max_trials,forecast=forecast)
    if chains['pending_connections']:return base
    short=compact_returns(chains,duration,clearance)
    if edge_duration is not None:
        short=retime_chains(short,edge_duration)
    if short is chains:return base
    limit=base['report']['makespan_s'] if base['joint_verified'] else None
    progress(dict(stage='fleet_returns',message='重排缩短关胶转场后的四机时间表',
                  connections=len(short.get('compact_returns',[])),baseline_s=limit,
                  air_saved_s=short.get('air_saved_s',{})))
    candidate=reserve_chains(short,pose,distance,step_s=step_s,max_trials=max_trials,
                             finish_limit_s=limit,forecast=forecast)
    use=candidate['joint_verified'] and (limit is None or candidate['report']['makespan_s']<=limit)
    chosen=candidate if use else base
    chosen['return_comparison']=dict(accepted=use,baseline_s=limit,
        candidate_s=candidate['report']['makespan_s'] if candidate['joint_verified'] else None,
        trials=candidate['trials'],changes=short.get('compact_returns',[]),
        air_saved_s=short.get('air_saved_s',{}))
    return chosen
