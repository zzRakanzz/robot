"""Translate pairs of reservation timelines and measure exact process overlap.

All clocks are relative to each arm's first instruction, including any
retained mid-path waits. Results are timing proposals for geometric review.
"""
from itertools import product
from math import ceil, floor, isfinite
import numpy as np
from sdk_slack_overlap import _intersect
from sdk_exchange_search import _concurrency, _precedences_met


def overlap_curve(fixed,mobile,offsets):
    """Length of intersection after translating mobile by each offset.

    Each interval pair contributes a piecewise-linear trapezoid. The four
    endpoint differences are its slope changes. Integrate once on sorted knots.
    """
    offsets=np.asarray(offsets,dtype=float)
    if not fixed or not mobile:return np.zeros_like(offsets)
    x,y=np.array(fixed,dtype=float).T
    left,right=np.array(mobile,dtype=float).T
    knots=np.stack([x[:,None]-right,x[:,None]-left,y[:,None]-right,y[:,None]-left])
    delta=np.broadcast_to(np.array([1,-1,-1,1])[:,None,None],knots.shape).ravel()
    keys,order=np.unique(knots.ravel(),return_inverse=True)
    slopes=np.cumsum(np.bincount(order.ravel(),weights=delta))
    area=np.r_[0.,np.cumsum(np.diff(keys)*slopes[:-1])]
    return np.maximum(0.,np.interp(offsets,keys,area,left=0.,right=0.))


def paired_releases(spans,ends,pairs,offset_sets,*,bound_s,step_s,min_all_s,
                    min_two_s=0.,precedences=(),task_windows=None,keep_per_offset=3,
                    overlap_first=False):
    """Vary relative release within and between two cooperating pairs.

    Normalize the earliest start to zero. Both pair orders are allowed.
    The resource graph can choose any pairing of four distinct arms.
    """
    if len(pairs)!=2 or any(len(g)!=2 for g in pairs) or len(offset_sets)!=2:
        raise ValueError('Two pairs with relative release choices required')
    names=tuple(r for pair in pairs for r in pair)
    if len(set(names))!=4 or set(names)!=set(spans) or set(names)!=set(ends):
        raise ValueError('Pair partition must cover the active roster exactly')
    if not (step_s>0 and bound_s>0 and isfinite(step_s+bound_s) and keep_per_offset>0):
        raise ValueError('Invalid time domain')
    if precedences and not task_windows:raise ValueError('Task windows required for precedence constraints')
    def relative(pair,gap):
        u,v=pair
        times={u:max(0.,-gap),v:max(0.,gap)}
        end=max(ends[k]+times[k] for k in pair)
        active=_intersect(*[[(l+times[k],h+times[k]) for l,h in spans[k]]for k in pair])
        return times,end,active
    results=[]
    for da,db in product(*offset_sets):
        if not isfinite(da) or not isfinite(db):raise ValueError('Nonfinite relative start')
        first,fa,ia=relative(pairs[0],float(da))
        second,fb,ib=relative(pairs[1],float(db))
        if max(fa,fb)>bound_s:continue
        offsets=step_s*np.arange(ceil((fa-bound_s)/step_s),floor((bound_s-fb)/step_s)+1)
        values=overlap_curve(ia,ib,offsets)
        frontier=np.flatnonzero(values+1.e-9>=min_all_s)
        if not len(frontier):continue
        finish=np.maximum(fa-np.minimum(offsets,0.),fb+np.maximum(offsets,0.))
        # Best overlap first among translations at the same makespan.
        objectives=(-np.round(values[frontier],9),np.round(finish[frontier],9))
        order=frontier[np.lexsort(objectives[::-1] if overlap_first else objectives)]
        retained=0
        for idx in order:
            move=float(offsets[idx])
            starts={k:t-min(move,0.) for k,t in first.items()}
            starts.update({k:t+max(move,0.)for k,t in second.items()})
            if not _precedences_met(task_windows,starts,precedences):continue
            c=_concurrency(spans,starts)
            if c[4]+1e-9<min_all_s or c[2]+1e-9<min_two_s:continue
            results.append(dict(start_delays_s=starts,concurrency_s=c,predicted_Cmax_s=float(finish[idx]),
                predicted_all_robot_processing_s=c[4],accepted=False,joint_verified=False))
            retained+=1
            if retained>=keep_per_offset:break
    if overlap_first:
        return sorted(results,key=lambda p:(-round(p['predicted_all_robot_processing_s'],9),
                      round(p['predicted_Cmax_s'],9),-p['concurrency_s'][2]))
    return sorted(results,key=lambda p:(round(p['predicted_Cmax_s'],9),
                  -round(p['predicted_all_robot_processing_s'],9),-p['concurrency_s'][2]))

def joint_release_hints(components,profile,reference,oracle,*,deadline_s,
                        step_s=.125,keep=4,precedences=()):
    """Reopen waits on the exchanged order. Keep the relative timing of the
    already aligned pair and search both orientations of its complement.
    Geometric probes only exclude bad proposals. A new joint clock is mandatory.
    """
    from time import perf_counter
    from itertools import combinations,chain
    from compose_current_execution import compose_execution
    from sdk_exchange_search import _order_events
    stats=dict(probes=0,conflicts=0,relative_trials=0,stopped_by_deadline=False,retained=0)
    fixed=tuple(sorted(reference['pair_start_delays_s']))
    free=tuple(sorted(set(components['robot_chains'])-set(fixed)))
    if len(fixed)!=2 or len(free)!=2 or not reference['air_node_waits_s']:
        return [],stats
    starts=reference['start_delays_s']
    gap=starts[fixed[1]]-starts[fixed[0]]
    bound=reference['predicted_Cmax_s']-1e-7
    spans,ends,state,bounds=_order_events(compose_execution(components,[],profile,events_only=True))
    if max(ends.values())>bound:return [],stats
    minimum=reference['predicted_all_robot_processing_s']
    two=reference['concurrency_s'].get(2,reference['concurrency_s'].get('2',0.))
    a,b=free
    ticks=range(ceil((ends[a]-bound)/step_s),floor((bound-ends[b])/step_s)+1)
    ordered=sorted(ticks,key=lambda i:(max(ends[a]-min(0.,i*step_s),ends[b]+max(0.,i*step_s)),abs(i)))
    recent={pair:[] for pair in combinations(sorted(ends),2)}
    visited={}
    def allow(x,y,dt):
        key=x,y,dt
        if key in visited:return visited[key]
        previous=recent[x,y]
        lo=min(0.,dt);hi=max(ends[x],ends[y]+dt)
        common=_intersect(spans[x],[(l+dt,h+dt) for l,h in spans[y]])
        if sum(h-l for l,h in common)+1.e-9<minimum:
            visited[key]=False
            return False
        probes=chain((v for l,h in reversed(previous[-6:])for v in (l,h+dt)),
                     ((l+h)/2 for l,h in sorted(common,key=lambda p:p[0]-p[1])),
                     (lo,hi),(k*scale for scale in (3.,.5,.125) for k in range(ceil(lo/scale),ceil(hi/scale))))
        seen=set()
        for t in probes:
            if t in seen or not lo<=t<=hi:continue
            if perf_counter()>=deadline_s:
                stats['stopped_by_deadline']=True
                return False
            seen.add(t)
            stats['probes']+=1
            result=oracle(x,state(x,t),y,state(y,t-dt))
            if result['status']!='clear':
                previous.append((t,t-dt))
                stats['conflicts']+=1
                visited[key]=False
                return False
        visited[key]=True
        return True
    found=[]
    for tick in ordered:
        if perf_counter()>=deadline_s:
            stats['stopped_by_deadline']=True
            break
        dt=tick*step_s
        fastest=max(ends[a]-min(dt,0.),ends[b]+max(dt,0.))
        if len(found)>=keep and fastest>found[-1]['predicted_Cmax_s']+1.e-9:break
        stats['relative_trials']+=1
        opts=paired_releases(spans,ends,(free,fixed),([dt],[gap]),bound_s=bound,
                step_s=step_s,min_all_s=minimum,min_two_s=two,precedences=precedences,
                task_windows=bounds,keep_per_offset=keep)
        if not opts or (len(found)>=keep and opts[0]['predicted_Cmax_s']>found[-1]['predicted_Cmax_s']+1.e-9):continue
        if not allow(a,b,dt):continue
        for candidate in opts:
            delays=candidate['start_delays_s']
            if not all(allow(x,y,delays[y]-delays[x]) for x,y in recent):continue
            windows=[(0.,candidate['predicted_Cmax_s'])]
            for r,t in delays.items():
                windows=_intersect(windows,[(l+t,h+t)for l,h in spans[r]])
            if not windows:continue
            candidate.update(processing_windows_s=windows,air_node_waits_s={},
                             requires_full_clock=True,pair_start_delays_s={r:delays[r]for r in fixed})
            found.append(candidate)
        found.sort(key=lambda p:(round(p['predicted_Cmax_s'],9),-p['predicted_all_robot_processing_s'],
                                 -p['concurrency_s'][2]))
        del found[keep:]
    stats['retained']=len(found)
    return found,stats


def advance_prefixes(spans,starts,*,step_s,minimum_s,keep_per_gap=8):
    """Advance a processing prefix and return the same time inside one gun-off gap.

    Only start slack is consumed. All later reservations stay at their original
    times. A candidate still needs a real air node, a hold and joint review.
    """
    if set(spans)!=set(starts) or step_s<=0 or not isfinite(step_s) or keep_per_gap<1:
        raise ValueError('Expected common clock and positive search step')
    if len(spans)<2 or not all(spans.values()):return []
    shifted={r:[(l+starts[r],h+starts[r])for l,h in runs]for r,runs in spans.items()}
    proposals=[]
    for r,delay in starts.items():
        if delay<step_s or len(spans[r])<2:continue
        others=None
        for p,intervals in shifted.items():
            if p!=r:others=intervals if others is None else _intersect(others,intervals)
        if not others:continue
        original=sum(h-l for l,h in _intersect(others,shifted[r]))
        ticks=step_s*np.arange(1,floor(delay/step_s)+1)
        total=np.full_like(ticks,original)
        for i,(l,h) in enumerate(shifted[r][:-1]):
            total+=overlap_curve(others,[(l,h)],-ticks)-sum(b-a for a,b in _intersect(others,[(l,h)]))
            if shifted[r][i+1][0]<=h:continue
            ok=np.flatnonzero((total>=minimum_s-1e-9)&(total>original+1e-9))
            for idx in ok[np.argsort(-np.round(total[ok],9),kind='stable')[:keep_per_gap]]:
                proposals.append(dict(robot=r,cut=i,at=spans[r][i][1],until=spans[r][i+1][0],
                    advance=float(ticks[idx]),all_processing_s=float(total[idx]),joint_verified=False))
    return sorted(proposals,key=lambda p:(-round(p['all_processing_s'],9),p['advance'],p['at']))


