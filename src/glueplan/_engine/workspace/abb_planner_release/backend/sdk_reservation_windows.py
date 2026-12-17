"""Event-exact shifts for a reserved group on a fixed task order.

The relative motion within each group never changes. Between groups all
geometry must be checked on the resulting clock before accepting a shift.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import chain, combinations
from time import perf_counter
from process_overlap_seeds import rail_region_groups
from math import isfinite
from sdk_exchange_search import _concurrency
from compose_current_execution import compose_execution


def _active_runs(spans, group):
    changes = Counter()
    for arm in group:
        for start, end in spans[arm]:
            changes[start] += 1
            changes[end] -= 1
    prev, count = None, 0
    for t in sorted(changes):
        if not changes[t]:
            continue
        if count:
            yield prev, t, count
        count += changes[t]
        prev = t


def offsets(spans, group, low, high):
    """Yield offset and exact times with >=N,...,>=2 open dispensers.

    Write the total overlap as the sum of the within-group overlaps and
    a correction for each pair of constant-count runs. Each correction
    is trapezoidal, so only four changes of slope per pair are needed.
    """
    group = frozenset(group)
    rest = set(spans) - group
    if not group or not rest or group - set(spans):
        raise ValueError("Select a nonempty proper subset of the active arms")
    if not (isfinite(low) and isfinite(high) and low <= high):
        raise ValueError("Invalid shift interval")
    levels = tuple(range(len(spans), 1, -1))
    baseline = _concurrency(spans, dict.fromkeys(group, low))
    value = [baseline[k] for k in levels]
    changes = defaultdict(Counter)
    changes[low]
    changes[high]
    if low <= 0 <= high:
        changes[0.]
    fixed = list(_active_runs(spans, rest))
    for a, b, m in _active_runs(spans, group):
        for c, d, n in fixed:
            if c - b >= high:
                break
            if d - a <= low:
                continue
            for t, sign in ((c-b, 1), (d-b, -1), (c-a, -1), (d-a, 1)):
                if t >= high:
                    continue
                jump = changes[max(t, low)]
                for i,k in enumerate(levels):
                    jump[i] += sign*((m+n >= k) - (m >= k) - (n >= k))
    slope = Counter()
    prev = low
    for t in sorted(changes):
        for i in range(len(value)):
            value[i] += (t-prev) * slope[i]
        yield t, tuple(max(0.,v) for v in value)
        slope.update(changes[t])
        prev = t





def _cuts(nodes,starts,waits,group):
    """Pairs of times where every member is already stopped with gun off."""
    active={}
    changes=[]
    for rid in group:
        for e in nodes[rid]:
            if e['event_code'] not in ('WAIT_START','WAIT_END'):
                continue
            if e['glue_on']:
                raise ValueError('A reservation cut cannot have a live gun')
            key=e['owner_id']
            if key.startswith('air_wait:'):
                owner,k=key[len('air_wait:'):].rsplit(':',1)
                hold=waits[rid][owner][k]
            elif key=='@initial:'+rid:
                owner=k=None
                hold=starts.get(rid,0.)
            else:
                continue
            changes.append((e['time_s'],int(e['event_code']=='WAIT_START'),rid,owner,k,hold))
    cuts=[]
    if min(starts.get(r,0.)for r in group)<=0.:
        cuts.append((0.,{r:(None,None,starts.get(r,0.)) for r in group}))
    for t,on,r,owner,k,h in sorted(changes):
        if not on:
            active.pop(r,None)
        else:
            active[r]=(owner,k,h)
            if len(active)==len(group):
                cuts.append((t,dict(active)))
    cuts.append((float('inf'),None))
    return cuts


def _controls(starts,waits,left,right,dt):
    new,holds=dict(starts),deepcopy(waits)
    for boundary,shift in ((left,dt),(right,-dt)):
        for r,(owner,k,_) in (boundary or {}).items():
            if owner is None:
                new[r]=max(0.,new.get(r,0.)+shift)
            else:
                holds[r][owner][k]=max(0.,holds[r][owner][k]+shift)
    return dict(start_delays_s=new,air_node_waits_s=holds)


def _intersections(points, thresholds):
    """Include feasible endpoints where a linear score crosses a lower bound."""
    prev=None
    for x,v in points:
        if prev:
            a,u=prev
            lo,hi=0.,1.
            for i,bound in enumerate(thresholds):
                d=v[i]-u[i]
                if abs(d)<1e-10:
                    if u[i]<bound-1.e-8:
                        hi=-1.
                        break
                elif d>0:
                    lo=max(lo,(bound-u[i])/d)
                else:
                    hi=min(hi,(bound-u[i])/d)
            if lo<=hi+1.e-10:
                for f in (lo,hi):
                    if 1.e-10<f<1.-1.e-10:
                        yield a+(x-a)*f,tuple(i+(j-i)*f for i,j in zip(u,v))
        if all(s>=b-1.e-8 for s,b in zip(v,thresholds)):
            yield x,v
        prev=x,v


def reservation_windows(profile,nodes,spans,ends,starts,waits,*,deadline_s=float('inf'),limit=12):
    """Shift complete motion blocks between shared closed-gun holds."""
    n=len(ends)
    if n<2 or not all(spans.values()):
        return []
    regions,_=rail_region_groups(profile,tuple(sorted(ends)))
    groups=[g for g in regions.values() if 1<len(g)<n]+[(r,)for r in sorted(ends)]
    base=_concurrency(spans,{})
    target=max(ends.values())
    levels=tuple(range(n,1,-1))
    candidates={}
    for group in groups:
        if perf_counter() >= deadline_s:
            break
        cuts=_cuts(nodes,starts,waits,group)
        for (l,left),(h,right) in combinations(cuts,2):
            if perf_counter()>=deadline_s:
                break
            low=-min(v[-1] for v in left.values())
            mobile=max(ends[r]for r in group)
            other=max(ends[r]for r in ends if r not in group)
            high=min(v[-1] for v in right.values())if right else target-mobile
            if high-low<1.e-8:
                continue
            sub={r:([(u,v) for u,v in series if l<=u<h] if r in group else series) for r,series in spans.items()}
            if not any(sub[r]for r in group):
                continue
            local=_concurrency(sub,{})
            thresholds=tuple(local[k] if k==n else 0. for k in levels)
            points=offsets(sub,group,low,high)
            if right is None and low<other-mobile<high:
                points=chain(offsets(sub,group,low,other-mobile),offsets(sub,group,other-mobile,high))
            options=[]
            points=list(points)
            constraints=[thresholds]
            if n>2:constraints.append((*thresholds[:-1],local[2]))
            for dt,value in chain.from_iterable(_intersections(points,v) for v in constraints):
                if abs(dt)<1e-8:
                    continue
                predicted=target if right else max(other,mobile+dt)
                score=tuple(base[k]+s-local[k] for k,s in zip(levels,value))
                # A longer all-arm overlap may replace two separate pair windows.
                # Requiring the combined pair duration to increase would forbid that.
                if score[0]<=base[n]+1.e-8 and (score[-1]<base[2]-1.e-8 or
                        (predicted>=target-1.e-8 and score[-1]<=base[2]+1.e-8)):
                    continue
                key=(round(predicted,8),-round(score[0],8),-round(score[-1],8),abs(dt))
                options.append((key,dt,predicted,score))
            seen=set()
            for key,dt,predicted,score in sorted(options):
                if round(dt,9) in seen:continue
                seen.add(round(dt,9))
                if len(seen)>3:break
                controls=_controls(starts,waits,left,right,dt)
                if not any(t<=1.e-8 for t in controls['start_delays_s'].values()) and len(controls['start_delays_s'])==n:
                    continue
                sig=(group,l,h,round(dt,9))
                candidates[sig]=(key,dict(group=group,offset_s=dt,from_s=l,until_s=h if right else None,
                                 predicted_Cmax_s=predicted,predicted_all_robot_s=score[0],
                                 predicted_two_or_more_s=score[-1],controls=controls))
    return [row for _,row in sorted(candidates.values(),key=lambda x:x[0])[:limit]]

def _risk_range(scores):
    """Range of mean predictions after removing any single pair window."""
    if len(scores)==1:
        return scores[0],scores[0]
    total=sum(scores)
    n=len(scores)-1
    return (total-max(scores))/n,(total-min(scores))/n


def _stable_order(records):
    """A lower risk outranks a better overlap only when the ranges separate."""
    result=[]
    while records:
        goal=min(r[0] for r in records)
        upper=min(r[2] for r in records if r[0]==goal)
        feasible=(i for i,r in enumerate(records) if r[0]==goal and r[1]<=upper)
        # The incoming order already prefers more pair time and less displacement.
        result.append(records.pop(next(feasible))[3])
    return result


def rank_windows(choices, components, profile, ranker, *, deadline_s=float('inf')):
    """Order real time windows by predicted interactions across the moving cut.

    Recompose native offset and hold events so the model sees both
    neighboring waits and exact tool transitions. No clocks are accepted here.
    """
    if not choices or ranker.disabled_reason:
        return choices
    ordered=[]
    for ordinal,c in enumerate(choices):
        if perf_counter()>=deadline_s:
            return choices
        start=perf_counter()
        group=set(c['group'])
        dt=c['offset_s']
        lo=c['from_s']
        hi=c['until_s']
        proposal=compose_execution(components,[],profile,events_only=True,**c['controls'])
        nodes={r:v['original_clock_nodes'] for r,v in proposal['command_chains'].items()}
        times={r:[e['time_s'] for e in rows]for r,rows in nodes.items()}
        # Sample approaching and departing points and process boundaries.
        horizon=ranker.model.forecast_horizon_s
        scores=[]
        for r in sorted(group):
            targets=[t for e,t in zip(nodes[r],times[r]) if lo+dt<=t and (hi is None or t<hi+dt) and
                     e['event_code'] in ('DISPENSE_START','DISPENSE_END')]
            if not targets:
                continue
            take={targets[round(j*(len(targets)-1)/5)]for j in range(6)}
            take.update((max(horizon,targets[0]-.4),targets[-1]+.4))
            for other in sorted(set(nodes)-group):
                a,b=sorted((r,other))
                for at in sorted(take):
                    if at<horizon:
                        continue
                    scores.append(ranker._forecast_pair(nodes,times,a,b,at))
        if not scores:
            return choices
        risk=sum(scores)/len(scores)
        lower,upper=_risk_range(scores)
        record=dict(kind='reservation_block_shift',group=sorted(group),offset_s=dt,
                    leave_one_window_out_range=[lower,upper],
                    model_sha256=ranker.model.model_sha256,mean_risk_score=risk,
                    peak_risk_score=max(scores),sampled_pair_windows=len(scores),
                    initial_rank=ordinal,physical_acceptance_claimed=False)
        ranker.proposals+=1
        ranker.windows+=len(scores)
        ranker.ranking_wall_s+=perf_counter()-start
        if len(ranker.trace)<16:
            ranker.trace.append(record)
        c['temporal_neural_ranking']=record
        goal=round(c['predicted_Cmax_s'],8),-round(c['predicted_all_robot_s'],8)
        ordered.append((goal,lower,upper,c))
    return _stable_order(ordered)

