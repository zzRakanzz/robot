"""Retiming by moving a group of robots only at shared, gun-off reservations."""
from bisect import bisect_left
from itertools import combinations
from math import floor
from time import perf_counter

import numpy as np

from sdk_slack_overlap import _intersect
from sdk_paired_releases import overlap_curve
from sdk_exchange_search import _concurrency


def common(runs):
    iterator = iter(runs)
    joint = list(next(iterator))
    for record in iterator:
        joint = _intersect(joint, record)
    return joint


def shared_gaps(spans, selected):
    intervals = sorted(i for r in selected for i in spans[r])
    if not intervals:
        return []
    end = intervals[0][1]
    result = []
    for l, h in intervals[1:]:
        if l > end:
            result.append((end, l))
        end = max(h, end)
    return result


def waiting_sites(nodes, selected, gaps, *, limit=5, tolerance_s=.025):
    """Find near-simultaneous native gun-off nodes across a group, no interpolation."""
    valid = {r:[e for e in nodes[r] if e['event_code']=='PATH_SAMPLE'
                and not e['glue_on'] and 'air_source_node_index' in e
                and 'air_owner_id' in e] for r in selected}
    ts = {r:[e['time_s'] for e in valid[r]] for r in selected}
    result = []
    for l,h in gaps:
        index = {r:(bisect_left(ts[r],l+1.e-8),bisect_left(ts[r],h-1.e-8)) for r in selected}
        ref = min(selected,key=lambda r:index[r][1]-index[r][0])
        x,y = index[ref]
        sites = {}
        for event in valid[ref][x:y]:
            at = event['time_s']
            group = {ref:event}
            for r in selected:
                if r==ref:
                    continue
                x0,x1=index[r]
                if x0>=x1:
                    break
                j=bisect_left(ts[r],at,x0,x1)
                best=min((i for i in (j-1,j) if x0<=i<x1),key=lambda i:abs(ts[r][i]-at))
                group[r]=valid[r][best]
            if len(group)!=len(selected):
                continue
            times=[e['time_s'] for e in group.values()]
            distance=max(times)-min(times)
            k=int(limit*(at-l)/(h-l))
            if distance<=tolerance_s and (k not in sites or distance<sites[k][0]):
                sites[k]=(distance,group)
        if sites:
            result.append((l,h,[s for _,s in sorted(sites.values(),key=lambda item:item[0])]))
    return result


def best_offsets(blocks, reference, ticks, *, max_pauses=2):
    """Maximize exact common processing time with nondecreasing delays.

    One column for each total delay. A prefix maximum gives all possible
    strictly earlier predecessors in one pass. Ties prefer fewer waits.
    """
    n=len(ticks)
    if n==0 or not blocks:
        return None
    k=min(max_pauses,len(blocks)-1)+1
    ids=np.arange(n)
    cost=np.full((k,n),-np.inf)
    cost[0]=overlap_curve(reference, blocks[0], ticks)
    back=[]
    for segment in blocks[1:]:
        gains=overlap_curve(reference, segment, ticks)
        best=np.maximum.accumulate(cost[:-1],axis=1)
        prev=np.maximum.accumulate(np.where(cost[:-1]==best,ids,-1),axis=1)
        indices=np.full((k,n),-1,dtype=int)
        better=best[:,:-1]>cost[1:,1:]+1.e-9
        indices[1:,1:]=np.where(better,prev[:,:-1],-1)
        np.maximum(cost[1:,1:],best[:,:-1],out=cost[1:,1:],where=better)
        cost+=gains
        back.append(indices)
    j,i=np.unravel_index(np.round(cost,9).argmax(),cost.shape)
    val=cost[j,i]
    delays=[float(ticks[i])]
    for record in reversed(back):
        parent=record[j,i]
        if parent>=0:
            i=int(parent)
            j-=1
        delays.append(float(ticks[i]))
    return float(val),delays[::-1]


def cut_blocks(active, sites):
    """Adjacent overlaps with no common gun-off gap move together."""
    blocks=[]
    cuts=[]
    for span in active:
        if blocks:
            choices=[g for g in sites if blocks[-1][-1][1]<=g[0]+1.e-8 and span[0]>=g[1]-1.e-8]
            if choices:
                cuts.append(choices)
                blocks.append([])
        else:
            blocks.append([])
        blocks[-1].append(span)
    return blocks,cuts

def _changes(blocks, cuts, offsets):
    return [(offsets[i],offsets[i+1]-offsets[i],choices)
            for i,choices in enumerate(cuts) if offsets[i+1]>offsets[i]+1.e-9]


def shifts(nodes, spans, ends, starts, *, step_s=.125, horizon_s=4., max_pauses=2,
           deadline_s=float('inf')):
    """Protect the earliest launched arm as the reference for a moving group.

    Search only the locally advanced solutions. No lead-time slack is
    manufactured by moving the zero of the clock. All time units are seconds.
    """
    if step_s<=0 or max_pauses<0 or horizon_s<0:
        raise ValueError('Invalid scheduling grid')
    if len(ends)<3 or not all(spans.values()):
        return []
    last=max(ends,key=ends.get)
    lead=min((r for r in ends if r!=last),key=lambda r:(starts.get(r,0.),-ends[r]))
    group=tuple(sorted(set(ends)-{last,lead}))
    max_advance=min(starts.get(last,0.),horizon_s,ends[last]-max(ends[r]for r in ends if r!=last))
    if max_advance<=0.:
        return []
    sites=waiting_sites(nodes,group,shared_gaps(spans,group))
    blocks,cuts=cut_blocks(common(spans[r]for r in group),sites)
    if not blocks:
        return []
    threshold=_concurrency(spans,{})[len(ends)]
    candidates=[]
    slack=ends[last]-max(ends[r]for r in group)
    for i in range(floor(max_advance/step_s+1.e-9),0,-1):
        if perf_counter()>=deadline_s:
            break
        advance=i*step_s
        target=_intersect(spans[lead],[(a-advance,b-advance)for a,b in spans[last]])
        grid=step_s*np.arange(1+floor((slack-advance)/step_s+1.e-9))
        value,offsets=best_offsets(blocks,target,grid,max_pauses=max_pauses)
        if value+1.e-8<threshold:
            continue
        delays={r:float(starts.get(r,0.))for r in ends}
        delays[last]=max(0.,delays[last]-advance)
        for r in group:
            delays[r]+=offsets[0]
        candidates.append(dict(start_delays_s=delays,anchor=lead,critical=last,group=group,
                    advance_s=advance,initial_shift_s=offsets[0],offsets_s=offsets,
                    predicted_Cmax_s=ends[last]-advance,predicted_all_robot_s=value,
                    changes=_changes(blocks,cuts,offsets)))
    return candidates


def add_wait(waits, robot, node, duration):
    if (node['event_code']!='PATH_SAMPLE' or node['glue_on'] or
            node['robot_id']!=robot or duration<=0.):
        raise ValueError('Expected a native gun-off sample on the yielding robot')
    row=waits.setdefault(robot,{}).setdefault(node['air_owner_id'],{})
    key=str(node['air_source_node_index'])
    row[key]=row.get(key,0.)+duration


def retimed_state(state, robot, at, delta, holds):
    """Invert the piecewise time translation on the original seven-axis command."""
    t=at-delta
    for node,pause in holds:
        start=node['time_s']
        if t<start:
            break
        if t<start+pause:
            return dict(node,phase='hold',glue_on=False)
        t-=pause
    return state(robot,max(0.,t))


def _site_cost(ranker, state, active, robots, previous, current_shift, chosen, dt, site):
    # Only windows affected by the proposed stop enter its score. Comparing
    # the global peak would often compare an unrelated, unchanged contact.
    start=min(e['time_s'] for e in site.values())+current_shift
    holds={r:[*chosen.get(r,[]),(site[r],dt)] for r in active}
    def command(r,t):
        return retimed_state(state,r,t,previous[r],holds.get(r,[]))
    scores=[]
    for a,b in combinations(sorted(robots),2):
        if a not in active and b not in active:
            continue
        # Cover approach, arrest, occupancy, departure and resumption.
        for k in sorted({0.,min(.4,dt),dt*.5,dt,dt+.4,dt+1.}):
            target=start+k
            at=target-ranker.model.forecast_horizon_s
            if at<0.:
                continue
            history=[dict(time_s=t,robot_a=a,robot_b=b,state_a=command(a,t),state_b=command(b,t))
                     for t in (at-.1*i for i in reversed(range(8))) if t>=0.]
            pred=ranker.model.predict(history,ranker.describe,**ranker._normalizer(a,b))
            scores.append(pred['collision_risk_score'])
    if not scores:
        return None
    ranker.windows+=len(scores)
    ranker.proposals+=1
    return float(np.mean(scores))


def choose_sites(proposal, starts, waits, state, ranker, *, deadline_s=float('inf')):
    """The network selects an actual pause location within each shared idle gap."""
    from copy import deepcopy
    robots=proposal['start_delays_s']
    delta={r:start-starts.get(r,0.)for r,start in robots.items()}
    chosen={}
    plan=deepcopy(waits)
    trace=[]
    for offset,dt,choices in proposal['changes']:
        alternatives=[]
        for lo,hi,sites in choices:
            for site in sites:
                if perf_counter()>=deadline_s:
                    return None
                if getattr(ranker,'disabled_reason',None):
                    alternatives.append((None,site))
                    continue
                before=perf_counter()
                cost=_site_cost(ranker,state,proposal['group'],robots,delta,offset,chosen,dt,site)
                ranker.ranking_wall_s+=perf_counter()-before
                if cost is None:
                    continue
                alternatives.append((cost,site))
        if not alternatives:
            return None
        best=0 if alternatives[0][0] is None else min(range(len(alternatives)),key=lambda i:alternatives[i][0])
        trace.append(dict(wait_s=dt,selected=best,alternatives=[
            dict(score=cost,times_s={r:e['time_s']for r,e in node.items()})for cost,node in alternatives]))
        for r,e in alternatives[best][1].items():
            chosen.setdefault(r,[]).append((e,dt))
            add_wait(plan,r,e,dt)
    return dict(start_delays_s=robots,air_node_waits_s=plan),trace


