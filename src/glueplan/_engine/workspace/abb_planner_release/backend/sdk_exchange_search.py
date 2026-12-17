"""Search whole task-group exchanges after repeated timing conflicts.

Every proposal requires fresh common-time qualification. No robot names, task
indices or station-specific delays participate in the search.
"""
from bisect import bisect_right
from collections import Counter
from itertools import chain, combinations, islice
from math import ceil, floor, fsum, isfinite
from time import perf_counter

from compose_current_execution import compose_execution
from sdk_gate_exchange import order_candidates, paths_of, align_pair
from sdk_slack_overlap import _intersect, _intervals
from shared_route_common_time import _state


def _position(path, t):
    ts=path['time_s']
    i=bisect_right(ts,t)-1
    if i<0 or t>ts[-1]:
        raise ValueError('Insufficient path on one side of the splice')
    if t==ts[i]:
        return path['q7'][i]
    fraction=(t-ts[i])/(ts[i+1]-ts[i])
    return [u+(v-u)*fraction for u,v in zip(path['q7'][i],path['q7'][i+1])]


def splice_motion(components, robot, cuts, *, window_s, speed_limits):
    """One-sided mean q velocities and the corresponding finite difference.

    q = (rail m, joint radians). Acceleration is a diagnostic over the
    indicated window; a piecewise linear curve does not define a finite
    instantaneous acceleration at a corner.
    """
    if not isfinite(window_s) or window_s<=0 or len(speed_limits)!=7 or not all(
            isfinite(x) and x>0 for x in speed_limits):
        raise ValueError('Positive velocity limits and time window required')
    paths=paths_of(components,robot)
    rows=[]
    for (a,i),(b,j) in zip(cuts,(*cuts[1:],cuts[0])):
        first=paths[a];second=paths[b]
        x=first['time_s'][i];y=second['time_s'][j]
        q=first['q7'][i]
        if q!=second['q7'][j]:
            raise ValueError('Different physical states at splice')
        if min(x-first['time_s'][0],first['time_s'][-1]-x,second['time_s'][-1]-y)<window_s:
            rows.append(dict(incoming=a,outgoing=b,status='window_outside_air_path'))
            continue
        vin=[(u-v)/window_s for u,v in zip(q,_position(first,x-window_s))]
        def outgoing(p,t):
            vout=[(v-u)/window_s for u,v in zip(q,_position(p,t+window_s))]
            return dict(velocity=vout,mean_acceleration=[(v-u)/window_s for u,v in zip(vin,vout)],
                        max_speed_ratio=max(max(abs(u),abs(v))/cap
                                            for u,v,cap in zip(vin,vout,speed_limits)))
        rows.append(dict(incoming=a,outgoing=b,status='sampled',incoming_velocity=vin,
                         before=outgoing(first,x),after=outgoing(second,y)))
    return dict(window_s=window_s,splices=rows)


def _probes(spans, ends, pair, dt, witnesses, overlap):
    a,b=pair
    lo=max(0.,dt); hi=min(ends[a],ends[b]+dt)
    for u,v in reversed(witnesses[-4:]):
        yield u
        yield v+dt
    for l,h in sorted(overlap,key=lambda w:w[0]-w[1]):
        yield (l+h)/2
    for fraction in (.5,.25,.75,.1,.9):
        yield lo+fraction*(hi-lo)
    for r,shift in ((a,0.),(b,dt)):
        for start,_ in spans[r]:
            yield start+shift
    for step in (1.,.1):
        for i in range(ceil((hi-lo)/step)):
            yield lo+i*step


def _pair_proposals(spans,ends,pair,bound,minimum,step):
    a,b=pair
    if not spans[a] or not spans[b]:
        return
    lower=max(ends[a]-bound,spans[a][0][0]-spans[b][-1][1])
    upper=min(bound-ends[b],spans[a][-1][1]-spans[b][0][0])
    for n in range(floor(upper/step),ceil(lower/step)-1,-1):
        dt=n*step
        both=_intersect(spans[a],[(l+dt,h+dt) for l,h in spans[b]])
        if both and fsum(h-l for l,h in both)+1e-9>=minimum:
            yield dt,both


def _order_events(raw):
    roster=raw['command_chains']
    events=raw['original_events']
    _,spans,ends=_intervals(dict(native_request=dict(shared_profile=dict(robots=roster)),
                                 common_clock=dict(original_events=events)))
    nodes={r:c['original_clock_nodes'] for r,c in roster.items()}
    times={r:[e['time_s'] for e in q] for r,q in nodes.items()}
    def state(r,t):
        return _state(nodes[r],max(0.,t),times[r])
    boundaries={}
    for e in events:
        if e['event_code']=='DISPENSE_START':
            boundaries[e['seam_id']]=[e['robot_id'],e['time_s'],None]
        elif e['event_code']=='DISPENSE_END':
            boundaries[e['seam_id']][2]=e['time_s']
    return spans,ends,state,boundaries


def _precedences_met(bounds,delays,precedences):
    for before,after in precedences:
        ra,_,end=bounds[before]
        rb,start,_=bounds[after]
        if end+delays.get(ra,0.)>start+delays.get(rb,0.)+1e-9:
            return False
    return True


def _concurrency(spans,shifts):
    changes=Counter()
    for r,intervals in spans.items():
        for l,h in intervals:
            changes[l+shifts.get(r,0.)]+=1
            changes[h+shifts.get(r,0.)]-=1
    last=0.;busy=0;duration=Counter()
    for t in sorted(changes):
        duration[busy]+=t-last
        busy+=changes[t]
        last=t
    return {n:fsum(duration[k] for k in range(n,len(spans)+1)) for n in range(1,len(spans)+1)}


def search_exchanges(components,execution,profile,conflict_pairs,oracle,*,
                     deadline_s,maximum_orders=6,step_s=.25,precedences=(),
                     progress=None,keep=4):
    """Search both arms of the dominant conflict, keeping peer waits fixed.

    Rejections are backed by sampled contact evidence or timing constraints.
    A returned order is a proposal, never an inferred geometry pass.
    """
    if step_s<=0 or not isfinite(step_s) or maximum_orders<1 or keep<1:
        raise ValueError('Positive search step, order count and retention required')
    if components['profile_id']!=profile.profile_id:
        raise ValueError('Different station profile')
    roster,original,finishes=_intervals(execution)
    order={r:[op['task_id'] for op in ops] for r,ops in components['robot_chains'].items()}
    if set(roster)!=set(order):
        raise ValueError('Mismatched robot roster')
    for r in roster:
        if order[r]!=[e['seam_id'] for e in execution['common_clock']['original_events']
                     if e['event_code']=='DISPENSE_START' and e['robot_id']==r]:
            raise ValueError('Timing evidence is from a different task order')
    limit=max(finishes.values())
    original_overlap=_concurrency(original,{})
    minimum=original_overlap[len(roster)]
    stats=dict(orders=[],source_overlap_s=original_overlap,source_Cmax_s=limit,
               stopped_by_deadline=False,accepted=False,queries=0)
    counts=Counter()
    for row in conflict_pairs:
        a,b=sorted(row['robots'])
        if a!=b and a in roster and b in roster and row['count']>0:
            counts[a,b]+=row['count']
    if not counts:
        return [],stats
    pair=max(sorted(counts),key=counts.get)
    stats['pair']=pair
    a,b=pair
    fixed={r:execution['start_delays_s'].get(r,0.) for r in roster if r not in pair}
    waits={r:w for r,w in execution['air_node_waits_s'].items() if r not in pair}
    best=[]
    def rank(row):
        return (round(row['predicted_Cmax_s'],8),-round(row['predicted_all_robot_processing_s'],9),
                -row['concurrency_s'].get(2,0.))
    precedences=tuple(precedences)
    options=order_candidates(components,pair,precedences=precedences)
    for candidate in islice(options,maximum_orders):
        if perf_counter()>=deadline_s:
            stats['stopped_by_deadline']=True
            break
        alt=candidate['components']
        raw=compose_execution(alt,[],profile,start_delays_s=fixed,air_node_waits_s=waits,events_only=True)
        if raw['status']!='original_event_time_curves':
            continue
        spans,ends,state,bounds=_order_events(raw)
        del raw
        log=dict(robot_id=candidate['robot_id'],cuts=candidate['cuts'],offsets=0,
                 pair_conflicts=0,other_conflicts=0,aligned=0)
        stats['orders'].append(log)
        witnesses=[]
        def clear(left,right,x,y):
            stats['queries']+=1
            return oracle(left,state(left,x),right,state(right,y))['status']=='clear'
        for dt,overlap in _pair_proposals(spans,ends,pair,limit,minimum,step_s):
            if perf_counter()>=deadline_s:
                stats['stopped_by_deadline']=True
                break
            log['offsets']+=1
            lo=max(0.,dt);hi=min(ends[a],ends[b]+dt)
            seen=set()
            for t in _probes(spans,ends,pair,dt,witnesses,overlap):
                if t in seen or t<lo or t>hi:continue
                seen.add(t)
                if not clear(a,b,t,t-dt):
                    witnesses.append((t,t-dt))
                    log['pair_conflicts']+=1
                    break
            else:
                for plan in align_pair(spans,ends,pair,dt,completion_bound_s=limit,minimum_overlap_s=minimum):
                    shifts=plan['pair_start_delays_s']
                    if not _precedences_met(bounds,shifts,precedences):continue
                    log['aligned']+=1
                    plan['concurrency_s']=_concurrency(spans,shifts)
                    if len(best)>=keep and rank(plan)>=rank(best[-1]):continue
                    if perf_counter()>=deadline_s:
                        stats['stopped_by_deadline']=True
                        break
                    finish=plan['predicted_Cmax_s']
                    probes=chain(((u+v)/2 for u,v in plan['processing_windows_s']),
                                 (0.,finish),(i*.5 for i in range(1,ceil(finish*2))))
                    if any(not clear(x,y,t-shifts.get(x,0.),t-shifts.get(y,0.))
                           for t in probes for x,y in combinations(roster,2)
                           if x in pair or y in pair):
                        log['other_conflicts']+=1
                        continue
                    sequence={r:[op['task_id'] for op in ops] for r,ops in alt['robot_chains'].items()}
                    best.append(dict(plan,order=sequence,changed_robot=candidate['robot_id'],
                        cuts=candidate['cuts'],start_delays_s={**fixed,**shifts},air_node_waits_s=waits,
                        source_assignment_id=components['assignment_id'],
                        profile_id=profile.profile_id,component_run_id=alt['run_id'],
                        requires_full_clock=True,requires_static_evidence=True))
                    best.sort(key=rank)
                    del best[keep:]
        if progress:progress(dict(log,queries=stats['queries'],retained=len(best)))
        del state
    return best,stats


def advance_critical(components,profile,proposal,oracle,*,deadline_s,step_s=.25,
                     minimum_two_s=0.,precedences=(),keep=3):
    """Exploit the critical robot's release slack after changing the order.

    Preserve all other commands including start delays and final holds.
    Require non-decreasing full-roster overlap and a strict makespan gain.
    """
    from sdk_gate_exchange import exchange
    if step_s<=0 or not isfinite(step_s) or keep<1:
        raise ValueError('Invalid phase grid')
    alt=exchange(components,proposal['changed_robot'],proposal['cuts'])
    if (alt['run_id']!=proposal['component_run_id'] or components['profile_id']!=profile.profile_id
            or proposal['source_assignment_id']!=components['assignment_id']):
        raise ValueError('Different source order')
    raw=compose_execution(alt,[],profile,air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
    spans,ends,state,bounds=_order_events(raw)
    del raw
    starts=proposal['start_delays_s']
    critical=max(ends,key=lambda r:ends[r]+starts[r])
    peers=sorted(set(ends)-{critical})
    options=[]
    for i in range(ceil(starts[critical]/step_s)):
        delays={**starts,critical:i*step_s}
        finish=max(ends[r]+delays[r] for r in ends)
        if finish>=proposal['predicted_Cmax_s']-1e-9:continue
        if not _precedences_met(bounds,delays,precedences):continue
        c=_concurrency(spans,delays)
        if (c[len(ends)]+1e-9<proposal['predicted_all_robot_processing_s']
                or c[2]+1e-9<minimum_two_s):continue
        options.append((finish,-round(c[len(ends)],9),-c[2],i,delays,c))
    stats=dict(critical=critical,options=len(options),queries=0,conflicts=[],stopped_by_deadline=False)
    recent={r:[] for r in peers}
    accepted=[]
    def screen(delays,finish):
        for r in sorted(peers,key=lambda x:-len(recent[x])):
            a=delays[critical];b=delays[r]
            both=_intersect([(l+a,h+a)for l,h in spans[critical]],[(l+b,h+b)for l,h in spans[r]])
            probes=chain((t for u,v in reversed(recent[r][-4:]) for t in (u+a,v+b)),
                         ((l+h)/2 for l,h in both),(0.,finish),
                         (i*s for s in (2.,.25,.1) for i in range(1,ceil(finish/s))))
            seen=set()
            detailed=[]
            # Probe inside close passes even when the coarse endpoints are clear.
            # A later full clock includes every source command as well.
            for t in chain(probes,detailed):
                if t in seen or not 0<=t<=finish:continue
                if perf_counter()>=deadline_s:
                    stats['stopped_by_deadline']=True
                    return False
                seen.add(t)
                ans=oracle(critical,state(critical,t-a),r,state(r,t-b))
                stats['queries']+=1
                if ans['status']!='clear':
                    recent[r].append((t-a,t-b))
                    stats['conflicts'].append(dict(peer=r,time_s=t,release_s=a,status=ans['status']))
                    return False
                if ans['lower_bound_m']<.03 and abs(t*10-round(t*10))<1e-7:
                    detailed.extend(round(t+j*.0125,9) for j in (-4,-3,-2,-1,1,2,3,4))
        return True
    for finish,_,_,i,delays,c in sorted(options):
        if stats['stopped_by_deadline']:break
        if not screen(delays,finish):continue
        windows=[(0.,finish)]
        for r,v in spans.items():
            windows=_intersect(windows,[(l+delays[r],h+delays[r])for l,h in v])
        accepted.append(dict(proposal,start_delays_s=delays,critical_robot=critical,
            processing_windows_s=windows,concurrency_s=c,predicted_Cmax_s=finish,
            pair_start_delays_s={r:delays[r]for r in proposal['pair_start_delays_s']},
            predicted_all_robot_processing_s=c[len(ends)]))
        if len(accepted)==keep:break
    return accepted,stats

