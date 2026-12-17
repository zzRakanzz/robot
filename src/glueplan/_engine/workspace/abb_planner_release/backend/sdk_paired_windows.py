"""Redistribute gun-off waiting between two common dispensing intervals.
The exact current clock is a timing reference, never a collision certificate.
"""
from math import isfinite
from bisect import bisect_right
from itertools import combinations
from time import perf_counter
from sdk_slack_overlap import _intervals, _intersect

EPS = 1.e-8

def _common(span):
    chains = iter(span.values())
    windows = next(chains)
    for other in chains:
        windows = _intersect(windows, other)
    return windows

def _index(ex, robots, span, finish):
    # Gap k ends at the start of operation k. The final gap contains the exit.
    begins = {r: [] for r in robots}
    gates = {r: {} for r in robots}
    waits = {r: [(0, None, ex['start_delays_s'].get(r, 0.))] for r in robots}
    for e in sorted(ex['common_clock']['original_events'], key=lambda x:x['sequence']):
        r = e['robot_id']
        k = len(begins[r])
        if e['event_code']=='DISPENSE_START':
            begins[r].append(e)
        elif e['event_code']=='PATH_SAMPLE' and 'air_source_node_index' in e and not e['glue_on']:
            key = (e['air_owner_id'], str(e['air_source_node_index']))
            gates[r][k] = key
            v = ex.get('air_node_waits_s',{}).get(r,{}).get(key[0],{}).get(key[1],0.)
            if v:
                waits[r].append((k,key,v))
    data = {}
    for r in robots:
        if len(begins[r]) != len(span[r]) or not span[r]:
            return {}
        total = sum(v for k,key,v in waits[r])
        if abs(total-ex['start_delays_s'].get(r,0.)-sum(
                sum(nodes.values()) for nodes in ex.get('air_node_waits_s',{}).get(r,{}).values()))>EPS:
            return {}
        tasks = []
        for i,(a,b) in enumerate(span[r]):
            offset = sum(v for k,key,v in waits[r] if k<=i)
            tasks.append((i,a-offset,b-offset,offset))
        data[r] = dict(tasks=tasks, events=begins[r], waits=waits[r], gates=gates[r],
                       total=total, moving=finish[r]-total)
    return data

def _options(data, window, bound):
    low, high = window
    budget = bound-data['moving']
    for i,a,b,d in data['tasks']:
        if a>low+EPS:
            break
        l,h = max(0.,high-b),min(budget,low-a)
        if l<=h+EPS:
            yield i,l,max(l,h),d

def _plan(data, first, second, bound):
    best = None
    for i,lo,hi,ref in _options(data,first,bound):
        for j,low,high,old in _options(data,second,bound):
            if j<i or high<lo-EPS:
                continue
            if i==j:
                lo2 = max(low,lo)
                if lo2>min(hi,high)+EPS:
                    continue
                u = v = min(max(ref,lo2),min(hi,high))
            else:
                u = min(max(ref,lo),min(hi,high))
                v = max(u,min(max(old,low),high))
            cost = abs(u-ref)+abs(v-old)+abs((v-u)-(old-ref))
            option = (cost,i,j,u,v)
            if best is None or option<best:
                best=option
    if best is None:
        return
    cost,i,j,u,v = best
    # Retain unused waits whenever possible and leave the suffix unchanged.
    target = max(v,min(data['total'],bound-data['moving']))
    cut = (i,j)
    parts = [[],[],[]]
    for k,key,seconds in data['waits']:
        parts[int(k>i)+int(k>j)].append([k,key,seconds])
    result = []
    for n,(part,amount) in enumerate(zip(parts,(u,v-u,target-v))):
        change = amount-sum(x[2] for x in part)
        if change>EPS:
            # On the exit, keep existing holds in place. Do not introduce
            # artificial waiting after the last process just to meet a bound.
            if n==2 and not part:
                change=0.
            elif part and (n==2 or part[-1][1] is not None):
                part[-1][2]+=change
            elif n<2 and cut[n] in data['gates']:
                part.append([cut[n],data['gates'][cut[n]],change])
            elif n==0:
                part[0][2]+=change
            else:
                return
        elif change<-EPS:
            for entry in reversed(part):
                take=min(entry[2],-change)
                entry[2]-=take
                change+=take
                if change>=-EPS:
                    break
        result.extend(part)
    holds = {}
    delta = [0.]*(len(data['tasks'])+1)
    delay=0.
    for k,key,value in result:
        if value<=EPS:
            continue
        delta[k]+=value
        if key is None:
            delay=value
        else:
            holds.setdefault(key[0],{})[key[1]]=value
    spans=[]
    t=0.
    for k,a,b,_ in data['tasks']:
        t+=delta[k]
        spans.append((a+t,b+t))
    return dict(delay=delay,holds=holds,spans=spans,cost=cost,
                finish=data['moving']+sum(delta),selected=(i,j))

def paired_windows(ex, *, completion_bound_s, maximum_seeds=4, additional_s=(.25,.5,1.,2.,3.),
                   deadline_s=float('inf')):
    """Spend existing holds to add overlap without losing any incumbent window."""
    if (not isfinite(completion_bound_s) or completion_bound_s<=0
            or type(maximum_seeds) is not int or maximum_seeds<1
            or not additional_s or any(not isfinite(w) or w<=EPS for w in additional_s)):
        raise ValueError('Positive finite timing limits and a positive integer seed count required')
    robots,span,finish = _intervals(ex)
    if len(robots)<2:
        return []
    existing = _common(span)
    if not existing:
        return []
    total = sum(b-a for a,b in existing)
    protected = max(existing,key=lambda v:v[1]-v[0])
    data = _index(ex,robots,span,finish)
    if not data:
        return []
    anchors = {a for chain in span.values() for a,b in chain}
    anchors.update(b-w for chain in span.values() for a,b in chain for w in additional_s if b-a>=w)
    out = {}
    for t in sorted(anchors):
        if perf_counter()>=deadline_s:break
        for width in additional_s:
            if t+width>completion_bound_s or t<0 or _intersect(existing,[(t,t+width)]):
                continue
            targets=sorted((protected,(t,t+width)))
            changed=targets.index((t,t+width))
            plans={}
            for r in robots:
                plans[r]=_plan(data[r],*targets,completion_bound_s)
                if not plans[r]:
                    break
            if len(plans)<len(robots) or not plans[robots[-1]]:
                continue
            cmax=max(p['finish'] for p in plans.values())
            windows=_common({r:p['spans'] for r,p in plans.items()})
            overlap=sum(b-a for a,b in windows)
            preserved=sum(b-a for a,b in _intersect(existing,windows))
            if cmax>completion_bound_s+EPS or preserved<total-EPS or overlap<=total+EPS or overlap<total+width-EPS:
                continue
            def group(which):
                tasks={}
                for r,p in plans.items():
                    k=p['selected'][which]
                    start=data[r]['events'][k]
                    a,b=p['spans'][k]
                    tasks[r]=dict(task_id=start['seam_id'],mode_id=start['owner_id'],
                        tool_symbol=start['tool_symbol'],process_start_s=a-p['delay'],duration_s=b-a)
                return tasks
            new,original = group(changed),group(1-changed)
            key=tuple((new[r]['task_id'],original[r]['task_id']) for r in robots)
            cost=sum(p['cost'] for p in plans.values())
            rank=(cost/(overlap-total),-overlap,cmax)
            if key in out and rank>=out[key][0]:
                continue
            out[key]=(rank,dict(type='numeric_processing_overlap',proposal_method='paired_processing_windows',
                start_delays_s={r:p['delay'] for r,p in plans.items()},
                air_node_waits_s={r:p['holds'] for r,p in plans.items() if p['holds']},
                predicted_Cmax_s=cmax,predicted_all_robot_processing_s=overlap,processing_windows_s=windows,
                selected_tasks=new,protected_tasks=original,exact_release_times=True,
                source_clock_sha256=ex['common_clock']['clock_sha256'],original_processing_geometry_preserved=True,
                accepted=False,joint_verified=False,requires_new_all_pair_check=True))
    return [entry[1] for entry in sorted(out.values(),key=lambda x:x[0])[:maximum_seeds]]


def _along_process(op, elapsed):
    process=op['process']
    times=process['time_s']
    t=times[0]+elapsed
    if t<times[0]-EPS or t>times[-1]+EPS:
        raise ValueError('Target outside the selected dispensing command')
    i=max(0,bisect_right(times,t)-1)
    q=process['q7'][i]
    if i+1<len(times) and times[i]<t:
        weight=(t-times[i])/(times[i+1]-times[i])
        q=[u+(v-u)*weight for u,v in zip(q,process['q7'][i+1])]
    return dict(q7=list(q),owner_id=op['mode_id'],seam_id=op['task_id'],
                tool_symbol=op['tool_symbol'],phase='process',glue_on=True)


def screen_paired_windows(components, proposals, oracle, *, keep=4,
                          deadline_s=float('inf'), on_record=None):
    """Reject only observed conflicts. Reuse the offending pair's priority,
    never its verdict, when sampling another relative phase or route.
    """
    ops={(r,item['mode_id']):item for r,chain in components['robot_chains'].items()
         for item in chain}
    robots=sorted(components['robot_chains'])
    counts=dict.fromkeys(combinations(robots,2),0)
    retained=[]
    stats=dict(examined=0,conflicts=0,pair_samples=0,stopped_by_deadline=False,
               scope='two dispensing windows only',joint_verified=False)
    for index,p in enumerate(proposals):
        if len(retained)>=keep:break
        if perf_counter()>=deadline_s:
            stats['stopped_by_deadline']=True
            break
        stats['examined']+=1
        rejected=False
        for label in ('protected_tasks','selected_tasks'):
            group=p[label]
            starts={r:p['start_delays_s'][r]+group[r]['process_start_s'] for r in robots}
            lo=max(starts.values())
            hi=min(starts[r]+group[r]['duration_s'] for r in robots)
            if hi<=lo:raise ValueError('Empty joint dispensing target')
            for fraction in (.5,.05,.95):
                t=lo+(hi-lo)*fraction
                states={r:_along_process(ops[r,group[r]['mode_id']],t-starts[r]) for r in robots}
                for a,b in sorted(counts,key=counts.get,reverse=True):
                    ans=oracle(a,states[a],b,states[b])
                    stats['pair_samples']+=1
                    if on_record:
                        on_record(dict(checking_phase='paired_window_screen',proposal_index=index,
                            source_clock_sha256=p['source_clock_sha256'],group=label,
                            time_s=t,robot_a=a,robot_b=b,state_a=states[a],state_b=states[b],answer=ans))
                    if ans['status']=='conflict':
                        counts[a,b]+=1
                        stats['conflicts']+=1
                        rejected=True
                        break
                if rejected:break
            if rejected:break
        if not rejected:retained.append(p)
    stats['conflict_pairs']=[dict(robots=list(key),count=n) for key,n in counts.items() if n]
    stats['retained']=len(retained)
    return retained,stats


def ranked_conflict(clock, scores, oracle, record):
    """Only return an actual conflict on the current commands, never a pass.

    The temporal model determines probe order. The state for each probe
    comes from the actual candidate, including any gun-off waits and exits.
    """
    from shared_route_common_time import _state
    nodes={}
    for e in clock['original_events']:
        nodes.setdefault(e['robot_id'],[]).append(e)
    times={r:[e['time_s'] for e in chain] for r,chain in nodes.items()}
    lower=float('inf')
    for n,forecast in enumerate(scores,1):
        a,b,t=forecast['robot_a'],forecast['robot_b'],forecast['time_s']
        if t<0 or t>clock['Cmax_s'] or a not in nodes or b not in nodes or a==b:
            continue
        x=_state(nodes[a],t,times[a])
        y=_state(nodes[b],t,times[b])
        ans=oracle(a,x,b,y)
        lower=min(lower,ans['lower_bound_m'])
        row=dict(time_s=t,robot_a=a,state_a=x,robot_b=b,state_b=y,answer=ans,
                 forecast_rank=n,forecast_score=forecast['collision_risk_score'])
        record(row)
        if ans['status']=='conflict':
            return dict(status='conflict',witness=row,checked_pairs=n,
                        minimum_lower_bound_m=lower,all_pairs_checked=False,
                        probe_source='temporal_forecast_on_actual_commands')
    return None

