"""Move existing idle time between gun-off transfers, retaining the finish times.

Two chains may change. All other active chains reserve their original timing.
Candidate scores are geometric-screening priorities, never clearance evidence.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations, product
from time import perf_counter

import numpy as np

from sdk_exchange_search import _concurrency, _precedences_met
from sdk_group_retiming import common
from sdk_paired_releases import overlap_curve
from sdk_slack_overlap import _intersect

EPS = 1.e-8


def _pieces(spans, skip):
    # When a moving arm is added, only intervals with exactly k-1 peers
    # contribute additional time with at least k arms dispensing.
    changes = defaultdict(int)
    for r, chain in spans.items():
        if r in skip:
            continue
        for a,b in chain:
            changes[a] += 1
            changes[b] -= 1
    active = 0
    last = 0.
    parts = defaultdict(list)
    for t, change in sorted(changes.items()):
        if t > last:
            parts[active].append((last,t))
        last = t
        active += change
    return parts


def _offsets(intervals, target, low, high):
    """The overlap function changes slope only at differences of endpoints."""
    knots = {low,high,min(high,max(low,0.))}
    for p,q in intervals:
        for a,b in target:
            if b < p+low or a > q+high:
                continue
            for x in (a-p,a-q,b-p,b-q):
                if low <= x <= high:
                    knots.add(x)
    return np.array(sorted(knots))


def _translate(chain, offsets):
    return [(a+d,b+d) for (a,b),d in zip(chain,offsets)]


def _targets(spans, movable):
    # Rank an underused common reservation by the new overlap it could gain.
    roster = sorted(spans)
    items = []
    establish = not common(spans.values())
    for a,b in combinations(sorted(movable),2):
        fixed = common(spans[r] for r in roster if r not in (a,b))
        seen = _intersect(spans[a],spans[b])
        for l,h in fixed:
            covered = sum(v-u for u,v in _intersect(seen,[(l,h)]))
            if (covered <= EPS and not establish) or covered >= h-l-EPS:
                continue
            ids = []
            for r in (a,b):
                near = [i for i,(u,v) in enumerate(spans[r]) if u < h and v > l]
                if not near:
                    near = [min(range(len(spans[r])),
                                key=lambda i:max(l-spans[r][i][1],spans[r][i][0]-h))]
                ids.append(set(k for i in near for k in (i-1,i,i+1) if 0 <= k < len(spans[r])))
            for i,j in product(*ids):
                gap = min(h-l,spans[a][i][1]-spans[a][i][0],spans[b][j][1]-spans[b][j][0])-covered
                if gap > EPS:
                    items.append((gap,l,h,a,b,i,j))
    return sorted(items, key=lambda x:(-x[0],x[1],x[3:]))


def _shape(spans,r,i,wait,window,reserved,other,*,width=10):
    """Keep the preceding block together and retract the next wait to pay for delay."""
    chain = spans[r]
    l,h = window
    a,b = chain[i]
    before = max((k for k in wait if k<i),default=0)
    end = min((k for k in wait if k>i),default=len(chain))
    if end >= len(chain):
        return []
    w = wait.get(i,0.)
    pre = wait.get(before,0.) if before<i else 0.
    left,right = sorted((l-a,h-b))
    left = max(left,-pre-w)
    right = min(right,wait[end])
    if left > right+EPS:
        return []
    prefix = chain[before:i]
    # Try a boundary and the middle of a maximum-overlap plateau.
    anchors = sorted({left,right,(left+right)/2},key=abs)
    suffix = chain[i+1:end]
    results = []
    for d in anchors:
        prefix_shift = 0.
        if prefix and d < -w:
            grid = _offsets(prefix,other,-pre,d+w)
            reward = overlap_curve(other,prefix,grid)
            prefix_shift = float(grid[np.flatnonzero(reward>=reward.max()-EPS)[-1]])
        if not suffix:
            options = [d]
        else:
            grid = _offsets(suffix,reserved,d,wait[end])
            gain = overlap_curve(reserved,suffix,grid)
            options = list(grid[np.lexsort((np.abs(grid),-np.round(gain,8)))[:width]])
            options += [float((u+v)/2) for u,v,c,z in zip(grid,grid[1:],gain,gain[1:])
                        if abs(c-z)<EPS and c>0 and u in options and v in options]
        for v in options:
            ds = [0.]*len(chain)
            ds[before:i] = [prefix_shift]*(i-before)
            ds[i] = d
            ds[i+1:end] = [float(v)]*len(suffix)
            results.append((ds,end))
    return results


def _recover(spans,waits,indices,offsets,base):
    """Return enough two-arm overlap by moving one subsequent block if necessary."""
    current = dict(spans)
    for r,ds in offsets.items():
        current[r] = _translate(spans[r],ds)
    val = _concurrency(current,{})
    n = len(spans)
    if val[n] <= base[n]+EPS:
        return
    if val[2]+EPS >= base[2] and val[3]+EPS >= base[3]:
        yield offsets,val
        return
    for r,j in indices.items():
        k = min((k for k in waits[r] if k>j),default=len(spans[r]))
        if k == len(spans[r]):
            continue
        low = offsets[r][j-1]-waits[r][j]
        high = waits[r][k]
        if low > high:
            continue
        seg = spans[r][j:k]
        bins = _pieces(current,{r})
        grid = _offsets(seg,bins[1]+bins[2]+bins[n-1],low,high)
        grid = np.sort(np.r_[grid, (grid[1:]+grid[:-1])/2])
        scores = {}
        feasible = np.ones(len(grid),bool)
        for level in {2,3,n}:
            curve = overlap_curve(bins[level-1],seg,grid)
            scores[level] = val[level]+curve-overlap_curve(bins[level-1],seg,[0.])[0]
            feasible &= scores[level] >= (val[n] if level == n else base[level])-EPS
        available = np.flatnonzero(feasible)
        if len(available):
            ix = min(available,key=lambda x:abs(grid[x]))
            proposal = deepcopy(offsets)
            proposal[r][j:k] = [float(grid[ix])]*(k-j)
            final = dict(current)
            final[r] = _translate(spans[r],proposal[r])
            yield proposal,_concurrency(final,{})


def collect(nodes,spans,starts,waits):
    budgets,sites,tasks = {},{},{}
    for r,series in nodes.items():
        actions = [(e['operation_index'],e['seam_id']) for e in series if e['event_code']=='DISPENSE_START']
        if len(actions)!=len(spans[r]):
            return {},{},{}
        order = {idx:i for i,(idx,_) in enumerate(actions)}
        tasks[r] = [task for _,task in actions]
        sites[r] = defaultdict(list)
        budget = {0:starts.get(r,0.)}
        for e in series:
            if (e['event_code']!='PATH_SAMPLE' or 'air_source_node_index' not in e or
                e['glue_on'] or e.get('phase')=='exit' or e['operation_index'] not in order):
                continue
            i = order[e['operation_index']]
            seconds = waits.get(r,{}).get(e['air_owner_id'],{}).get(str(e['air_source_node_index']),0.)
            if seconds:
                budget[i] = budget.get(i,0.)+seconds
            sites[r][i].append((e,seconds))
        budgets[r] = budget
    return budgets,sites,tasks


def _tighten(spans,offsets,budget,baseline):
    """Shift a single operation and pay back any overlap loss at a second operation."""
    revised = dict(spans)
    for r,series in offsets.items():
        revised[r] = _translate(spans[r],series)
    n = len(spans)
    levels = [n,3,2]
    score = _concurrency(revised,{})
    floor = np.array([baseline[k]-score[k] for k in levels])
    best = None
    for r,series in offsets.items():
        parts = _pieces(revised,{r})
        grid_events = [p for k in set(levels) for p in parts[k-1]]
        allowance = np.array([budget[r].get(i,0.) for i in range(len(series))])+np.diff(series,prepend=0.)
        moves = []
        for i,(l,h) in enumerate(revised[r][:-1]):
            low = -max(0.,allowance[i])
            high = max(0.,allowance[i+1])
            if high-low<EPS:
                continue
            grid = _offsets([(l,h)],grid_events,low,high)
            values = np.stack([overlap_curve(parts[k-1],[(l,h)],grid) for k in levels],axis=1)
            gains = values-values[np.argmin(abs(grid))]
            moves.extend((i,float(d),g) for d,g in zip(grid,gains) if max(g)>EPS)
        for i,u,g in moves:
            if g[0]<=EPS:
                continue
            for j,v,q in [(-1,0.,np.zeros(3))]+moves:
                if i==j or (j>=0 and abs(i-j)==1 and allowance[max(i,j)]+(v-u if i<j else u-v)<-EPS):
                    continue
                gain = g+q
                if min(gain-floor)<-EPS or gain[0]<=EPS:
                    continue
                key = (round(float(gain[0]),7),-abs(u)-abs(v),float(gain[1]+gain[2]))
                if not best or key>best[0]:
                    best = key,r,i,u,j,v
    if best:
        _,r,i,u,j,v = best
        after = deepcopy(offsets)
        after[r][i] += u
        if j>=0:
            after[r][j] += v
        revised[r] = _translate(spans[r],after[r])
        return after,_concurrency(revised,{})


def split_proposals(nodes,spans,starts,waits,*,precedences=(),limit=12,deadline_s=float('inf')):
    spans = {r:series for r,series in spans.items() if series}
    if len(spans)<3:
        return [],{}
    budget,sites,tasks = collect({r:nodes[r] for r in spans},spans,starts,waits)
    if precedences:
        roster = {t for values in tasks.values() for t in values}
        if any(a not in roster or b not in roster for a,b in precedences):
            return [],sites
    movable = [r for r,v in budget.items() if any(i>0 and w>0 for i,w in v.items())]
    base = _concurrency(spans,{})
    checked = set()
    proposals = []
    for _,l,h,a,b,i,j in _targets(spans,movable):
        bins = _pieces(spans,{a,b})
        reserved = bins[len(spans)-2]
        domains = [_shape(spans,r,k,budget[r],(l,h),reserved,bins[1]) for r,k in [(a,i),(b,j)]]
        for (x,end_a),(y,end_b) in product(*domains):
            if perf_counter()>=deadline_s:
                break
            for offsets,score in _recover(spans,budget,{a:end_a,b:end_b},{a:x,b:y},base):
                if min(score[k]-base[k] for k in (2,3)) < -EPS:
                    continue
                key = tuple((r,tuple(round(d,7) for d in seq)) for r,seq in sorted(offsets.items()))
                if key in checked:
                    continue
                checked.add(key)
                if precedences:
                    bounds = {task:(r,start,stop) for r,seq in spans.items()
                              for task,(start,stop) in zip(tasks[r],_translate(seq,offsets.get(r,[0.]*len(seq))))}
                    if not _precedences_met(bounds,{},precedences):
                        continue
                proposals.append(dict(offsets=offsets,window_s=(l,h),processing_overlap=score,
                                       task_pair=(tasks[a][i],tasks[b][j])))
        if len(proposals)>=limit or perf_counter()>=deadline_s:
            break
    def priority(p):
        val=p['processing_overlap']
        return (-round(val[len(spans)],7),-round(val[3],7),-round(val[2],7))
    selected = sorted(proposals,key=priority)[:limit]
    for p in list(selected):
        if perf_counter()>=deadline_s:
            break
        refined = _tighten(spans,p['offsets'],budget,base)
        if refined:
            off,score = refined
            if precedences:
                bounds = {task:(r,start,stop) for r,seq in spans.items()
                          for task,(start,stop) in zip(tasks[r],_translate(seq,off.get(r,[0.]*len(seq))))}
                if not _precedences_met(bounds,{},precedences):
                    continue
            selected.append(dict(p,offsets=off,processing_overlap=score,secondary_adjustment=True))
    return sorted(selected,key=priority)[:limit],sites


def controls_for(proposal,sites,starts,waits):
    """Pay for every positive shift using a later hold, or vice versa."""
    release = dict(starts)
    schedule = deepcopy(waits)
    additions = []
    for r,shift in proposal['offsets'].items():
        previous = 0.
        for i,d in enumerate(shift):
            amount = d-previous
            previous = d
            if abs(amount)<1.e-10:
                continue
            if i==0:
                prior = release.get(r,0.)
                release[r] = max(0.,prior+amount)
                amount -= release[r]-prior
            indexed = sites[r].get(i,[])
            for event,credit in indexed:
                if not credit or abs(amount)<1.e-10:
                    continue
                owner = event['air_owner_id']
                ix = str(event['air_source_node_index'])
                current = schedule[r][owner]
                adjusted = max(0.,credit+amount)
                amount -= adjusted-credit
                if adjusted>1.e-10:
                    current[ix] = adjusted
                else:
                    del current[ix]
                    if not current:
                        del schedule[r][owner]
            if amount < -EPS:
                return None
            if amount > EPS:
                if not indexed:
                    return None
                additions.append((amount,r,d-amount,[e for e,_ in indexed]))
        if abs(previous)>EPS:
            return None
    additions.sort(key=lambda item:-item[0])
    return dict(start_delays_s=release,air_node_waits_s=schedule),additions


def variant(base, additions, site):
    from sdk_group_retiming import add_wait
    result = deepcopy(base)
    for j,(amount,r,_,events) in enumerate(additions):
        where = site if j==0 else events[min(1,len(events)-1)]
        add_wait(result['air_node_waits_s'],r,where,amount)
    return result


def locations(additions):
    if not additions:
        return [None]
    events=additions[0][3]
    last=len(events)-1
    return [events[k] for k in dict.fromkeys([last//2,last//4,3*last//4,min(1,last),last])]


def select_split_site(proposal,sites,starts,waits,components,profile,ranker,oracle,deadline_s):
    """Rank alternative stationary poses using the new motion histories of all peers."""
    from compose_current_execution import compose_execution
    from sdk_exchange_search import _order_events
    params = controls_for(proposal,sites,starts,waits)
    if not params:
        return None
    base,changes = params
    options = locations(changes)
    if len(options)==1:
        return variant(base,changes,options[0]),[]
    duration,r,shift,_ = changes[0]
    horizon = ranker.model.forecast_horizon_s
    # Only use histories entirely contained in the stationary interval.
    if duration < horizon+.7:
        return variant(base,changes,options[0]),[]
    raw = compose_execution(components,[],profile,events_only=True,**variant(base,changes,options[0]))
    _,ends,state,_ = _order_events(raw)
    peers = sorted(set(ends)-{r})
    decisions = []
    tick = perf_counter()
    for node in options:
        if perf_counter()>=deadline_s:
            return None
        start = node['time_s']+shift
        if getattr(ranker,'disabled_reason',None):
            decisions.append(dict(node=node['air_source_node_index'],start_s=start,
                                  risk_peak=None,risk_mean=None))
            continue
        hold = dict(node,phase='hold')
        scores = []
        for target in np.linspace(start+.7+horizon,start+duration,9):
            for peer in peers:
                at = float(target)-horizon
                history = [dict(time_s=t,robot_a=r,robot_b=peer,state_a=hold,
                                state_b=state(peer,min(ends[peer],t)))
                           for t in (at-.1*i for i in reversed(range(8)))]
                prediction = ranker.model.predict(history,ranker.describe,**ranker._normalizer(r,peer))
                scores.append(float(prediction['collision_risk_score']))
        ranker.proposals+=1
        ranker.windows+=len(scores)
        decisions.append(dict(node=node['air_source_node_index'],start_s=start,
                              risk_peak=max(scores),risk_mean=sum(scores)/len(scores)))
    order=list(range(len(options)))
    if not getattr(ranker,'disabled_reason',None):
        ranker.ranking_wall_s+=perf_counter()-tick
        order.sort(key=lambda i:(decisions[i]['risk_peak'],decisions[i]['risk_mean']))
    info = dict(robot_id=r,wait_s=duration,owner_id=options[0]['air_owner_id'],
                options=decisions,order=order,selected=None)
    for j in order:
        start = decisions[j]['start_s']
        # Re-evaluate each stationary interval. A conflict removes only this site.
        blocked = False
        for t in np.linspace(start,start+duration,1+int(np.ceil(duration/.1))):
            if perf_counter()>=deadline_s:
                return None
            for peer in peers:
                answer = oracle(r,options[j],peer,state(peer,min(ends[peer],float(t))))
                if answer['status']!='clear':
                    decisions[j]['witness'] = dict(peer=peer,time_s=float(t),
                        lower_bound_m=answer['lower_bound_m'],parts=answer.get('limiting_parts'))
                    blocked=True
                    break
            if blocked:
                break
        if not blocked:
            info['selected']=j
            return variant(base,changes,options[j]),[info]
    return None



