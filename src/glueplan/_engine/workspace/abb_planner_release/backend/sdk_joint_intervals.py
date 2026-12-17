"""Jointly time the last two returning arms against fixed dispensing reservations.

Search labels contain the time saved so far, the exact gain at each
concurrency level, and the selected gun-off motions. Binning limits search
breadth only. The independent schedule check uses unrounded times.
"""
from bisect import bisect_right
from collections import Counter
from time import perf_counter

from sdk_exchange_search import _concurrency
from sdk_gate_exchange import paths_of
from sdk_slack_overlap import _intervals
from sdk_tail_shortcuts import compress_air_time
from shared_route_common_time import fingerprint


def _occupied(spans, moving):
    """Integral of time with exactly k other arms dispensing on [a,b)."""
    events = Counter()
    for r, windows in spans.items():
        if r != moving:
            for a, b in windows:
                events[a] += 1
                events[b] -= 1
    starts, pieces = [], []
    last = active = 0
    for t, delta in sorted(events.items()):
        if active and t > last:
            starts.append(last)
            pieces.append((t, active - 1))
        active += delta
        last = t

    def measure(a, b):
        totals = [0.] * (len(spans)-1)
        for j in range(max(0, bisect_right(starts, a)-1), len(starts)):
            if starts[j] >= b:
                break
            end, k = pieces[j]
            totals[k] += max(0., min(end, b)-max(starts[j], a))
        return totals
    return measure


def _labels(spans, moving, gains, width, deadline):
    zero = (0.,)*(len(spans)-1)
    labels = [(0., zero, ())]
    if not gains:
        return labels
    score = _occupied(spans, moving)
    seq = spans[moving]
    for i in range(min(gains), len(seq)+1):
        if perf_counter() >= deadline:
            return []
        gain = gains.get(i, 0.)
        raw = []
        if i < len(seq):
            a, b = seq[i]
            baseline = score(a, b)
        for shift, old, ids in labels:
            for take in ((False,True) if gain else (False,)):
                advance = shift + (gain if take else 0.)
                if i == len(seq) or not advance:
                    delta = old
                else:
                    revised = score(a-advance, b-advance)
                    delta = tuple(v+x-y for v,x,y in zip(old, revised, baseline))
                raw.append((advance, delta, ids+(i,) if take else ids))
        if len(raw) > width:
            # Keep different offsets and higher-order overlaps represented.
            bins = {}
            for row in raw:
                key = (round(row[0]*100), *(round(t*10) for t in row[1][1:]))
                if key not in bins or row[1] > bins[key][1]:
                    bins[key] = row
            raw = sorted(bins.values(), key=lambda x: -sum(x[1]))[:width]
            if not any(not item[2] for item in raw):
                raw.append((0., zero, ()))
        labels = raw
    return labels


def _advance(windows, gains, ids):
    selected = set(ids)
    result = []
    offset = 0.
    for i, (a, b) in enumerate(windows):
        if i in selected:
            offset += gains[i]
        result.append((a-offset, b-offset))
    return result


def joint_options(spans, ends, lead, peer, gains, deadline, keep=12):
    """Advance one peer, then solve the critical arm against that reservation."""
    base = _concurrency(spans, {})
    fixed = max((end for r,end in ends.items() if r not in (lead, peer)), default=0.)
    best = []
    peers = _labels(spans, peer, gains[peer], 64, deadline)
    for shift, _, ids in peers:
        if perf_counter() >= deadline:
            break
        bound = max(fixed, ends[peer]-shift)
        if len(best) >= keep and bound > best[-1][0][0]+1.e-8:
            continue
        agenda = dict(spans)
        agenda[peer] = _advance(spans[peer], gains[peer], ids)
        levels = _concurrency(agenda, {})
        for saved, delta, selected in _labels(agenda, lead, gains[lead], 1200, deadline):
            makespan = max(ends[lead]-saved, bound)
            if not selected or makespan >= max(ends.values())-1.e-8:
                continue
            if len(best) >= keep and makespan > best[-1][0][0]+1.e-8:
                continue
            overlap = tuple(levels[k]+v for k,v in enumerate(delta, 2))
            if any(v < base[k]-1.e-8 for k,v in enumerate(overlap, 2)):
                continue
            key = (round(makespan, 8), *(-round(x, 8) for x in reversed(overlap)), len(ids)+len(selected))
            best.append((key, {lead:selected, peer:ids}))
            best.sort(key=lambda row:row[0])
            del best[keep:]
    return best


def shared_gaps(spans, ends, lead, *, initial_delays=None):
    """Find empty dispensing intervals followed by work on multiple arms.

    Each participating arm has one identifiable transfer across the gap.
    Others may still be returning, and cap the achievable makespan saving.
    With initial_delays, select only mixed gaps where at least one arm
    can advance its first departure while another shortens a transfer.
    """
    cut = 0.
    windows = []
    tasks = sorted(pair for seq in spans.values() for pair in seq)
    for start, stop in tasks:
        if start > cut and cut > 0.:
            active = {r:bisect_right(seq, (cut, float('inf'))) for r, seq in spans.items()
                      if seq and seq[-1][0] >= start}
            waiting = [r for r,i in active.items() if i == 0]
            mixed = bool(waiting) and len(waiting) < len(active)
            if (lead in active and len(active) >= 2 and
                    (not waiting if initial_delays is None else mixed)):
                fixed = max((end for r,end in ends.items() if r not in active), default=0.)
                limit = min(start-cut, ends[lead]-fixed)
                if waiting:
                    limit = min(limit, *(initial_delays.get(r,0.) for r in waiting))
                if limit > 1.e-6:
                    windows.append((limit,cut,start,active))
        cut = max(cut,stop)
    return sorted(windows,key=lambda w:(-w[0],-w[1]))


def offset_frontier(spans, pivot, capacities, lead, deadline_s, *, keep=6):
    """Choose where to advance each chain around a shared idle interval.

    A common shift after different operations only changes overlap in the
    strip between the earliest changed start and the latest unchanged end.
    For each choice, try its limiting credit and a half step. Prune on the
    actual overlap integral, never on robot labels or a presumed symmetry.
    """
    from itertools import combinations, product
    names = sorted(spans)
    if pivot.keys()!=spans.keys() or len(names)<3:
        return []
    base = _concurrency(spans,{})
    best = []
    # Limit branching to moving the cut on up to three peers, independent
    # of the roster size. The last-finishing arm anchors the idle interval.
    peers = [r for r in names if r!=lead]
    for size in (1,2,3):
        for changed in combinations(peers,size):
            options = [[i for i,gain in capacities[r].items()
                        if i!=pivot[r] and gain>1.e-6] for r in changed]
            for indices in product(*options):
                if perf_counter() >= deadline_s:
                    return best
                selection = {**pivot, **dict(zip(changed,indices))}
                cap = min(capacities[r].get(i,0.) for r,i in selection.items())
                if cap<=1.e-6:
                    continue
                for dt in (cap,cap*.5):
                    revised = {r:[(a-dt,b-dt) if i>=selection[r] else (a,b)
                                  for i,(a,b) in enumerate(spans[r])] for r in names}
                    levels = _concurrency(revised,{})
                    if levels[len(names)]<=base[len(names)]+1.e-8 or any(
                            levels[k]<base[k]-1.e-8 for k in range(2,len(names))):
                        continue
                    key = (-round(dt,8), *(-round(levels[k],8) for k in range(len(names),1,-1)),
                           size, tuple(selection[r] for r in names))
                    best.append((key,dt,selection,levels))
                    best.sort(key=lambda entry:entry[0])
                    del best[keep:]
    return best


def shared_gap_candidates(components, execution, lead, review, *, arm_for, limits,
                          air_speed, deadline_s, progress, stagger=False):
    """Shift the whole remaining processing pattern through a common gun-off gap.

    Each incoming motion has its own speed limits. Recompute the attainable
    advance after every reduction. Unchanged return motions stay in the clock.
    """
    _, spans, ends = _intervals(execution)
    original = components['robot_chains']
    if any(len(original[r]) != len(seq) for r,seq in spans.items()):
        return
    controls = {k:execution[k] for k in ('start_delays_s','air_node_waits_s')}
    def revise(r, index, amount, release_holds):
        op = original[r][index]
        path = op['incoming_air_path']
        if not path or any(path['glue_on']) or perf_counter() >= deadline_s:
            return None
        owner = 'air:'+r+':'+op['task_id']
        holds = controls['air_node_waits_s'].get(r,{}).get(owner,{}) if release_holds else {}
        # Remove only explicit gun-off scheduling waits on this transfer.
        # Process dwell, start delays and other transfers are unchanged.
        cuts = {}
        remaining = amount
        for node in sorted(holds, key=int):
            if remaining <= 1.e-9:
                break
            credit = min(remaining, holds[node])
            if credit > 0.:
                cuts[node] = credit
                remaining -= credit
        move = None
        if remaining > 1.e-7:
            move = compress_air_time(r,path,review.groups,arm_for,limits,air_speed,
                                     deadline_s,max_gain_s=remaining)
        if not move and not cuts:
            return None
        revised, proof = move if move else (path, None)
        gain = sum(cuts.values()) + (proof['saved_s'] if proof else 0.)
        return revised, gain, proof, owner, cuts

    def proposals(cap, cut, resume, active, release_holds, alignment=None):
        if perf_counter() >= deadline_s:
            return
        initial = cap
        order = [r for r in [lead, *sorted(set(active)-{lead})] if active[r]]
        unopened = sorted(r for r,i in active.items() if not i)
        begin = min(spans[r][active[r]-1][1] for r in order)
        progress(dict(stage='shared_gap', message=f'按 {len(active)} 台机械臂的转场余量调整 {cut:.2f} 至 {resume:.2f} 秒的关胶间隔'))
        # An early limiting arm cuts the search cost for all following arms.
        for attempt in range(1 if alignment else 3):
            if cap <= 1.e-6 or perf_counter() >= deadline_s:
                break
            motions = {}
            for r in order:
                move = revise(r,active[r],cap,release_holds)
                if not move:
                    break
                motions[r] = move
                cap = min(cap,move[1])
            if len(motions) != len(order):
                break
            chains = dict(original)
            records = []
            waits = dict(controls['air_node_waits_s'])
            released = {}
            for r in order:
                if abs(motions[r][1] - cap) > 1.e-9:
                    motions[r] = revise(r,active[r],cap,release_holds)
                if not motions[r] or abs(motions[r][1] - cap) > 1.e-9:
                    break
                revised, _, proof, owner, cuts = motions[r]
                i = active[r]
                chain = chains[r] = list(original[r])
                chain[i] = dict(chain[i],incoming_air_path=revised)
                if cuts:
                    bucket = waits[r] = dict(waits[r])
                    kept = {k:d-cuts.get(k,0.) for k,d in bucket[owner].items() if d > cuts.get(k,0.)}
                    if kept:
                        bucket[owner] = kept
                    else:
                        del bucket[owner]
                    released[r] = dict(operation=owner,by_node_s=cuts,saved_s=sum(cuts.values()))
                if proof:
                    records.append(dict(proof,operation_index=i,operation=owner))
            else:
                if release_holds and not released and not alignment:
                    return
                delays = dict(controls['start_delays_s'])
                starts = {}
                for r in unopened:
                    prior = delays[r]
                    delays[r] = prior-cap
                    starts[r] = dict(before_s=prior, after_s=delays[r])
                prefix = min([begin] + [delays[r] for r in unopened])
                choice = dict(changed_robot=lead,first_index=active[lead],prefix_end_s=prefix,
                    saved_s=cap,rail_saved_m=0.,order=[x['task_id'] for x in chains[lead]],
                    source_assignment_id=components['assignment_id'],source_run_id=components['run_id'],
                    accepted=False,joint_verified=False,air_shortcuts=records,
                    shared_gap_s=[cut,resume],reduction_round=attempt,released_holds=released,
                    interval_selection={r:(i,) for r,i in active.items()},
                    predicted_Cmax_s=ends[lead]-cap)
                if starts:
                    choice['released_starts'] = starts
                if alignment:
                    if abs(cap-initial)>1.e-8:
                        return
                    choice['offset_overlap_s']=alignment
                trial = dict(choice,robot_chains=chains,final_exits=components['final_exits'],
                             requires_new_assignment=True,run_id='gap_probe_'+fingerprint(choice))
                yield trial,choice,dict(controls,start_delays_s=delays,air_node_waits_s=waits)
            cap *= .5

    # Gap width is an upper bound, not the time the slowest transfer
    # can actually release. Compare certified advances across gaps before
    # spending the full pair-check budget on a particular one.
    gaps=shared_gaps(spans,ends,lead)[:3]
    initial = shared_gaps(spans, ends, lead, initial_delays=controls['start_delays_s'])
    if initial and not stagger:
        # A delayed arm spends no speed reserve on its first movement.
        # Compare its available start delay with actual peer motion gains.
        gaps = [initial[0], *gaps]
    if stagger:
        # Focus on the widest gap still flanked by processing on every arm.
        band=next((g for g in gaps if g[3].keys()==spans.keys()),None)
        if band and len(spans)>=3:
            cap,cut,resume,pivot=band
            progress(dict(stage='offset_frontier',message=f'从 {cut:.2f} 秒附近的不同转场寻找共同加工时段'))
            capacities={}
            for r in [lead,*sorted(set(spans)-{lead})]:
                i=pivot[r]
                capacities[r]={}
                ids=[i] if r==lead else range(max(1,i-1),min(len(spans[r]),i+3))
                for op in ids:
                    if perf_counter()>=deadline_s:
                        return
                    request=revise(r,op,cap,True)
                    capacities[r][op]=min(cap,request[1]) if request else 0.
                if r==lead:
                    cap=capacities[r][i]
                    if cap<=1.e-6:
                        break
            if cap>1.e-6:
                for _,dt,selection,levels in offset_frontier(spans,pivot,capacities,lead,deadline_s):
                    yield from proposals(dt,cut,resume,selection,True,levels)
    streams=[]
    pending={}
    for g in gaps:
        active=g[3]
        can_release=any(controls['air_node_waits_s'].get(r,{}).get(
            'air:'+r+':'+original[r][i]['task_id']) for r,i in active.items())
        for release in ((True,False) if can_release else (False,)):
            pending[len(streams)]=g[0]
            streams.append(proposals(*g,release))
    ready={}
    while pending or ready:
        best=max(ready,key=lambda i:ready[i][1]['saved_s'],default=None)
        index=max(pending,key=pending.get,default=None)
        if best is not None and (index is None or
                ready[best][1]['saved_s'] >= pending[index] or perf_counter()>=deadline_s):
            candidate=ready.pop(best)
            yield candidate
            if candidate[1]['reduction_round']<2:
                pending[best]=candidate[1]['saved_s']*.5
        elif index is not None:
            pending.pop(index)
            candidate=next(streams[index],None)
            if candidate is not None:
                ready[index]=candidate


def joint_candidates(components, execution, lead, review, *, arm_for, limits,
                     air_speed, deadline_s, progress):
    _, spans, ends = _intervals(execution)
    peer = max((r for r in ends if r != lead), key=ends.get)
    # Start after the first unaffected arm has parked. Earlier reservations
    # and all dispensing motions remain fixed in this neighborhood.
    floor = min((t for r,t in ends.items() if r not in (lead,peer)), default=0.)
    starts, changes, gains = {}, {}, {}
    controls = {name:execution[name] for name in ('start_delays_s','air_node_waits_s')}
    for r in (lead, peer):
        ops = components['robot_chains'][r]
        if not ops or len(ops) != len(spans[r]):
            return []
        starts[r] = [controls['start_delays_s'].get(r, 0.), *(b for _,b in spans[r])]
        changes[r], gains[r] = {}, {}
        progress(dict(stage='joint_intervals',robot_id=r,message=f'{r} 计算可压缩的关胶区间和多机开胶重叠时长'))
        paths = paths_of(components,r)
        for i in reversed(range(len(paths))):
            if starts[r][i] < floor or perf_counter() >= deadline_s:
                break
            path = paths[i]
            if not path or any(path['glue_on']):
                continue
            item = compress_air_time(r,path,review.groups,arm_for,limits,air_speed,
                                     deadline_s,max_gain_s=ends[r]-floor)
            if item:
                revised, cert = item
                owner = 'exit:'+r if i==len(ops) else 'air:'+r+':'+ops[i]['task_id']
                changes[r][i] = (revised,dict(cert,operation=owner,operation_index=i))
                gains[r][i] = cert['saved_s']
    if not gains[lead]:
        return []
    choices = []
    for key, selected in joint_options(spans,ends,lead,peer,gains,deadline_s):
        chains = dict(components['robot_chains'])
        exits = components['final_exits']
        first = min(min(selected[lead]), len(chains[lead])-1)
        begin = min(starts[r][i] for r,ids in selected.items() for i in ids)
        records = []
        for r,ids in selected.items():
            chain = chains[r] = list(chains[r])
            for i in ids:
                path, proof = changes[r][i]
                records.append(proof)
                if i == len(chain):
                    exits = [dict(x,path=path) if x['robot_id']==r else x for x in exits]
                else:
                    chain[i] = dict(chain[i], incoming_air_path=path)
        choice = dict(changed_robot=lead,first_index=first,prefix_end_s=begin,
            saved_s=ends[lead]-key[0],rail_saved_m=0.,order=[x['task_id'] for x in chains[lead]],
            source_assignment_id=components['assignment_id'],source_run_id=components['run_id'],
            accepted=False,joint_verified=False,air_shortcuts=records,interval_selection=selected,
            predicted_Cmax_s=key[0])
        trial = dict(choice,robot_chains=chains,final_exits=exits,requires_new_assignment=True,
                     run_id='interval_probe_'+fingerprint(choice))
        choices.append((trial,choice,controls))
    return choices

