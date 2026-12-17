"""Redistribute existing gun-off slack after a critical-arm suffix changes.

The score is the extra time with at least two arms dispensing. No motion,
task ownership or repeating-arm clearance result is transported here.
"""
from copy import deepcopy
from math import ceil, fsum, isfinite
from sdk_slack_overlap import _intersect


def _slots(execution, spans, ends, critical, controls):
    """Bind wait amounts and potential sites to this exact set of commands."""
    starts, waits = controls['start_delays_s'], controls['air_node_waits_s']
    planned = {(r, None, None): t for r,t in starts.items() if t}
    planned.update({(r,owner,node): t for r,paths in waits.items()
                    for owner,indices in paths.items() for node,t in indices.items() if t})
    if (not (starts.keys() | waits.keys()) <= spans.keys() or
            any(not isfinite(t) or t < 0 for t in planned.values())):
        raise ValueError('Invalid parent waits')
    movable = {r for r in waits if r != critical}
    # Once another noncritical robot has finished, editing this suffix
    # cannot remove a window shared by the complete roster.
    after = {r:min((ends[q] for q in ends if q != r and q != critical), default=0.)
             for r in movable}
    slots = {r:{} for r in movable}
    sources, waiting, seen, ended = {}, {}, set(), set()
    count = dict.fromkeys(spans, 0)
    for event in execution['common_clock']['original_events']:
        code, r = event['event_code'], event['robot_id']
        if r not in spans:
            raise ValueError('Robot roster differs from the reference clock')
        t = event['time_s']
        if code in ('WAIT_START', 'WAIT_END'):
            owner = event.get('air_owner_id')
            index = str(event['air_source_node_index']) if owner is not None else None
            key = r,owner,index
            if event['glue_on'] or key not in planned:
                raise ValueError('Wait command differs from the selected controls')
            if code == 'WAIT_START':
                if key in seen or r in waiting:
                    raise ValueError('Duplicate or overlapping wait')
                waiting[r] = key,t
            else:
                old,at = waiting.pop(r, (None,None))
                if key != old or abs(t-at-planned[key]) > 1e-8:
                    raise ValueError('Wait duration differs from the selected controls')
                seen.add(key)
        elif code in ('DISPENSE_START','DISPENSE_END'):
            k = count[r]
            if k >= len(spans[r]) or abs(spans[r][k][int(code=='DISPENSE_END')]-t)>1e-8:
                raise ValueError('Dispensing spans do not match the reference clock')
            if code == 'DISPENSE_END':
                count[r] += 1
        elif code == 'EXECUTION_END':
            if abs(ends[r]-t)>1e-8:
                raise ValueError('Completion time differs from the reference clock')
            ended.add(r)
        elif (r in movable and code == 'PATH_SAMPLE' and not event['glue_on']
              and t > after[r] and event['phase'] in ('approach','transfer')):
            k = event['operation_index']
            if not 0 <= k < len(spans[r]) or t > spans[r][k][0]:
                continue
            path, node = event['air_owner_id'], str(event['air_source_node_index'])
            slots[r][k] = path,node
            if (r,path,node) in planned:
                sources[r] = k,path,node,planned[r,path,node]
    if set(planned) != seen or waiting or ended != spans.keys() or any(
            count[r] != len(spans[r]) for r in spans):
        raise ValueError('Incomplete reference clock or stale controls')
    return [(r,slots[r],source) for r,source in sources.items()]


def _single_busy(spans, excluded):
    changes = sorted((t,sign) for r,windows in spans.items() if r != excluded
                     for lo,hi in windows for t,sign in ((lo,1),(hi,-1)))
    result = []
    active, last = 0,0.
    for t,sign in changes:
        if active == 1 and t > last:
            result.append((last,t))
        active += sign
        last = t
    return result


def _redistribute(windows, single, slots, source, step, penalty):
    donor,owner,node,budget = source
    begin = min(slots)
    ticks = [j*step for j in range(ceil(budget/step)) if j*step < budget] + [budget]
    def gain(lo,hi):
        return fsum(b-a for a,b in _intersect(single,[(lo,hi)]))
    # Each state holds the best score and placements at a given cumulative
    # delay. A prefix maximum considers every earlier split in linear time.
    impossible = -float('inf'), ()
    states = [(0.,())] + [impossible]*(len(ticks)-1)
    baseline = 0.
    for k in range(begin,len(windows)):
        lo,hi = windows[k]
        baseline += gain(lo,hi)
        if k >= donor:
            lo -= budget
            hi -= budget
        best = impossible
        nxt = []
        fee = 0. if k == begin else penalty
        for j,used in enumerate(ticks):
            score,plan = states[j]
            if k <= donor and k in slots and best[0]-fee > score:
                score,plan = best[0]-fee, best[1]+((k,used),)
            best = max(best,states[j])
            nxt.append((score+gain(lo+used,hi+used),plan))
        states = nxt
    score,plan = max(states)
    if score <= baseline+1e-9:
        return None
    changes = {}
    used = 0.
    for k,cumulative in plan:
        key = (owner,node) if k == donor else slots[k]
        changes[key] = cumulative-used
        used = cumulative
    changed = list(windows)
    scheduled = dict(plan)
    used = 0.
    for k in range(begin,len(windows)):
        used = scheduled.get(k,used)
        dt = used-(budget if k >= donor else 0.)
        a,b = windows[k]
        changed[k] = (a+dt,b+dt)
    return score-baseline,changes,changed


def prepare_suffix_waits(execution, spans, ends, critical_robot, *, step_s=.25, wait_penalty_s=.01):
    """Read a parent clock once; return a callable for alternative critical spans."""
    if (spans.keys()!=ends.keys() or critical_robot not in spans or not isfinite(step_s)
            or step_s<=0 or not isfinite(wait_penalty_s) or wait_penalty_s<0):
        raise ValueError('Invalid robot roster, delay step or wait penalty')
    controls = {k:deepcopy(execution.get(k,{})) for k in ('start_delays_s','air_node_waits_s')}
    original = {r:list(windows) for r,windows in spans.items()}
    plans = _slots(execution, original, ends, critical_robot, controls)

    def propose(revised_spans):
        revised = list(revised_spans)
        if len(revised)!=len(original[critical_robot]) or any(
                not (isfinite(a) and isfinite(b) and 0<=a<b) or (i and a<revised[i-1][1])
                for i,(a,b) in enumerate(revised)):
            raise ValueError('Incomplete or overlapping revised process windows')
        adjusted = {r:list(windows) for r,windows in original.items()}
        adjusted[critical_robot] = revised
        updated = deepcopy(controls)
        winner = None
        for r,slots,source in plans:
            option = _redistribute(adjusted[r],_single_busy(adjusted,r),slots,source,step_s,wait_penalty_s)
            if option and (winner is None or option[0]>winner[0]):
                winner = option[0],r,source,option[1],option[2]
        if winner:
            _,r,(_,owner,node,_),changes,windows = winner
            adjusted[r] = windows
            waits = updated['air_node_waits_s'][r]
            del waits[owner][node]
            if not waits[owner]:
                del waits[owner]
            for (path,index),amount in changes.items():
                values = waits.setdefault(path,{})
                values[index] = values.get(index,0.) + amount
        return updated,adjusted
    return propose


def redistribute_suffix_waits(execution, spans, ends, critical_robot, revised_spans, *,
                              step_s=.25, wait_penalty_s=.01):
    """Return controls and predicted windows, pending a fresh common-clock check."""
    return prepare_suffix_waits(execution,spans,ends,critical_robot,
                                step_s=step_s,wait_penalty_s=wait_penalty_s)(revised_spans)
