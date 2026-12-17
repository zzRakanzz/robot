"""Align noncritical processing intervals to two shared reservations.

The only controls changed are waits at original gun-off nodes.  Schedule scores
are proposals. Inter-arm clearance must be evaluated on the new clock.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from math import floor, isfinite

from sdk_exchange_search import _concurrency, _precedences_met
from sdk_slack_overlap import _intersect, _intervals


def _sites(events, group, waits):
    """Index the real inbound air nodes and the last relocatable wait per arm."""
    sites = {r: defaultdict(list) for r in group}
    last = {}
    operations = defaultdict(list)
    opened = {}
    for e in sorted(events, key=lambda v: (v['time_s'], v['sequence'])):
        r = e['robot_id']
        code = e['event_code']
        if code == 'DISPENSE_START':
            opened[r] = e
        elif code == 'DISPENSE_END':
            start = opened.pop(r)
            if e['time_s'] > start['time_s']:
                operations[r].append((start['seam_id'], start.get('operation_index')))
        elif r in sites and not e.get('glue_on', True) and 'air_source_node_index' in e:
            if code == 'PATH_SAMPLE' and 'air_owner_id' in e and e.get('phase') != 'exit':
                sites[r][e['operation_index']].append(e)
            elif code == 'WAIT_START' and e['owner_id'].startswith('air_wait:'):
                key, index = e['owner_id'][len('air_wait:'):].rsplit(':', 1)
                budget = waits.get(r, {}).get(key, {}).get(index, 0.)
                if budget > 0.:
                    last[r] = (key, index, e['time_s'], budget)
    return sites, last, operations


def _align(intervals, windows, wait, step_s, slack):
    """Maximize potential covered length, retaining two distinct task starts."""
    _, _, start, budget = wait
    best = None
    for i, j in combinations(range(len(intervals) - 1), 2):
        if intervals[i][0] <= start:
            continue
        offsets = []
        score = 0.
        for (l, h), k in zip(windows, (i, j)):
            a, b = intervals[k]
            offsets.append(round((l + h - a - b) / (2 * step_s)) * step_s)
            score += min(h - l, b - a)
        first, second = offsets
        if first < -budget or first > second or second > slack:
            continue
        row = (score, ((i, first), (j, second)))
        if best is None or row > best:
            best = row
    return best[1] if best else None


def _post(spans, ends, group, config, sites, operations, step_s, precedences):
    """Use only remaining slack after the other group members finish dispensing."""
    def allowed(proposed):
        if not precedences:
            return True
        bounds = {task: (r, *span) for r, chain in proposed.items()
                  for (task, _), span in zip(operations[r], chain)}
        return _precedences_met(bounds, {}, precedences)

    if not allowed(spans):
        return None
    score = _concurrency(spans, {})
    changed = []
    for r in group:
        other_end = max((spans[p][-1][1] for p in group if p != r), default=0.)
        slack = max(ends.values()) - ends[r]
        for i in range(config[r][-1][0] + 1, len(spans[r])):
            if spans[r][i][0] < other_end or not sites[r].get(operations[r][i][1]):
                continue
            for n in range(1, floor(slack / step_s) + 1):
                delay = n * step_s
                shifted = spans[r][:i] + [(a + delay, b + delay) for a, b in spans[r][i:]]
                trial = dict(spans)
                trial[r] = shifted
                value = _concurrency(trial, {})
                if (value[2] > score[2] + 1.e-9 and value[len(spans)] >= score[len(spans)] - 1.e-9
                        and allowed(trial)):
                    score = value
                    changed = [(r, i, delay)]
    return changed, score


def overlap_windows(execution, group_retiming, *, max_candidates=4, step_s=.025,
                    post_step_s=.25, precedences=()):
    """Return timing-only candidates for an already accepted group schedule.

    The final shared wait is advanced once for the whole moving group. Time is
    put back at two inbound air nodes and a subsequent recovery node. Using
    twice the earliest required advance first gives room for a shared approach.
    Remaining candidates consume progressively less of that reserve.
    """
    if not all(isfinite(t) and t > 0 for t in (step_s, post_step_s)) or max_candidates < 1:
        raise ValueError('Positive timing grids and candidate count required')
    origin = group_retiming.get('proposal', {})
    group = tuple(origin.get('group', ()))
    if not group:
        return []
    fixed = (origin['critical'], origin['anchor'])
    clock = execution['common_clock']
    if group_retiming.get('final_clock_sha256') != clock.get('clock_sha256'):
        return []
    controls = dict(start_delays_s=execution['start_delays_s'],
                    air_node_waits_s=execution.get('air_node_waits_s', {}))
    if group_retiming.get('controls', controls) != controls:
        return []
    robots, spans, ends = _intervals(execution)
    if sorted((*group, *fixed)) != robots or not all(spans.values()):
        return []
    sites, last, operations = _sites(clock['original_events'], group, controls['air_node_waits_s'])
    if len(last) != len(group):
        return []
    latest = max(at + budget for _, _, at, budget in last.values())
    windows = [w for w in _intersect(spans[fixed[0]], spans[fixed[1]]) if w[0] > latest][:2]
    if len(windows) < 2:
        return []
    cmax = max(ends.values())
    slack = min(cmax - ends[r] for r in group)
    config = {r: _align(spans[r], windows, last[r], step_s, slack) for r in group}
    if not all(config.values()):
        return []
    latest_shift = max(seq[-1][1] for seq in config.values())
    earliest = min(0., min(seq[0][1] for seq in config.values()))
    available = min(wait[3] for wait in last.values())
    if earliest < -available:
        return []
    lead = max(-available, 2 * earliest)
    baseline = _concurrency(spans, {})
    candidates = []
    for n in range(max_candidates):
        prior = min(earliest, lead + n * post_step_s)
        edits = deepcopy(controls)
        waits = edits['air_node_waits_s']
        changed = dict(spans)
        finish = dict(ends)

        def add(r, i, dt, first=False):
            if dt <= 1.e-9:
                return True
            nodes = sites[r].get(operations[r][i][1])
            if not nodes:
                return False
            mid = (nodes[0]['time_s'] + nodes[-1]['time_s']) / 2
            e = nodes[0] if first else min(nodes, key=lambda x: abs(x['time_s'] - mid))
            ix = str(e['air_source_node_index'])
            slot = waits[r].setdefault(e['air_owner_id'], {})
            slot[ix] = slot.get(ix, 0.) + dt
            return True

        for r, seq in config.items():
            key, index, at, budget = last[r]
            waits[r][key][index] = budget + prior
            (i, a), (j, b) = seq
            if not (add(r, i, a-prior) and add(r, j, b-a) and add(r, j+1, latest_shift-b)):
                return candidates
            shifted = []
            for k, (l, h) in enumerate(spans[r]):
                delta = (0. if l <= at else prior) if k < i else a if k < j else b if k == j else latest_shift
                shifted.append((l + delta, h + delta))
            changed[r] = shifted
            finish[r] += latest_shift
        post = _post(changed, finish, group, config, sites, operations, post_step_s, precedences)
        if post is not None:
            adjustments, overlap = post
            for r, i, delta in adjustments:
                add(r, i, delta, first=True)
                finish[r] += delta
            if (overlap[len(robots)] > baseline[len(robots)] + 1.e-8
                    and overlap[2] >= baseline[2] - 1.e-8 and max(finish.values()) <= cmax + 1.e-8):
                candidates.append(dict(controls=edits, predicted_Cmax_s=max(finish.values()),
                    processing_overlap=overlap, config=config, post=adjustments, early=prior,
                    finish_s=finish, target_windows_s=windows, accepted=False, joint_verified=False))
        if prior == earliest:
            break
    return candidates
