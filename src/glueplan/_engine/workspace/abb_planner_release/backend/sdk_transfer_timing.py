"""Timed reassignment: preserve late reservations, advance one free prefix.

The screen can reject a proposal. Only the full clock reviewer may accept it.
"""
from functools import lru_cache
from itertools import combinations
from math import floor, ceil, inf
from time import perf_counter

import numpy as np

from compose_current_execution import compose_execution
from sdk_exchange_search import _order_events, _precedences_met, _concurrency
from sdk_paired_releases import paired_releases, advance_prefixes
from sdk_slack_overlap import _intersect


def _first_contact(ends, state, oracle, step, deadline):
    """Cache a sampled pair by relative start, including parked endpoints."""
    @lru_cache(None)
    def bounds(robot):
        times = np.minimum(np.arange(0., ends[robot]+step, step), ends[robot])
        poses = [state(robot, float(t)) for t in times]
        boxes = []
        for pose in poses:
            if perf_counter() >= deadline:
                raise TimeoutError
            boxes.append([(p.lo, p.hi) for p in oracle.pose(robot, pose).parts])
        data = np.asarray(boxes)
        lo, hi = data[:, :, 0], data[:, :, 1]
        return poses, lo, hi, lo.min(1), hi.max(1)

    @lru_cache(None)
    def first(x, y, dt):
        v, l, h, left, right = bounds(x)
        w, g, k, low, high = bounds(y)
        ticks = np.arange(min(0, dt), max(len(v), len(w)+dt))
        i = np.clip(ticks, 0, len(v)-1)
        j = np.clip(ticks-dt, 0, len(w)-1)
        guard = oracle.threshold + .002
        near = np.flatnonzero(np.maximum(left[i]-high[j], low[j]-right[i]).max(1) <= guard)
        for begin in range(0, len(near), 128):
            if perf_counter() >= deadline:
                raise TimeoutError
            pos = near[begin:begin+128]
            u, z = i[pos], j[pos]
            gap = np.maximum(l[u, :, None]-k[z, None, :], g[z, None, :]-h[u, :, None])
            for n in pos[gap.max(-1).min((1, 2)) <= guard]:
                if oracle(x, v[i[n]], y, w[j[n]])['status'] != 'clear':
                    return float(ticks[n]*step)
        return inf
    return first


def _anchors(spans, ends, offsets, row, bound, step, first, deadline, stats):
    a, b = row['from_robot'], row['to_robot']
    other = sorted(set(ends)-{a,b}, key=lambda r: (offsets[r], r))
    if len(other) != 2:
        yield {r: round(v/step)*step for r, v in offsets.items() if r in ends}
        return
    x, y = other
    # Keep the two unaffected arms close to their relative phase. Reopen
    # the changed pair's gap by the amount of motion removed from the donor.
    gap = round((offsets[y]-offsets[x])/step)
    adjacent = [i*step for i in range(gap-2, gap+3) if first(x, y, i) == inf]
    if not adjacent:
        return
    lower = max(ceil((ends[b]-bound)/step),
                floor((offsets[a]-offsets[b]-row['donor_motion_s'])/step))
    upper = floor((bound-ends[a])/step)
    releases = []
    for start in range(lower, upper+1, 16):
        if perf_counter() >= deadline:
            raise TimeoutError
        gaps = [t*step for t in range(start, min(start+16, upper+1))]
        releases.extend(paired_releases(spans, ends, [(b,a),(x,y)], [gaps, adjacent],
            bound_s=bound, step_s=step, min_all_s=0., keep_per_offset=5, overlap_first=True))
    stats['phase_options'] = len(releases)
    for item in sorted(releases, key=lambda p: (-round(p['predicted_all_robot_processing_s'], 8),
                        round(p['predicted_Cmax_s'], 8), -p['concurrency_s'][2])):
        if perf_counter() >= deadline:
            raise TimeoutError
        yield item['start_delays_s']


def _hint(spans, windows, base, precedences, *, opt=None, node=None):
    delays = dict(base)
    waits = {}
    corrected = dict(windows)
    placed = {r: [(l+v,h+v) for l,h in spans[r]] for r,v in base.items()}
    if opt:
        r, shift = opt['robot'], opt['advance']
        delays[r] -= shift
        waits[r] = {node['air_owner_id']: {str(node['air_source_node_index']): shift}}
        placed[r] = [(l-shift, h-shift) if i <= opt['cut'] else (l,h)
                     for i,(l,h) in enumerate(placed[r])]
        for task, (rid,l,h) in windows.items():
            if rid == r and l >= node['time_s']:
                corrected[task] = (rid, l+shift, h+shift)
    if not _precedences_met(corrected, delays, precedences):
        return None
    shared = None
    for runs in placed.values():
        shared = runs if shared is None else _intersect(shared, runs)
    return dict(start_delays_s=delays, air_node_waits_s=waits, processing_windows_s=shared,
                concurrency_s=_concurrency(placed, {}), joint_verified=False)


def transfer_hints(trial, profile, row, offsets, oracle, *, bound, minimum, deadline_s,
                   step=.125, keep=4, precedences=()):
    if step <= 0. or keep < 1:
        raise ValueError('Invalid transfer sampling or retention')
    stats = dict(phase_options=0, anchors_screened=0, prefixes_screened=0,
                 rejected_motion=0, rejected_hold=0, timeout=False)
    raw = compose_execution(trial, [], profile, events_only=True)
    spans, ends, state, windows = _order_events(raw)
    offsets = {r:offsets.get(r,0.) for r in spans}
    air = {r: [n for n in ch['original_clock_nodes'] if n['event_code']=='PATH_SAMPLE'
               and 'air_owner_id' in n and 'air_source_node_index' in n]
           for r,ch in raw['command_chains'].items()}
    del raw
    first = _first_contact(ends, state, oracle, step, deadline_s)
    options = []
    def emit(opt=None, node=None):
        hint = _hint(spans, windows, starts, precedences, opt=opt, node=node)
        if hint is None or hint['concurrency_s'][len(spans)] < minimum-1e-9:
            return
        hint.update(predicted_Cmax_s=finish, predicted_all_robot_processing_s=hint['concurrency_s'][len(spans)])
        options.append(hint)
    try:
        for starts in _anchors(spans, ends, offsets, row, bound, step, first, deadline_s, stats):
            finish = max(ends[r]+v for r,v in starts.items())
            if finish >= bound-1.e-8:
                continue
            stats['anchors_screened'] += 1
            if perf_counter() >= deadline_s:
                raise TimeoutError
            if any(first(x,y,round((starts[y]-starts[x])/step)) < inf for x,y in combinations(starts,2)):
                continue
            stats['base_starts'] = starts
            stats['base_overlap_s'] = _concurrency(spans, starts)[len(spans)]
            proposals = advance_prefixes(spans, starts, step_s=step, minimum_s=minimum)
            for opt in proposals:
                if perf_counter() >= deadline_s:
                    raise TimeoutError
                if options and opt['all_processing_s'] < options[0]['predicted_all_robot_processing_s']-1e-8:
                    break
                r = opt['robot']
                delay = starts[r]-opt['advance']
                mid = (opt['at']+opt['until'])/2
                node = min((n for n in air[r] if opt['at'] <= n['time_s'] < opt['until']),
                           key=lambda n: abs(n['time_s']-mid), default=None)
                if node is None:
                    continue
                stats['prefixes_screened'] += 1
                t = node['time_s']
                peers = [y for y in starts if y != r]
                if any(first(r,y,round((starts[y]-delay)/step)) <= t for y in peers):
                    stats['rejected_motion'] += 1
                    continue
                if any(oracle(r,node,y,state(y,min(ends[y],max(0.,float(h)-starts[y]))))['status']!='clear'
                       for y in peers for h in np.linspace(t+delay,t+starts[r],ceil(opt['advance']/.03)+1)):
                    stats['rejected_hold'] += 1
                    continue
                emit(opt, node)
                if len(options) >= keep:
                    break
            if not options:
                emit()
            if options:
                break
    except TimeoutError:
        stats['timeout'] = True
    stats['relative_offsets_screened'] = first.cache_info().misses
    return options, stats

