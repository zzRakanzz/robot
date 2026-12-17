"""Move discretionary waits around consecutive tasks without cutting a bead."""
from math import isfinite


def _overlap(fleet):
    spans = [(0., float('inf'))]
    for events in fleet:
        spans = [(max(a, e['start']), min(b, e['end'])) for a, b in spans
                 for e in events if e['phase'] == 'glue'
                 and e['start'] < b and e['end'] > a]
    return spans


def propose_wait_moves(events_by_arm, *, movable, lookback=14, reserve_s=.001):
    """Rank changes of wait location on the common clock, before collision checks.

    movable maps arms to indices of discretionary stationary waits. Mandatory
    holds stay fixed. The proposal delays [first, pause) by delay_s, removes
    pause and sets the duration of the hold following the next bead to tail_s.
    The caller must check any new stop and reverify the complete timeline.
    """
    if len(events_by_arm) < 2 or not isfinite(reserve_s) or reserve_s < 0 or lookback < 1:
        raise ValueError('Expected multiple arms, positive lookback and nonnegative reserve')
    for events in events_by_arm.values():
        end = 0.
        for e in events:
            if e['start'] != end or not isfinite(e['end']) or e['end'] <= end:
                raise ValueError('Expected contiguous events from time zero')
            end = e['end']

    windows = _overlap(events_by_arm.values())
    before = sum(b-a for a,b in windows)
    trials = []
    for arm, events in events_by_arm.items():
        peers = _overlap(v for k,v in events_by_arm.items() if k != arm)
        free = set(movable.get(arm, ()))
        for i in range(2, len(events)-1):
            if not {i-1,i+1} <= free or events[i]['phase'] != 'glue':
                continue
            left, job, right = events[i-1:i+2]
            if any(e['phase'] not in ('wait','hold') for e in (left,right)):
                continue
            release = left['end']-left['start']
            slack = right['end']-right['start'] + release - reserve_s
            for first in range(i-2, max(-1,i-2-lookback), -1):
                if events[first]['phase'] in ('wait','hold'):
                    break
                start = events[first]['start']
                for a,b in peers:
                    if not a <= job['start'] < b:
                        continue
                    shift = min(a-start, slack)
                    if shift <= 0:
                        continue
                    # Evaluate total overlap, including other disjoint windows.
                    score = before
                    for j in range(first,i+1):
                        e = events[j]
                        if e['phase'] != 'glue':
                            continue
                        dt = shift-release if j == i else shift
                        for lo,hi in peers:
                            score += max(0.,min(hi,e['end']+dt)-max(lo,e['start']+dt))
                            score -= max(0.,min(hi,e['end'])-max(lo,e['start']))
                    if score > before + 1e-9:
                        trials.append(dict(arm=arm, first=first, pause=i-1,
                                           delay_s=shift, tail_s=slack+reserve_s-shift,
                                           overlap_s=score, affected_s=right['end']-start))
    return sorted(trials,key=lambda x:(-round(x['overlap_s'],9),x['affected_s']))
