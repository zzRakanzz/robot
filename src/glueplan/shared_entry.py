"""Solve a small connected task group around a verified gun-off entry."""
from math import isfinite


def shared_entry_cycle(entry, transfers):
    """Return a maximum-coverage directed cycle and its transfer time.

    Transfers maps pairs of task identifiers to verified end-to-start
    durations on the same arm. Return arrives at entry start with gun off.
    No single-task return is implied. Only the reachable component is used.
    """
    outgoing = {}
    for (a,b),time in transfers.items():
        if not isfinite(time) or time < 0:
            raise ValueError("Transition durations must be finite and nonnegative")
        outgoing.setdefault(a, {})[b] = time
    layer = {(frozenset([entry]), entry): (0., (entry,))}
    best = None
    while layer:
        next_layer = {}
        for (seen, last), (cost, path) in layer.items():
            for target, dt in outgoing.get(last, {}).items():
                if target == entry:
                    candidate = (-len(path), cost+dt, path)
                    if best is None or candidate < best:
                        best = candidate
                elif target not in seen:
                    key = seen | {target}, target
                    nxt = cost+dt, path+(target,)
                    if key not in next_layer or nxt < next_layer[key]:
                        next_layer[key] = nxt
        layer = next_layer
    return (best[2], best[1]) if best is not None else None


def plan_detours(legs, transfers):
    """Order a small group of verified round trips on one arm at one anchor.

    legs maps task IDs to (approach, departure) seconds. transfers maps
    directed pairs to verified direct travel times including tool changes.
    Return order, direct edges actually selected, and total air time.
    Process durations are constant for this fixed set and excluded.
    """
    if not legs:
        return (), frozenset(), 0.
    keys = tuple(legs)
    anchor = object()
    costs = {}
    direct = set()
    for a in keys:
        inbound, outbound = legs[a]
        costs[anchor, a] = inbound
        costs[a, anchor] = outbound
        for b in keys:
            if a == b:
                continue
            via = outbound + legs[b][0]
            if (a, b) in transfers:
                dt = transfers[a, b]
                if not isfinite(dt) or dt < 0:
                    raise ValueError("Invalid transfer time")
                if dt <= via:
                    direct.add((a, b))
                    via = dt
            costs[a, b] = via
    cycle, seconds = shared_entry_cycle(anchor, costs)
    order = cycle[1:]
    return order, frozenset(direct.intersection(zip(order, order[1:]))), seconds


def transfer_candidates(events, lower_bound):
    """Prioritize consecutive beads by potential reduction in air travel.

    The callback returns a time lower bound in seconds, or None for a
    forbidden link. Waits and other intervening operations stay fixed.
    Results are (potential seconds saved, left index, right index).
    """
    trials = []
    prev = None
    for i, event in enumerate(events):
        phase = event['phase']
        if phase == 'glue':
            if prev is not None:
                budget = event['start'] - events[prev]['end']
                if budget > 0:
                    dt = lower_bound(prev, i)
                    if dt is not None:
                        if not isfinite(dt) or dt < 0:
                            raise ValueError("Invalid transfer lower bound")
                        if budget > dt:
                            trials.append((budget - dt, prev, i))
            prev = i
        elif phase not in ('air', 'exit', 'enter'):
            prev = None
    return sorted(trials, key=lambda x: -x[0])
