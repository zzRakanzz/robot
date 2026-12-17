"""Select disjoint directed two-task transfers using certified seven-axis junctions."""
from math import isfinite


def select_pairs(offers):
    # A candidate must save both elapsed time and physical carriage travel.
    # Time sets the primary ordering. E1 travel resolves equal-time choices.
    best = {}
    for offer in offers:
        a, b = offer['first'], offer['second']
        dt, de = offer['saved_s'], offer['saved_e1_m']
        if a == b or not all(map(isfinite, (dt, de))) or min(dt, de) <= 0:
            raise ValueError('Invalid certified inter-task transfer')
        key = tuple(sorted((a, b)))
        rank = (-dt, -de, a, b, offer['robot'], offer['port'])
        best[key] = min(rank, best.get(key, rank))
    used = set()
    pairs = []
    for a, b in sorted(best, key=lambda key: best[key]):
        if a not in used and b not in used:
            pairs.append((a, b))
            used.update((a, b))
    return pairs
