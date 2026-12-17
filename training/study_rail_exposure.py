"""Offline first-probe coverage study, independent of geometry outcomes.

Tasks are partitioned by the earliest estimated rail owner for this experiment.
The ordering within a rail is supplied by the caller and shared by both arms
of the comparison. No feasibility, timing or assignment is inferred.
"""
from collections import Counter, deque
from fractions import Fraction
from math import sqrt


def eligible_regions(tried, demand, tolerance=1.):
    """Keep original ranking inside a square-root allowance on regional counts."""
    remaining = [r for r,n in demand.items() if tried.get(r,0)<n]
    if not remaining:
        return set()
    floor = min(tried.get(r,0)/demand[r] for r in remaining)
    return {r for r in remaining if tried.get(r,0)/demand[r]<=floor+tolerance/sqrt(demand[r])}


def guarded(sequence, owner, tolerance=1.):
    """Apply a regional guard to the first remaining item in an ordered queue."""
    remaining = list(sequence)
    demand = Counter(owner[k] for k in remaining)
    tried = Counter()
    while remaining:
        eligible = eligible_regions(tried,demand,tolerance)
        i = next(i for i,k in enumerate(remaining) if owner[k] in eligible)
        selected = remaining.pop(i)
        tried[owner[selected]] += 1
        yield selected


def interleave(sequence, owner, *, proportional, reserved=None):
    """Respect regional probe slots and retain the first remaining item otherwise."""
    keys = list(sequence)
    if len(set(keys)) != len(keys):
        raise ValueError('Expected one item per first probe')
    queues = {}
    order = {k:i for i,k in enumerate(keys)}
    for k in keys:
        queues.setdefault(owner[k],deque()).append(k)
    demand = {r:len(q) for r,q in queues.items()}
    seen = Counter()
    for index in range(len(keys)):
        def priority(r):
            if reserved is not None and index not in reserved:
                return (order[queues[r][0]],)
            # A region with no prior probes gets a turn before any repeat.
            return (Fraction(seen[r], demand[r] if proportional else 1),order[queues[r][0]])
        selected = min((r for r,q in queues.items() if q),key=priority)
        seen[selected] += 1
        yield queues[selected].popleft()


def imbalance(sequence,owner):
    """Largest difference in proportions tried. Each prefix includes all regions."""
    demand = Counter(owner[k] for k in sequence)
    counts = Counter()
    for k in sequence:
        counts[owner[k]] += 1
        fractions = [counts[r]/demand[r] for r in demand]
        yield max(fractions)-min(fractions)
