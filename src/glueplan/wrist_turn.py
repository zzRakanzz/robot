"""Choose a common wrist turn for a whole stroke, never wrap individual knots."""
from math import ceil, floor, tau
import numpy as np


def closer_wrist_turn(path, process, arm):
    """Return a closer bounded proposal. The caller must verify all motion."""
    from scipy.spatial import cKDTree
    q = np.asarray(process['q7'], dtype=float)
    lo, hi = arm.axis_bounds[-1]
    lower = ceil((lo - q[:, -1].min()) / tau)
    upper = floor((hi - q[:, -1].max()) / tau)
    if lower == upper == 0:
        return None
    times = np.asarray(path['time_s'])
    mask = np.zeros(len(times), dtype=bool)
    for e in path['events']:
        if e['phase'] in ('air', 'enter', 'exit'):
            mask |= (times >= e['start']) & (times <= e['end'])
    if not mask.any():
        return None
    weights = np.ones(q.shape[1])
    weights[0] = .7
    weights[-3:] = [.6, .6, .35]
    tree = cKDTree(np.asarray(path['q7'])[mask] * weights)
    def cost(line):
        return float(tree.query(line * weights)[0].min())
    best, proposal = cost(q), None
    for turn in range(lower, upper + 1):
        if turn == 0:
            continue
        line = q.copy()
        line[:, -1] += turn * tau
        score = cost(line)
        if score < best and all(np.allclose(arm.tool(x), arm.tool(y), atol=1e-9, rtol=0)
                                for x, y in zip(q, line)):
            best = score
            proposal = (turn, dict(process, q7=line.tolist()))
    return proposal
