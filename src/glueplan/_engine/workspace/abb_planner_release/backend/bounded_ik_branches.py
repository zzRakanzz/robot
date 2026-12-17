"""Keep bounded IK alternatives for geometric beam search.

This is a proposal utility: it ranks joint coordinates, not collision-free paths.
Only explicitly periodic wrist axes may acquire 2*pi equivalents; E1 must never
wrap. The caller must validate each proposed state and the edge from its parent.
"""
from itertools import product
import math

import numpy as np


def rank_equivalent_branches(choices, previous, bounds, *, weights=None,
                             periodic_axes=(4, 6), max_step=None,
                             max_results=None):
    """Return all admissible equivalents, closest first in the supplied metric.

    Unlike a single nearest-solution selector, this preserves another IK branch
    when the closest branch is blocked by the actual CAD collision oracle.
    ``max_step`` bounds coordinate changes (m for E1, rad for arm joints); an
    infinite component leaves that coordinate unbounded by this extra filter.
    No geometric or reachability certificate is produced by this function.
    """
    old = np.asarray(previous, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    rows = np.asarray(choices, dtype=float)
    if old.ndim != 1 or not len(old) or not np.isfinite(old).all():
        raise ValueError('A finite previous joint state is required')
    width = len(old)
    if rows.size == 0:
        rows = np.empty((0, width))
    if (rows.ndim != 2 or rows.shape[1] != width
            or limits.shape != (width, 2)
            or not np.isfinite(rows).all() or not np.isfinite(limits).all()
            or np.any(limits[:, 0] > limits[:, 1])
            or np.any(old < limits[:, 0] - 1e-10)
            or np.any(old > limits[:, 1] + 1e-10)):
        raise ValueError('Malformed IK branches or joint limits')
    scale = np.ones(width) if weights is None else np.asarray(weights, dtype=float)
    if scale.shape != (width,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Metric weights must be finite and positive')
    axes = tuple(periodic_axes)
    if (len(set(axes)) != len(axes)
            or any(type(k) is not int or k <= 0 or k >= width for k in axes)):
        raise ValueError('Periodic axes must be distinct arm coordinates; E1 cannot wrap')
    step = np.full(width, np.inf) if max_step is None else np.broadcast_to(
        np.asarray(max_step, dtype=float), (width,))
    if np.isnan(step).any() or np.any(step < 0):
        raise ValueError('Step limits must be non-negative')
    if max_results is not None and (type(max_results) is not int or max_results < 1):
        raise ValueError('max_results must be a positive integer')
    fixed = [k for k in range(width) if k not in axes]
    ranked = []
    for row in rows:
        if any(row[k] < limits[k, 0] - 1e-10 or row[k] > limits[k, 1] + 1e-10 for k in fixed):
            continue
        shifts = []
        for k in axes:
            low = math.ceil((limits[k, 0] - row[k] - 1e-10) / (2 * math.pi))
            high = math.floor((limits[k, 1] - row[k] + 1e-10) / (2 * math.pi))
            shifts.append(range(low, high + 1))
        if math.prod(map(len, shifts)) > 4096:
            raise ValueError('Too many periodic equivalents for a bounded proposal')
        for values in product(*shifts):
            q = row.copy()
            for k, turn in zip(axes, values):
                q[k] += 2 * math.pi * turn
            if (np.any(q < limits[:, 0] - 1e-10)
                    or np.any(q > limits[:, 1] + 1e-10)
                    or np.any(np.abs(q - old) > step + 1e-10)):
                continue
            if any(np.max(np.abs(q - other)) <= 1e-10 for _, other in ranked):
                continue
            ranked.append((float(np.dot((q - old) * scale, (q - old) * scale)), q))
    ranked.sort(key=lambda pair: pair[0])
    if max_results is not None:
        ranked = ranked[:max_results]
    return np.asarray([q for _, q in ranked], dtype=float).reshape(-1, width)
