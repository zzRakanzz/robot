"""Experimental clearance forecast for ranking time shifts, never collision acceptance."""
import numpy as np
from .shift_forecast import command_at


def features(gaps, history=True):
    """Eight nonnegative distances in metres, 50 ms apart, oldest first."""
    h = np.asarray(gaps, dtype=float)
    if h.shape[-1:] != (8,) or not np.isfinite(h).all() or np.any(h < 0):
        raise ValueError('Eight finite, nonnegative clearance measurements required')
    current = np.log1p(h[..., -1:] / .007)
    if not history:
        return current
    return np.concatenate((current, np.arcsinh(np.diff(h, axis=-1) / .007)), axis=-1)


def probability_clear(gaps, weights):
    """Estimate P(clearance >= 7 mm, 300 ms ahead). Supports a last-state ablation."""
    w = np.asarray(weights, dtype=float)
    if w.shape not in ((25,), (81,)) or not np.isfinite(w).all():
        raise ValueError('Invalid gap history model')
    x = features(gaps, history=w.size == 81)
    W = w[:-9].reshape(-1, 8)
    z = np.tanh(x @ W[:-1] + W[-1]) @ w[-9:-1] + w[-1]
    return np.exp(-np.logaddexp(0., -z))


def rank_shifts(weights, measure):
    """Return a reserve_chains forecast. measure(a,qa,b,qb) must give full-range CAD gaps."""
    last_only = np.asarray(weights).shape == (25,)
    def forecast(paths, pair, when):
        cutoff = when - .30
        if cutoff < .35:
            return None
        a, b = pair
        gaps = []
        for lag in range(0 if last_only else 7, -1, -1):
            t = max(0., cutoff - lag * .05)
            gaps.append(measure(a, command_at(paths[a], t)['q7'],
                                b, command_at(paths[b], t)['q7']))
        return 1. - float(probability_clear(gaps*8 if last_only else gaps, weights))
    return forecast
