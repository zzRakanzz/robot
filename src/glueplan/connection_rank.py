"""Rank untried curves with first-attempt outcomes from this solve only."""
from functools import lru_cache

import numpy as np


def _samples(curve):
    """Keep the original vertices and sample each segment at most 20 mm apart."""
    edges = np.diff(curve, axis=0)
    count = np.maximum(1, np.ceil(np.linalg.norm(edges, axis=1) / .02)).astype(int)
    parts = [a + np.arange(n)[:, None] * d / n for a, d, n in zip(curve, edges, count)]
    return np.vstack([curve[-1:], *parts])


def descriptors(points, connected, targets):
    """Log length and nearest/farthest distances to this solve's connected curves.

    Distances rank first probes only. No entry, clearance or motion is inferred.
    """
    from scipy.spatial import cKDTree
    tree = None
    if connected:
        tree = cKDTree(np.vstack([_samples(np.asarray(points[k], float))
                                  for k in sorted(connected)]))
    out = {}
    for k in targets:
        curve = np.asarray(points[k],float)
        length = np.linalg.norm(np.diff(curve,axis=0),axis=1).sum()
        gaps = np.full(2,5.)
        if tree is not None:
            distances = tree.query(_samples(curve))[0]
            gaps = [distances.min(), distances.max()]
        out[k] = np.log1p(np.r_[length,gaps]/.05).tolist()
    return out


def observe(previous, connected):
    """Label the previous first attempt after its geometric decision is known."""
    history = list(previous.get('first_attempt_samples',()))
    x = previous.get('first_attempt_features')
    if x is not None:
        history.append([*x,int(previous['selected_task_id'] in connected)])
    return history


def _sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))


@lru_cache(maxsize=1)
def _fit(samples):
    """Cache by exact ordered training rows. No file or prior plan is consulted."""
    batch = np.asarray(samples,float)
    x, y = batch[:,:3], batch[:,3]
    if len(np.unique(y))<2:
        return None
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.01)
    a = ((x-mean)/scale).clip(-4,4)
    ensemble = []
    for seed in range(5):
        rng = np.random.default_rng(1558+seed)
        w = rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],8))
        bias = np.zeros(8)
        out = np.zeros(8)
        c = 0.
        for _ in range(300):
            h = np.tanh(a@w+bias)
            residual = (_sigmoid(h@out+c)-y)/len(y)
            g = residual[:,None]*out*(1-h*h)
            w -= .08*(a.T@g+.01*w)
            bias -= .08*g.sum(axis=0)
            out -= .08*(h.T@residual+.01*out)
            c -= .08*residual.sum()
        ensemble.append((w,bias,out,c))
    return mean,scale,ensemble


def rank(history, inputs):
    """Refit at 40, 71, 102, ... labels. Always score the current geometry."""
    if len(history)<40 or not inputs:
        return {}
    size = 40+31*((len(history)-40)//31)
    model = _fit(tuple(tuple(row) for row in history[:size]))
    if model is None:
        return {}
    mean,scale,ensemble = model
    b = ((np.asarray(list(inputs.values()))-mean)/scale).clip(-4,4)
    votes = [_sigmoid(np.tanh(b@w+bias)@out+c) for w,bias,out,c in ensemble]
    return dict(zip(inputs,map(float,np.mean(votes,axis=0))))
