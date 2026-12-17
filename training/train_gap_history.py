"""Train and evaluate on independent groups of robot pairs or stations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from glueplan.gap_history import features, probability_clear


def fit(gaps, labels, history=True):
    x = features(gaps, history)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or set(y) != {0., 1.}:
        raise ValueError('Training needs examples of both outcomes')
    n, d = x.shape
    rng = np.random.default_rng(20261214)
    initial = np.r_[rng.normal(0, .2, size=(d+1, 8)).ravel(), rng.normal(0, .2, 9)]

    def loss(params):
        W = params[:-9].reshape(d+1, 8)
        a = np.tanh(x @ W[:-1] + W[-1])
        v = params[-9:-1]
        z = a @ v + params[-1]
        dz = (expit(z) - y) / n
        da = dz[:, None] * v * (1 - a*a)
        grad = np.r_[(x.T @ da).ravel(), da.sum(0), a.T @ dz, dz.sum()]
        reg = .001
        value = np.mean(np.logaddexp(0, z) - y*z) + reg/2 * (params @ params)
        return value, grad + reg*params

    opt = minimize(loss, initial, jac=True, method='L-BFGS-B', options=dict(maxiter=2000))
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def evaluate(records, output):
    groups = np.array([row.get('station_group') or '-'.join(sorted(row['pair'])) for row in records])
    if len(np.unique(groups)) < 2:
        raise ValueError('Need at least two held-out groups')
    gaps = np.array([[a['history'] for a in row['options']] for row in records])
    y = np.array([[a['clear'] for a in row['options']] for row in records], dtype=float)
    if gaps.shape != (len(records), 2, 8) or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected two alternatives with binary labels')
    output.mkdir(parents=True, exist_ok=False)
    scores = dict(gap=gaps[:, :, -1], linear=gaps[:, :, -1]+6*np.diff(gaps[:, :, -2:], axis=2)[:, :, 0])
    folds = np.unique(groups)
    for kind in ('instant', 'history'):
        pred = np.zeros_like(y)
        for i, group in enumerate(folds):
            hold = groups == group
            w = fit(gaps[~hold].reshape(-1, 8), y[~hold].ravel(), kind == 'history')
            pred[hold] = probability_clear(gaps[hold], w)
            np.save(output / f'{kind}_{i}.npy', w)
        scores[kind] = pred
    summary = []
    for group in [*folds, None]:
        mask = groups == group if group is not None else np.ones(len(groups), dtype=bool)
        unique = mask & (y.sum(1) == 1)
        for name, score in scores.items():
            delta = score[:, 0] - score[:, 1]
            correct = delta * (y[:, 0] - y[:, 1]) > 0
            row = dict(group=group, method=name, cases=int(mask.sum()), unique=int(unique.sum()),
                       correct=int(correct[unique].sum()), ties=int((delta[unique] == 0).sum()))
            if name in ('instant', 'history'):
                row['brier'] = float(np.mean((score[mask]-y[mask])**2))
            summary.append(row)
    np.savez_compressed(output / 'predictions.npz', **scores, clear=y, group=groups)
    (output / 'summary.json').write_text(json.dumps(dict(held_out=folds.tolist(), rows=summary),
                                                    indent=2), encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(evaluate(json.loads(args.data.read_bytes())['records'], args.output)[-1])
