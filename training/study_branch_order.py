"""Offline study of blocked-pose ordering. No task IDs or prior trajectories."""
import numpy as np
from glueplan.body_field import predict
from train_expansion import train


class PoseOrder:
    """Use the same visible feature prefix when fitting and scoring a fold."""
    def __init__(self, rows, passed, *, visible=16):
        if visible not in (10, 13, 16):
            raise ValueError("Use the space, motion or human-interaction prefix")
        self.visible = visible
        self.weights = tuple(train(self._visible(rows), passed).values())

    def _visible(self, rows):
        x = np.asarray(rows, float)
        if x.ndim != 2 or x.shape[1] != 16:
            raise ValueError("Expect 16 features per proposed pose")
        if self.visible == 16:
            return x
        masked = np.zeros_like(x)
        masked[:, :self.visible] = x[:, :self.visible]
        return masked

    def scores(self, rows):
        return predict(self._visible(rows), self.weights)


def query_order(scores, *, pool=True):
    """Yield (branch, local index) within one bead. Ties follow input order."""
    groups = [np.asarray(g, dtype=float) for g in scores]
    if any(g.ndim != 1 or not np.isfinite(g).all() for g in groups):
        raise ValueError("Each branch needs a finite list of scores")
    if not pool:
        for i, group in enumerate(groups):
            for j in np.argsort(-group, kind="stable"):
                yield i, int(j)
        return
    if not groups:
        return
    ends = np.cumsum([len(g) for g in groups])
    order = np.argsort(-np.concatenate(groups), kind="stable")
    for j, i in zip(order, np.searchsorted(ends, order, side="right")):
        yield int(i), int(j - (ends[i - 1] if i else 0))
