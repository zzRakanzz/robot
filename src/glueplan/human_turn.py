"""Local human reorientation cues. Only curve geometry enters inference."""
from functools import lru_cache
from pathlib import Path
import numpy as np


def edge_features(points):
    """Features in body axes, metres. Translation and lateral reflection invariant."""
    xyz=np.asarray(points,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<2 or not np.isfinite(xyz).all():
        raise ValueError('Expected finite 3D polyline')
    delta=np.diff(xyz,axis=0)
    ds=np.linalg.norm(delta,axis=1)
    unit=delta/np.maximum(ds[:,None],1e-12)
    bends=1.-np.clip((unit[1:]*unit[:-1]).sum(1),-1.,1.)
    arc=ds.sum()
    if arc<=0:raise ValueError('Zero-length curve')
    return np.column_stack([np.log1p(ds/.05),ds/arc,np.abs(unit),
        np.maximum(np.r_[0.,bends],np.r_[bends,0.]),np.minimum(np.r_[0.,bends],np.r_[bends,0.]),
        np.full(len(ds),np.linalg.norm(xyz[-1]-xyz[0])/arc)])


@lru_cache(maxsize=1)
def _policy():
    file=Path(__file__).parent/'_engine/workspace/abb_planner_release/backend/neural_feedback/human_turn.npz'
    with np.load(file,allow_pickle=False) as raw:
        return {k:raw[k] for k in ('mean','scale','w','b','v','c')}


def scores(features,model):
    z=(features-model['mean'])/model['scale']
    logit=np.tanh(z@model['w']+model['b'])@model['v']+model['c']
    return 1./(1.+np.exp(-np.clip(logit,-50.,50.)))


def human_turn_scores(points):
    return scores(edge_features(points),_policy())


def diagnose_turn(points,feedback,posterior):
    """Locate a measured continuation failure in the original polyline."""
    if feedback.get('reason')!='no_local_step' or 'blocked_u' not in feedback:
        return None
    lengths=np.linalg.norm(np.diff(np.asarray(points,float),axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    arc/=arc[-1]
    u=feedback['blocked_u']
    incident=np.flatnonzero((arc[:-1]<=u+1e-10)&(u<=arc[1:]+1e-10)&(lengths>0))
    if not len(incident):return None
    j=int(incident[np.argmax(posterior[incident])])
    return dict(blocked_u=float(u),edge=j,turn_score=float(posterior[j]),
                adjust_wrist=bool(posterior[j]>=.5))
