"""Train the 16-input blocked-pose ranker from measured, wide-probe labels.

Input rows are numeric observations only. No task IDs, world coordinates or
robot commands are exported. Use a disjoint human prior for held-out studies.
"""
import argparse
from pathlib import Path
import numpy as np
from study_blocked_pose import fit


def train(x,y):
    x=np.asarray(x,float)
    y=np.asarray(y)
    if x.ndim!=2 or x.shape[1]!=16 or len(x)!=len(y) or y.ndim!=1:
        raise ValueError('Expected a feature matrix (n,16) and one label per row')
    if not np.isfinite(x).all() or set(y.tolist())!={0,1}:
        raise ValueError('Need measured positives and negatives')
    runs=[fit(x,y,seed=s)for s in range(1614,1619)]
    mean,scale=runs[0][:2]
    w,b,v,c=[np.array(items) for items in zip(*(z[2:]for z in runs),strict=True)]
    return dict(mean=mean,scale=scale,w=w,b=b,v=v,c=c)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('observations',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    with np.load(args.observations,allow_pickle=False)as obs:
        weights=train(obs['features'],obs['cleared'])
    np.savez_compressed(args.destination,**weights)
