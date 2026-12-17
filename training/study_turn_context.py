"""Compare wrist decisions with and without normalized body context.

Run as a training study only. No on-line plans or deployed weights are read.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from train_human_turn import samples, fit, predict, metrics, length_prior


def context(points, bounds):
    """Distance to the nearest body end, centre plane and floor, by extent."""
    lo, hi = np.asarray(bounds, float)
    if np.any(hi<=lo):
        raise ValueError('Expected positive body extent')
    xyz = (np.asarray(points, float)-lo)/(hi-lo)
    x, y, z = ((xyz[:-1]+xyz[1:])*.5).T
    return np.column_stack((np.minimum(x,1.-x), np.abs(y-.5), z))


def predictions(x, y, vx, vy, tx):
    # Fit a shared distance baseline. Shrink only on the validation fold.
    c, d = length_prior(x, y)
    base = expit(c+d*tx[:,0])
    base_val = expit(c+d*vx[:,0])
    result = {'length':(base,0.)}
    for name, width in [('geometry',8),('body',11)]:
        model = fit(x[:,:width],y,vx[:,:width],vy,residual=True)
        delta = predict(vx[:,:width],model)-base_val
        gate = float(np.clip(delta@(vy-base_val)/(delta@delta+1e-10),0.,1.))
        scores = predict(tx[:,:width],model)
        result[name] = scores,1.
        result[name+'_gated'] = base + gate*(scores-base),gate
    return result


def budget_metrics(labels, scores):
    """Compare the same number of candidate edges, with fractional credit for ties."""
    result = {}
    for fraction in (.1, .25, .5):
        count = int(np.ceil(len(labels)*fraction))
        cutoff = np.sort(scores)[-count]
        tied = scores==cutoff
        above = scores>cutoff
        hits = labels[above].sum() + (count-above.sum())*labels[tied].mean()
        result[str(fraction)] = dict(count=count, hits=float(hits))
    return result


def study(station, demonstrations):
    rows = list(samples(station,demonstrations,with_index=True))
    boxes = {d['audit']['task_id']:np.asarray(d['features']['vehicle_bbox_m'])
             for d in map(json.loads,demonstrations.read_bytes().splitlines())}
    curves = {s['segment_id']:np.array([n['xyz_m'] for n in s['nodes']])
              for s in json.loads(station.read_bytes())['segments']}
    ids = sorted({k for _,k,*_ in rows})
    boxes_used = np.asarray([boxes[k] for k in ids])
    if not np.allclose(boxes_used,boxes_used[0]):
        raise ValueError('Evaluate one body at a time')
    lo,hi = boxes_used[0,:,0]
    boundaries = np.linspace(lo,hi,4)
    extra = {k:context(curves[k],boxes[k]) for k in ids}
    features = [(fold,k,np.r_[x,extra[k][j]],label) for fold,k,x,label,j in rows]
    report = {}
    pooled = {}
    budget = {}
    for region in (None,0,1,2):
        test = {k for f,k,*_ in rows if f=='evaluation' and
                (region is None or np.searchsorted(boundaries[1:-1],curves[k][:,0].mean())==region)}
        if not test:
            continue
        if region is not None:
            left = min(boundaries[region],*(curves[k][:,0].min() for k in test))-.1
            right = max(boundaries[region+1],*(curves[k][:,0].max() for k in test))+.1
        def select(split):
            def eligible(k):
                if split=='evaluation':
                    return k in test
                return region is None or curves[k][:,0].max()<left or curves[k][:,0].min()>right
            a,b,c = zip(*[(x,y,k) for f,k,x,y in features if f==split and eligible(k)])
            return np.array(a),np.array(b),np.array(c)
        x,y,train = select('train')
        vx,vy,val = select('validation')
        tx,ty,groups = select('evaluation')
        desc = dict(train=len(set(train)),validation=len(set(val)),evaluation=len(test),edges=len(ty))
        budget[str(region)] = dict(positives=int(ty.sum()))
        report['holdout' if region is None else str(region)] = desc
        for name,(pred,gate) in predictions(x,y,vx,vy,tx).items():
            desc[name] = dict(metrics(ty,pred,groups),gate=gate)
            budget[str(region)][name] = budget_metrics(ty,pred)
            if region is not None:
                pooled.setdefault(name,[]).append((ty,pred,groups))
    report['pooled'] = {name:metrics(*(np.concatenate(v) for v in zip(*folds)))
                        for name,folds in pooled.items()}
    budget['pooled'] = {name:budget_metrics(*(np.concatenate(v) for v in list(zip(*folds))[:2]))
                        for name,folds in pooled.items()}
    return report,budget


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('station',type=Path)
    parser.add_argument('demonstrations',type=Path)
    print(json.dumps(study(**vars(parser.parse_args())),indent=2))
