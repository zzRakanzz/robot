"""Whole-route holdout study of first feasible pose cost. No robot commands."""
import csv
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit


def retry_pair(order, poses, first, feasible, *, width=3):
    """Compare next-ranked vs. different joint pose on one shared query stream.

    Start after the failed anchor. Charge all rejected queries, including the
    tail when fewer than width alternatives pass. Exclude rail translation.
    """
    if width < 1 or len(set(order)) != len(order):
        raise ValueError('Need a positive width and distinct candidates')
    start = order.index(first)+1
    q = np.asarray(poses[first], dtype=float)
    choices = []
    queries = 0
    for i in order[start:]:
        queries += 1
        if feasible(i):
            choices.append(i)
            if len(choices) == width:
                break
    if not choices:
        return dict(queries=queries, next=None, diverse=None)
    def distance(i):
        return np.sum((np.asarray(poses[i])[1:]-q[1:])**2)
    return dict(queries=queries, next=choices[0], diverse=max(choices,key=distance))


def features(row):
    candidates = row['candidates']
    q = np.asarray([c['q'] for c in candidates])
    delta = q - q[0]
    unit = delta / np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1.e-8)
    # Local joint changes, before/after angle change relative to neutral and
    # rotation of the last three joints. No task, arm, or absolute position.
    return np.column_stack([np.abs(delta), np.abs(unit),
                            np.cos(q[:,1:])-np.cos(q[0,1:]),
                            np.linalg.norm(delta[:,4:],axis=1),
                            np.linalg.norm(delta[:,1:4],axis=1)])


def fit(train, labels, *, seed=1614):
    mean = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0),.03)
    x = ((train-mean)/scale).clip(-4,4)
    w = np.random.default_rng(seed).normal(0.,1./np.sqrt(x.shape[1]),(x.shape[1],12))
    v = np.zeros(12)
    b = np.zeros(12)
    c = 0.
    # Balance successes and rejected poses inside each training fold only.
    weights = np.where(labels, .5/max(1,labels.sum()), .5/max(1,len(labels)-labels.sum()))
    for _ in range(160):
        h = np.tanh(x@w+b)
        err = weights*(expit(h@v+c)-labels)
        g = np.outer(err,v)*(1-h*h)
        w -= .12*(x.T@g+.01*w)
        b -= .12*g.sum(axis=0)
        v -= .12*(h.T@err+.01*v)
        c -= .12*err.sum()
    return mean,scale,w,b,v,c


def probabilities(train, labels, test, *, seed=1614):
    mean,scale,w,b,v,c=fit(train, labels, seed=seed)
    z=((test-mean)/scale).clip(-4,4)
    return expit(np.tanh(z@w+b)@v+c)


def evaluate(rows, outcomes, *, include_turn=True, seed=1614, log_orders=None):
    if len(rows)!=len(outcomes):
        raise ValueError('Incomplete candidate checks')
    cases = []
    for row,result in zip(rows,outcomes):
        if (row['task'],row['rank'])!=(result['task'],result['rank']):
            raise ValueError('Mismatched query results')
        ids = np.array([c['i'] for c in row['candidates']])
        hits = np.isin(ids,result['hits'])
        if hits.sum()!=len(result['hits']) or ids[0]!=-1:
            raise ValueError('Mismatched candidate IDs')
        x = features(row)
        if include_turn:
            # Require out-of-fold human scores when comparing this interaction.
            p = row['turn']['turn_score']
            x = np.column_stack([x, p*x[:,-2], p*x[:,-1], p*x[:,0]])
        cases.append((row,ids,hits,x))
    for task in sorted(set(row['task'] for row in rows)):
        held = [(row,ids,hits,x) for row,ids,hits,x in cases if row['task']==task]
        group = held[0][0]['group']
        training = [(x[ids>=24],hits[ids>=24]) for row,ids,hits,x in cases
                    if row['group']!=group and row['task']!=task and not hits[ids<24].any()]
        train,labels = (np.concatenate(arr) for arr in zip(*training))
        if len(set(labels))<2:
            raise ValueError('Need positive and negative training data')
        preds = probabilities(train,labels,np.concatenate([case[-1] for case in held]),seed=seed)
        offset = 0
        for row,ids,hits,x in held:
            score = preds[offset:offset+len(ids)]
            offset += len(ids)
            direct = np.arange(len(ids))
            wrist = np.array([c['wrist'] for c in row['candidates']])
            wrist[0] = np.inf
            # The first 24 small perturbations precede all wide candidates.
            learned = np.lexsort((-wrist, ids>=24)) if row['turn']['adjust_wrist'] else direct
            local = np.r_[direct[ids<24],direct[ids>=24][np.argsort(-score[ids>=24],kind='stable')]]
            orderings = dict(original=direct,wrist=learned,local=local)
            record = dict(task=task,rank=row['rank'],robot=row['robot'],tool=row['tool'],
                          candidates=len(ids),valid=int(hits.sum()),small=int(hits[ids<24].sum()))
            for name,order in orderings.items():
                assert np.array_equal(np.sort(order),direct)
                if log_orders is not None:
                    key = (task,row['rank'])
                    method = 'joint' if name=='local' and include_turn else name
                    log_orders.setdefault(key,{})[method] = ids[order].tolist()
                record[name] = int(np.argmax(hits[order]))+1 if hits.any() else len(order)
            yield record


def compare(rows, outcomes, *, seed=1614):
    baseline = list(evaluate(rows, outcomes, include_turn=False,seed=seed))
    guided = list(evaluate(rows, outcomes, include_turn=True,seed=seed))
    return [dict(a, joint=b['local']) for a,b in zip(baseline,guided,strict=True)]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('pool','outcomes','csv'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    results=compare(json.loads(args.pool.read_bytes()),
                    list(map(json.loads,args.outcomes.read_bytes().splitlines())))
    with args.csv.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
