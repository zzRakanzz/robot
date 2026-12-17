"""Compare the effect of local scores before deployment. No robot motion."""
from pathlib import Path
import json
import sys
import numpy as np
import glueplan
sys.path.insert(0, str(Path(glueplan.__file__).resolve().parent / "_training"))
from rail_adaptation import learn,rank


def score(y,x):
    pos,neg=x[y],x[~y]
    if not len(pos) or not len(neg):return None
    return float(((pos[:,None]>neg)+.5*(pos[:,None]==neg)).mean())


def experiment(folder):
    rows=json.loads((folder/'observations.json').read_bytes())
    samples=[v for v in rows if v['clear'] is not None]
    X=np.array([v['features']for v in samples])
    y=np.array([v['clear']for v in samples])
    tests=[]
    # Leave out every candidate of the held-out original task, not only
    # one owner. Otherwise the same point can occur in two subsets.
    for win in sorted(set(r['window'] for r in samples)):
        tasks={v['task'] for v in samples if v['window']==win}
        train=np.array([v['task'] not in tasks for v in samples])
        test=np.array([v['window']==win for v in samples])
        model=learn(X[train],y[train])
        if model is not None:
            pred=rank(model,X[test])
            tests.append(dict(window=win,training=int(train.sum()),held_out=int(test.sum()),
                positives=int(y[test].sum()),auc=score(y[test],pred),distance_auc=score(y[test],-abs(X[test,2]))))
    with np.load(folder/'weights.npz',allow_pickle=False) as net:
        z=rank({k[12:]:net[k]for k in net if k.startswith('allocation__')},X)
        np.testing.assert_allclose(z,[v['score'] for v in samples],atol=1.e-10)
    print(folder,tests)
    return tests


if __name__=='__main__':
    z=Path(sys.argv[1])
    v={f:experiment(z/f) for f in sys.argv[2:]}
    (z/'held_out.json').write_text(json.dumps(v,indent=1))
