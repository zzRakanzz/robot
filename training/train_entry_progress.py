"""Predict entry progress from pre-search geometry. No pass/fail authority."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def encode(f):
    q=np.asarray(f['joints'],float)
    delta=np.asarray(f['displacement'],float)
    length=np.linalg.norm(delta)
    if q.ndim!=1 or delta.shape!=(3,) or not np.isfinite(length):
        raise ValueError('Require a joint vector and finite Cartesian displacement')
    return np.r_[np.sin(q),np.cos(q),f['rail_fraction'],np.log1p(length),
                 delta/max(length,1e-9),f['tangent_cos'],f['log_ratio'],
                 f['tool_logit'],np.arcsinh(f['style_score'])].astype(np.float32)


def loss(prediction,target,pending):
    import torch
    # An interrupted trial has a known valid prefix but an unknown terminal progress.
    error=prediction-target
    return torch.where(pending,error.clamp_max(0),error).square().mean()


def scores(rows,values):
    pos=np.array([r['event']=='entry_complete' for r in rows])
    neg=np.array([r['event']=='geometry_guided_failure' for r in rows])
    def compare(a,b):
        d=a[:,None]-b[None,:]
        return float(((d>0)+.5*(d==0)).mean()) if d.size else None
    paired=[]
    for key in sorted({(x['task'],x['robot']) for x in rows}):
        m=np.array([(r['task'],r['robot'])==key for r in rows])
        v=compare(values[m&pos],values[m&neg])
        if v is not None:paired.append(v)
    return dict(auc=compare(values[pos],values[neg]),paired_groups=len(paired),
                within_arm_task=float(np.mean(paired)) if paired else None)


def run(path,output):
    import torch
    from torch import nn
    rows=[json.loads(l) for l in path.read_text('utf8').splitlines()]
    groups={}
    for r in rows:
        if groups.setdefault(r['group'],r['split'])!=r['split']:raise ValueError('Leaked group')
        if r['event'] not in ('search_pending','geometry_guided_failure','entry_complete'):raise ValueError('Unknown event')
        if not 0<=r['fraction']<=1:raise ValueError('Invalid fraction')
    rows=[r for r in rows if r['split'] in ('train','validation','evaluation')]
    X=np.stack([encode(r['features']) for r in rows])
    mask=np.array([r['split']=='train' for r in rows])
    mean=X[mask].mean(0);scale=X[mask].std(0).clip(.05)
    x=torch.tensor((X-mean)/scale)
    y=torch.tensor([float(r['fraction']) for r in rows])
    pending=torch.tensor([r['event']=='search_pending' for r in rows])
    torch.manual_seed(797);torch.set_num_threads(1)
    model=nn.Sequential(nn.Linear(X.shape[1],8),nn.Tanh(),nn.Linear(8,1),nn.Sigmoid())
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    for _ in range(100):
        opt.zero_grad()
        objective=loss(model(x[mask]).flatten(),y[mask],pending[mask])
        objective.backward()
        opt.step()
    arrays={k:v.detach().numpy() for k,v in model.state_dict().items()}
    pred=model(x).detach().numpy().ravel()
    output.mkdir(exist_ok=False)
    np.savez(output/'entry.npz',mean=mean,scale=scale,**arrays)
    report=dict(data_sha256=sha256(path.read_bytes()).hexdigest(),seed=797,epochs=100,
                target='entry fraction only',deployed=False,splits={})
    for split in ('train','validation','evaluation'):
        ix=[i for i,r in enumerate(rows) if r['split']==split]
        sub=[rows[i] for i in ix]
        energy=np.array([r['features']['tool_logit']+r['features']['style_score'] for r in sub])
        distance=np.array([-np.linalg.norm(r['features']['displacement']) for r in sub])
        report['splits'][split]=dict(counts=Counter(r['event'] for r in sub),
            tasks=len({r['task'] for r in sub}),style=scores(sub,energy),
            distance=scores(sub,distance),net=scores(sub,pred[ix]))
    (output/'report.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report['splits']['evaluation'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.dataset,args.output)
