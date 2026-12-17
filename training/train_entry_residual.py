"""Rank entry anchors with a bounded correction to log distance. Offline experiment."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
import numpy as np
import torch
from torch import nn
from train_entry_progress import encode, loss, scores

def run(path,output):
    raw=path.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    groups={}; tasks={}
    for r in rows:
        for field,table in [('group',groups),('task',tasks)]:
            if table.setdefault(r[field],r['split'])!=r['split']:
                raise ValueError('split overlap')
    rows=[r for r in rows if r['split'] in ('train','validation','evaluation')]
    train=np.array([r['split']=='train' for r in rows])
    x=np.stack([encode(r['features']) for r in rows])
    # Exclude raw length from the correction; use the distance prior explicitly.
    x=np.delete(x,x.shape[1]-8,axis=1)
    mean=x[train].mean(0); scale=x[train].std(0).clip(.05)
    x=torch.tensor((x-mean)/scale)
    dist=np.array([np.linalg.norm(r['features']['displacement']) for r in rows])
    events=np.array([r['event'] for r in rows])
    if not set(events)<={'entry_complete','search_pending','geometry_guided_failure'}:
        raise ValueError('unknown event')
    observed=train & (events!='search_pending')
    center=np.median(dist[observed])
    prior=torch.tensor(np.log((center+.0015)/(dist+.0015)),dtype=torch.float32)
    torch.manual_seed(797); torch.set_num_threads(1)
    net=nn.Sequential(nn.Linear(x.shape[1],8),nn.Tanh(),nn.Linear(8,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01)
    fraction=torch.tensor([float(r['fraction']) for r in rows])
    success=torch.tensor(events=='entry_complete',dtype=torch.float32)
    pending=torch.tensor(events=='search_pending')
    for _ in range(100):
        z=net(x[train])
        delta=np.log(2)*z[:,0].tanh()
        known=~pending[train]
        objective=nn.functional.binary_cross_entropy_with_logits(
            (prior[train]+delta)[known],success[train][known])
        objective=objective+loss(z[:,1].sigmoid(),fraction[train],pending[train])
        opt.zero_grad();objective.backward();opt.step()
    with torch.no_grad():
        pred=(prior+np.log(2)*net(x)[:,0].tanh()).numpy()
    output.mkdir(exist_ok=False)
    np.savez(output/'residual.npz',center=center,mean=mean,scale=scale,
             **{k:v.detach().numpy() for k,v in net.state_dict().items()})
    report=dict(data_sha256=sha256(raw).hexdigest(),seed=797,epochs=100,
                center_m=center,deployed=False,target='entry only',splits={})
    for s in ('train','validation','evaluation'):
        ix=[i for i,r in enumerate(rows) if r['split']==s]
        sub=[rows[i]for i in ix]
        report['splits'][s]=dict(tasks=len({r['task']for r in sub}),n=len(ix),
            distance=scores(sub,-dist[ix]),residual=scores(sub,pred[ix]))
    (output/'report.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report['splits'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.dataset,args.output)
