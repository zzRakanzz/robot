"""Train an offline stop-site ranker on CAD proxies, disjoint evaluation by robot bank."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import argparse
import hashlib
import json

def read(files):
    arr=[]
    for path in sorted(files):
        with np.load(path,allow_pickle=False)as d:
            arr.append([d[key] for key in ('x','gaps','base','tasks')])
    return tuple(map(np.concatenate,zip(*arr)))
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Linear(12,24)
        self.mix=nn.Conv1d(24,24,3,padding=1)
        self.head=nn.Linear(24,1)
    def forward(self,x):
        state=torch.tanh(self.point(x))
        neigh=self.mix(state.transpose(1,2)).transpose(1,2)
        return self.head(torch.tanh(neigh+state)).squeeze(-1)

def metrics(scores,y):
    # Each row fixes the moving command history and varies the stopped pose.
    mixed=y.any(1)&~y.all(1)
    if not mixed.any():
        return dict(mixed=0,first_clear=0,first_three_clear=0,mean_trials=None,mean_order_accuracy=None)
    a=scores[mixed];z=y[mixed]
    order=np.argsort(a,axis=1,kind='stable')
    bad=np.take_along_axis(z,order,axis=1)
    first=np.argmax(~bad,axis=1)
    cmp=z[:,:,None]&~z[:,None,:]
    diff=a[:,:,None]-a[:,None,:]
    ok=cmp*((diff>0)+.5*(diff==0))
    return dict(mixed=int(mixed.sum()),first_clear=int((first==0).sum()),
                first_three_clear=int((first<3).sum()),mean_trials=float(np.mean(first+1)),
                mean_order_accuracy=float(np.mean(ok.sum((1,2))/cmp.sum((1,2)))))

def split(rows,indices):
    return tuple(x[indices] for x in rows)
def partitions(training, heldout):
    keys=sorted(set(training)-set(heldout))
    keep=set(keys[::5])
    valid=np.isin(training,list(keep))
    train=np.isin(training,list(set(keys)-keep))
    if not train.any() or not valid.any():
        raise ValueError('Require at least two distinct training tasks outside the held-out set')
    return train,valid


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--train',type=Path,nargs='+',required=True)
    cli.add_argument('--test',type=Path,nargs='+',required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--clearance-m',type=float,default=.007)
    args=cli.parse_args()
    if not np.isfinite(args.clearance_m) or args.clearance_m<=0:
        cli.error('Clearance must be finite and positive')
    root=args.output
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(62591)
    rear=read(args.train)
    front=read(args.test)
    train,valid=partitions(rear[3],front[3])
    x,g,_,tasks=split(rear,train)
    mu=np.mean(x,axis=(0,1,2));sd=np.maximum(.001,np.std(x,axis=(0,1,2)))
    def norm(x):return torch.from_numpy(np.clip((x-mu)/sd,-6,6))
    xt=norm(x);yt=torch.from_numpy(g<args.clearance_m).float()
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    bce=nn.BCEWithLogitsLoss()
    def predict(inputs):
        return model(inputs.flatten(0,1)).reshape(*inputs.shape[:3])
    for epoch in range(45):
        for batch in torch.randperm(len(x)).split(48):
            target=yt[batch]
            values=predict(xt[batch])
            logits=values.amax(2)
            labels=target.amax(2)
            active=(labels[:,:,None]>labels[:,None,:])
            diff=logits[:,None,:]-logits[:,:,None]
            rank=(torch.nn.functional.softplus(diff)*active).sum()/active.sum().clamp_min(1)
            loss=bce(values,target)+bce(logits,labels)+.5*rank
            opt.zero_grad();loss.backward();opt.step()
    state={k:v.detach().numpy()for k,v in model.state_dict().items()}
    np.savez_compressed(root/'wait_model.npz',mu=mu,sd=sd,**state)
    report={'train_groups':int(train.sum()),'fit_tasks':len(set(tasks)),'seed':62591,'epochs':45,'clearance_m':args.clearance_m,
            'splits':{name:[hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)]
                      for name,files in [('train',args.train),('test',args.test)]}}
    for name,(x,g,base,ids) in [('validation',split(rear,valid)),('test',front)]:
        with torch.no_grad():new=predict(norm(x)).amax(2).numpy()
        target=g.min(2)<args.clearance_m
        scores=dict(original=base,coarse_ball=-x[:,:,:,0].min(2),coarse_ellipsoid=-x[:,:,:,3].min(2),candidate=new)
        report[name]=dict(groups=len(x),distinct_tasks=len(set(ids)),unsafe=int(target.sum()),metrics={s:metrics(a,target)for s,a in scores.items()})
        print(name,report[name])
        np.savez_compressed(root/f'wait_pred_{name}.npz',tasks=ids,labels=target,**scores)
    (root/'wait_eval.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':main()

