"""Train a position-specific reorientation prior using whole-route split metadata."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize
from glueplan.human_turn import edge_features, scores


def samples(station,demonstrations,*,with_index=False):
    raw=station.read_bytes()
    h=sha256(raw).hexdigest()
    curves={s['segment_id']:s['nodes'] for s in json.loads(raw)['segments']}
    groups={}
    seen=set()
    for line in demonstrations.read_bytes().splitlines():
        demo=json.loads(line)
        fold=demo['split']
        if fold not in ('train','validation','evaluation'):continue
        if demo['provenance']['source_station']['sha256']!=h:
            raise ValueError('Demonstration and source files do not match')
        k=demo['audit']['task_id']
        if k in seen or groups.setdefault(demo['group_id'],fold)!=fold:
            raise ValueError('Duplicate demonstration or overlapping folds')
        seen.add(k)
        nodes=curves[k]
        x=edge_features([n['xyz_m'] for n in nodes])
        for j,(a,b) in enumerate(zip(nodes,nodes[1:])):
            if not a.get('tool_symbol') or a['tool_symbol']!=b.get('tool_symbol'):continue
            if not a.get('wobj_symbol') or a['wobj_symbol']!=b.get('wobj_symbol'):continue
            q=np.array([a['orientation_wxyz'],b['orientation_wxyz']],float)
            norm=np.linalg.norm(q,axis=1)
            if not np.all(np.isfinite(norm)&(norm>0)):continue
            radians=2*np.arccos(np.clip(abs(q[0]@q[1])/np.prod(norm),0.,1.))
            row=fold,k,x[j],float(radians>=np.deg2rad(5.))
            yield (*row,j) if with_index else row


def length_prior(x,y):
    def risk(b):
        z=b[0]+b[1]*x[:,0]
        return (np.logaddexp(0,z)-y*z).mean()+.0015*b[1]**2
    return minimize(risk,np.zeros(2)).x


def fit(x,y,vx,vy,*,residual=False):
    mean=x.mean(0);scale=x.std(0).clip(.05)
    z=(x-mean)/scale
    rng=np.random.default_rng(1149)
    w=rng.normal(0,.25,(x.shape[1],8));b=np.zeros(8)
    v=np.zeros(8) if residual else rng.normal(0,.25,8)
    c=np.zeros(())
    prior=length_prior(x,y) if residual else np.zeros(2)
    offset=prior[0]+prior[1]*x[:,0]
    params=[w,b,v,c]
    best=np.inf
    for epoch in range(801):
        if epoch%10==0 and (residual or epoch):
            now=dict(mean=mean,scale=scale,w=w,b=b,v=v,c=c)
            if residual:now['prior']=prior
            loss=np.mean((predict(vx,now)-vy)**2)
            if loss<best:
                best=loss
                selected=dict(epoch=epoch,**{k:t.copy() for k,t in now.items()})
        if epoch==800:break
        act=np.tanh(z@w+b)
        err=(expit(offset+act@v+c)-y)/len(y)
        dz=np.outer(err,v)*(1-act**2)
        grads=[z.T@dz+.003*w,dz.sum(0),act.T@err+.003*v,err.sum()]
        for p,g in zip(params[:3] if residual else params,grads):p-=.15*g
    return selected


def predict(x,model):
    if 'prior' not in model:return scores(x,model)
    z=(x-model['mean'])/model['scale']
    a,b=model['prior']
    return expit(a+b*x[:,0]+np.tanh(z@model['w']+model['b'])@model['v'])


def metrics(y,s,ids):
    n=y.sum()
    hit=[]
    for group in sorted(set(ids)):
        mask=ids==group
        if len(set(y[mask]))==2:hit.append(y[mask][np.argmax(s[mask])])
    return dict(auc=float((rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))),
                brier=float(np.mean((s-y)**2)),mixed_routes=len(hit),top1_correct=int(sum(hit)))


def train(station,demonstrations,destination):
    rows=list(samples(station,demonstrations))
    def data(split):
        ids,x,y=zip(*[(i,a,b) for f,i,a,b in rows if f==split])
        return np.array(x),np.array(y),np.array(ids)
    x,y,_=data('train')
    model=fit(x,y,*data('validation')[:2])
    # Length-only logistic baseline with the same training routes.
    coef=length_prior(x,y)
    destination.mkdir(parents=True,exist_ok=True)
    np.savez(destination/'human_turn.npz',**model)
    report=dict(epoch=model['epoch'],threshold_deg=5,seed=1149,
                source_sha256=sha256(station.read_bytes()).hexdigest(),
                split_sha256=sha256(demonstrations.read_bytes()).hexdigest())
    for fold in ['train','validation','evaluation']:
        a,b,ids=data(fold)
        report[fold]=dict(routes=len(set(ids)),edges=len(b),positives=int(b.sum()),
                          neural=metrics(b,scores(a,model),ids),length=metrics(b,expit(coef[0]+coef[1]*a[:,0]),ids))
    (destination/'turn_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['station','demonstrations','destination']:parser.add_argument(name,type=Path)
    print(json.dumps(train(**vars(parser.parse_args())),indent=2))
