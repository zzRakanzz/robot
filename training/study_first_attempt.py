"""Leave one body region out. Auxiliary teacher labels are fit on training routes only."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
from scipy.stats import rankdata

def folds(rows, regions=5, buffer_m=.05):
    left=np.array([r['xmin'] for r in rows])
    right=np.array([r['xmax'] for r in rows])
    family=np.array([r['family'] for r in rows])
    center=(left+right)/2
    cuts=np.quantile(center,np.arange(1,regions)/regions)
    group=np.searchsorted(cuts,center)
    for i in range(regions):
        test=np.where(group==i)[0]
        if not len(test):raise ValueError('Insufficient distinct regions')
        near=((right[:,None]+buffer_m>=left[test]) & (left[:,None]-buffer_m<=right[test])).any(1)
        train=np.where(~near & ~np.isin(family,family[test]))[0]
        if not len(train):raise ValueError('No training area after spatial exclusion')
        yield train,test

def predict(train,test, *, nozzle,turn,seed,shuffle=False,n_tools=3):
    x=np.array([r['x'] for r in train])
    y=np.array([r['y'] for r in train],float)
    if turn:
        z=np.array([r['turn'] for r in train],float)
    if nozzle:
        vocab,cls=np.unique([r['nozzle'] for r in train],return_inverse=True)
        if len(vocab)>n_tools:raise ValueError('Check station outlet inventory')
        label=np.eye(n_tools)[cls]
    if shuffle:
        order=np.random.default_rng(10000+seed).permutation(len(train))
        if nozzle:label=label[order]
        if turn:z=z[order]
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-8]=1.
    x=(x-mu)/sd
    query=(np.asarray(test)-mu)/sd
    rng=np.random.default_rng(seed)
    w=rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],16))
    b=np.zeros(16)
    # Keep the same main-head initialization across all ablations.
    v=rng.normal(0,.25,(16,2+n_tools))
    c=np.zeros(v.shape[1])
    for _ in range(200):
        h=np.tanh(x@w+b)
        s=h@v+c
        grad=np.zeros_like(s)
        grad[:,0]=expit(s[:,0])-y
        if turn:grad[:,1]=.5*(expit(s[:,1])-z)
        if nozzle:grad[:,2:]=.5*(softmax(s[:,2:],axis=1)-label)
        grad/=len(train)
        hidden=(grad@v.T)*(1-h*h)
        w-=.08*(x.T@hidden+.01*w)
        b-=.08*hidden.sum(0)
        v-=.08*(h.T@grad+.01*v)
        c-=.08*grad.sum(0)
    return expit(np.tanh(query@w+b)@v[:,0]+c[0])

def metrics(y,s):
    y=np.asarray(y,int)
    s=np.asarray(s,float)
    pos=int(y.sum())
    pairs=pos*(len(y)-pos)
    auc=(rankdata(s)[y==1].sum()-pos*(pos+1)/2)/pairs if pairs else None
    k=int(np.ceil(len(y)/4))
    cut=np.sort(s)[-k]
    tied=(s==cut)
    hits=y[s>cut].sum()+(k-np.sum(s>cut))*y[tied].mean()
    return dict(n=len(y),blocked=pos,auc=auc,brier=float(np.mean((s-y)**2)),budget=k,hits=float(hits))

def evaluate(rows):
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Repeated route')
    modes={'geometry':(False,False,False),'tool':(True,False,False),
           'turn':(False,True,False),'both':(True,True,False),'shuffled':(True,True,True)}
    records=[]
    stats=[]
    for k,(train,test) in enumerate(folds(rows)):
        sub=[rows[j] for j in train]
        active=[(j,f) for j in test for f in ('nominal','short') if f=='nominal' or rows[j]['ys'] is not None]
        query=[rows[j]['x' if f=='nominal' else 'xs'] for j,f in active]
        preds={name:np.mean([predict(sub,query,nozzle=u,turn=t,seed=seed,shuffle=s)
                         for seed in range(5)],axis=0) for name,(u,t,s) in modes.items()}
        stats.append(dict(fold=k+1,train=len(train),test=len(test),positives=sum(r['y']for r in sub)))
        for n,(j,f) in enumerate(active):
            r=rows[j]
            records.append(dict(task=r['id'],fold=k+1,condition=f,first_unresolved=r['y' if f=='nominal' else 'ys'],
                             **{name:float(v[n]) for name,v in preds.items()}))
    out={'folds':stats,'conditions':{}}
    for condition in ('nominal','short'):
        rec=[r for r in records if r['condition']==condition]
        y=[r['first_unresolved']for r in rec]
        res={name:metrics(y,[r[name]for r in rec])for name in modes}
        for name in modes:
            groups=[]
            for k in range(1,len(stats)+1):
                ss=[r for r in rec if r['fold']==k]
                if ss:groups.append(metrics([r['first_unresolved']for r in ss],[r[name]for r in ss]))
            values=[v['auc']for v in groups if v['auc'] is not None]
            res[name].update(fold_auc=[v['auc']for v in groups],macro_auc=float(np.mean(values))if values else None)
        out['conditions'][condition]=res
    return out,records

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    out,records=evaluate(json.loads(a.data.read_bytes()))
    a.output.mkdir(exist_ok=True,parents=True)
    (a.output/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
    with (a.output/'scores.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
