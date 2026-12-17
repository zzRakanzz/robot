"""Refit after excluding each evaluation region and a 100 mm longitudinal buffer."""
import argparse,json
from pathlib import Path
import numpy as np
from train_human_turn import samples,fit,predict,metrics,length_prior,expit


def evaluate(station,demonstrations,*,residual=False):
    rows=list(samples(station,demonstrations))
    raw=json.loads(station.read_bytes())
    extent={r['segment_id']:np.array([p['xyz_m'][0] for p in r['nodes']]) for r in raw['segments']}
    bounds=np.asarray(json.loads(demonstrations.read_bytes().splitlines()[0])['features']['vehicle_bbox_m'])
    edges=np.linspace(*bounds[:,0],4)
    result=[]
    combined=[]
    for j in [None,0,1,2]:
        test={k for f,k,*_ in rows if f=='evaluation' and
              (j is None or np.searchsorted(edges[1:-1],extent[k].mean())==j)}
        if not test:continue
        if j is not None:
            lo=min(edges[j],*(extent[k].min() for k in test))-.1
            hi=max(edges[j+1],*(extent[k].max() for k in test))+.1
        def keep(k):return j is None or extent[k].max()<lo or extent[k].min()>hi
        def data(split):
            selected=[(k,x,y) for f,k,x,y in rows if f==split and (k in test if f=='evaluation' else keep(k))]
            if not selected:raise ValueError('Empty regional split')
            ids,x,y=zip(*selected)
            return np.array(x),np.array(y),np.array(ids)
        x,y,ids=data('train')
        a,b,v=data('validation')
        model=fit(x,y,a,b,residual=residual)
        z,t,group=data('evaluation')
        prob=predict(z,model)
        c,d=length_prior(x,y)
        prior=expit(c+d*z[:,0])
        row=dict(train=len(set(ids)),validation=len(set(v)),epoch=model['epoch'],
                 evaluation=len(test),edges=len(t),positives=int(t.sum()),neural=metrics(t,prob,group),
                 length=metrics(t,prior,group),changed_decisions=int(((prior>=.5)!=(prob>=.5)).sum()))
        if j is None:
            whole=row
            continue
        combined.append((t,prob,group,prior))
        result.append(dict(row,region=j,excluded_x_m=[float(lo),float(hi)]))
    truth,pred,ids,prior=[np.concatenate(x) for x in zip(*combined)]
    return dict(residual=residual,holdout=whole,regions=result,pooled=metrics(truth,pred,ids),
                pooled_length=metrics(truth,prior,ids))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('station',type=Path)
    ap.add_argument('demonstrations',type=Path)
    ap.add_argument('--residual',action='store_true',help='Study a frozen length prior with a neural correction')
    print(json.dumps(evaluate(**vars(ap.parse_args())),indent=2))
