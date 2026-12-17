"""Offline counterfactual timing ranker. Use one disjoint arm pair for evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/glueplan/_engine/workspace/abb_planner_release/backend'))
from sdk_wait_policy import local_features,sections,predict


def fit_cutoff(scores,truth):
    """F1 threshold from training actions only. Equal scores remain grouped."""
    order=np.argsort(-scores,kind='stable')
    n=np.arange(1,len(order)+1)
    tp=np.cumsum(truth[order])
    boundary=np.r_[np.diff(scores[order])!=0,True]
    return float(scores[order[np.argmax(np.where(boundary,2*tp/(n+tp[-1]),-1))]])


def prepare(home):
    data=np.load(home/'actions.npz',allow_pickle=False)
    witnesses=json.loads((home/'witnesses.json').read_text(encoding='utf8'))
    keys=data['keys']
    targets=data['y']
    moves=data['deltas']
    transforms=data['transforms']
    features=np.empty((*targets.shape,9))
    names=set(n for a in witnesses for n in a['parts'])
    spheres={n:sections(data[n]) for n in names}
    pairs=np.asarray([witnesses[i]['parts'][::-1 if flip else 1] for i,flip,k in keys])
    for a,b in np.unique(pairs,axis=0):
        selection=np.flatnonzero((pairs==[a,b]).all(axis=1))
        for pos in range(0,len(selection),256):
            sub=selection[pos:pos+256]
            features[sub]=local_features(transforms[sub],spheres[a],spheres[b])
    return witnesses,keys,moves,features,targets,data['offsets']


def evaluate(order,truth,moves):
    usable=np.any(truth,axis=1)
    ordered=np.take_along_axis(truth,order,axis=1)
    rank=np.where(usable,ordered.argmax(axis=1)+1,len(moves))
    success=order[np.arange(len(order)),rank-1][usable]
    return dict(groups=len(truth),solvable=int(usable.sum()),first_clear=int(ordered[:,0].sum()),
        first_three=int(ordered[:,:3].any(axis=1).sum()),tried_to_clear_or_exhaust=int(rank.sum()),
        tried_solvable=int(rank[usable].sum()),mean_shift_s=float(np.abs(moves[success]).mean()))


def fit(home,held,exclude,output=None):
    output=output or home
    output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(407)
    witnesses,keys,moves,x,y,offsets=prepare(home)
    assert set(np.unique(y))=={0,1}
    test=np.array([bool({a['a'],a['b']}&held) for a in witnesses])
    train=np.array([not bool({a['task1'],a['task2']}&exclude) for a in witnesses]) & ~test
    def labels(flag,key1,key2):
        return {w[k] for w,ok in zip(witnesses,flag) if ok for k in (key1,key2)}
    for ks in [('a','b'),('task1','task2')]:
        assert labels(train,*ks).isdisjoint(labels(test,*ks))
    tr,te=train[keys[:,0]],test[keys[:,0]]
    assert tr.any() and te.any()
    mu=x[tr].mean(axis=(0,1));sd=x[tr].std(axis=(0,1)).clip(.01)
    observations=torch.tensor(((x-mu)/sd).clip(-5,5),dtype=torch.float32).transpose(1,2)
    ytrain=torch.tensor(y[tr],dtype=torch.float32)
    truth=ytrain.amin(dim=1)
    inputs=observations[torch.from_numpy(tr)]
    network=nn.Sequential(nn.Conv1d(9,24,1),nn.ReLU(),nn.Conv1d(24,16,3,padding=1),
                          nn.ReLU(),nn.Conv1d(16,1,1))
    opt=torch.optim.AdamW(network.parameters(),lr=.003,weight_decay=.002)
    loss_sample=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.]))
    loss_action=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.]))
    for _ in range(28):
        for block in torch.randperm(len(truth)).split(192):
            z=network(inputs[block])[:,0,:]
            worst=-torch.logsumexp(-z,dim=-1)
            loss=loss_sample(z,ytrain[block])+loss_action(worst,truth[block])
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        logits=network(observations)[:,0,:]
        score=-torch.logsumexp(-logits,dim=-1).numpy()
    weights={f'{n}_{k}':v.detach().numpy() for n,m in enumerate(network)
             for k,v in m.named_parameters()}
    cutoff=fit_cutoff(score[tr],y[tr].min(1))
    artifact=dict(mu=mu,scale=sd,offsets=offsets,cutoff=cutoff,**weights)
    np.testing.assert_allclose(score,predict(artifact,x),atol=1.e-4)
    np.savez_compressed(output/'shift_priority.npz',**artifact)
    report=dict(held_arms=sorted(held),excluded_training_labels=sorted(exclude),
                train_cases=int(train.sum()),test_cases=int(test.sum()),
                train_actions=int(tr.sum()),test_actions=int(te.sum()),all_actions=len(y),
                samples_per_action=len(offsets),test_task_labels=sorted(labels(test,'task1','task2')),
                criteria='Every one of seven relative CAD samples clear; ranking only',
                seed=407,epochs=28,cutoff=cutoff)
    width=len(moves)
    assert np.all(keys.reshape(-1,width,3)[:,:,2]==np.arange(width)[None,:])
    candidate_shift=moves[keys[:,2]]
    predictors={'smallest_shift':-np.abs(candidate_shift),'largest_shift':np.abs(candidate_shift),
                'sphere_center':x[:,len(offsets)//2,0], 'sphere_window':x[:,:,0].min(axis=1),
                'temporal_network':score}
    for name,mask in [('fit',tr),('held_out',te)]:
        actual=y[mask].min(axis=-1).reshape(-1,width).astype(bool)
        results={}
        for method,values in predictors.items():
            order=np.argsort(-values[mask].reshape(-1,width),axis=1,kind='stable')
            results[method]=evaluate(order,actual,moves)
        report[name]=results
    np.savez_compressed(output/'ranking_scores.npz',test=te,train=tr,**predictors)
    (output/'network_comparison.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(report['train_cases'],report['test_cases'],report['held_out'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('home',type=Path)
    parser.add_argument('--hold-out',nargs='+',required=True)
    parser.add_argument('--exclude-train',nargs='*',default=[])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    fit(args.home,set(args.hold_out),set(args.exclude_train),args.output)
