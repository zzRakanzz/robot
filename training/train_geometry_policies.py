"""Train the deployed human-strategy or contact-action architecture on JSONL.

Only numeric inputs are needed. This entry never imports CAD, starts planning,
or replaces a deployed checkpoint. Whole-route/action-family splits are input.
"""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import argparse,json,math,random,sys
import numpy as np
import torch
from torch import nn
import glueplan

BACKEND=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(BACKEND))
from feedback_ranker import FeedbackRanker,encode_action,FEATURE_VERSION as CONTACT_FEATURE
from tool_preference_ranker import encode_row,preference_indices,FEATURE_VERSION as HUMAN_FEATURE,TIP_SCALE_M
from tool_direction_ranker import ToolDirectionRanker,ARCHITECTURE,LABEL_VERSION,LOG_RATIO_SCALE


class HumanStrategyNetwork(nn.Module):
    """The same 7,941-parameter H32 curve/tool five-output network."""
    def __init__(self,hidden=32):
        super().__init__();self.hidden=hidden
        self.curve_encoder=nn.Linear(7,hidden);self.tool_encoder=nn.Linear(6,hidden)
        self.query,self.key,self.value=(nn.Linear(hidden,hidden)for _ in range(3))
        self.head=nn.Sequential(nn.Linear(4*hidden,hidden),nn.Tanh(),nn.Linear(hidden,5))
    def forward(self,values):
        curve,tools=values;c=torch.tanh(self.curve_encoder(curve));t=torch.tanh(self.tool_encoder(tools))
        attention=torch.softmax(self.query(t)@self.key(c).T/math.sqrt(self.hidden),-1)
        context=attention@self.value(c);pooled=torch.cat((c.mean(0),c.max(0).values))
        return self.head(torch.cat((t,context,pooled[None,:].expand(len(t),-1)),-1))


def mlp(size,hidden,out):return nn.Sequential(nn.Linear(size,hidden),nn.Tanh(),nn.Linear(hidden,out))


class ContactActionNetwork(nn.Module):
    """The deployed 30,305-parameter two-round axis/contact graph."""
    def __init__(self,hidden=32,rounds=2):
        super().__init__();self.hidden=hidden;self.rounds=rounds
        self.axis_encoder=nn.Linear(8,hidden);self.constraint_encoder=nn.Linear(5,hidden);self.edge_encoder=nn.Linear(3,hidden)
        self.to_axis=nn.ModuleList(mlp(2*hidden,hidden,hidden)for _ in range(rounds))
        self.to_constraint=nn.ModuleList(mlp(2*hidden,hidden,hidden)for _ in range(rounds))
        self.axis_update=nn.ModuleList(nn.Linear(2*hidden,hidden)for _ in range(rounds))
        self.constraint_update=nn.ModuleList(nn.Linear(2*hidden,hidden)for _ in range(rounds))
        self.head=mlp(4*hidden+8,64,1)
    def forward(self,values):
        axes,constraints,edges,context=values
        a=torch.tanh(self.axis_encoder(axes));c=torch.tanh(self.constraint_encoder(constraints));e=torch.tanh(self.edge_encoder(edges))
        m,n=len(c),len(a)
        for i in range(self.rounds):
            incoming=(self.to_axis[i](torch.cat((c[:,None,:].expand(m,n,self.hidden),e),-1)).mean(0)
                if m else torch.zeros_like(a))
            a=torch.tanh(a+self.axis_update[i](torch.cat((a,incoming),-1)))
            if m:
                message=self.to_constraint[i](torch.cat((a[None,:,:].expand(m,n,self.hidden),e),-1))
                c=torch.tanh(c+self.constraint_update[i](torch.cat((c,message.mean(1)),-1)))
        pooled_c=torch.cat((c.mean(0),c.max(0).values))if m else a.new_zeros(2*self.hidden)
        return self.head(torch.cat((a.mean(0),a.max(0).values,pooled_c,context)))


def read_metadata(path):
    rows=[];groups={};counts={}
    for number,line in enumerate(Path(path).read_text('utf-8-sig').splitlines(),1):
        if not line.strip():continue
        row=json.loads(line);split=row['split'];group=row['group_id']
        if split not in('train','validation','evaluation','excluded','purged_neighbor'):raise ValueError('Unknown fixed split at line '+str(number))
        if not isinstance(group,str)or not group:raise ValueError('A whole-route/action-family group is required')
        if group in groups and groups[group]!=split:raise ValueError('A family crosses fixed split boundaries: '+group)
        groups[group]=split;counts[split]=counts.get(split,0)+1;rows.append(row)
    return rows,dict(row_counts=counts,group_counts={s:sum(v==s for v in groups.values())for s in counts})


def encode_labeled(row,policy):
    if policy=='contact_action':
        value=row['labels'].get('edge_valid')
        if value is None:return None
        if type(value)is not bool:raise ValueError('edge_valid must be an observed boolean or null')
        encoded=encode_action(**row['features'])
        return dict(raw=row,tensors=tuple(torch.from_numpy(x)for x in encoded),target=float(value))
    encoded=encode_row(row);chosen=preference_indices(row,len(encoded[1]))
    if chosen is None:return None
    if row.get('direction_label_version')!=LABEL_VERSION:raise ValueError('Relative endpoint label definition required')
    target=np.zeros(4,np.float32);mask=np.zeros(4,bool)
    if len(chosen)==1:
        for phase,offset in(('approach',0),('retreat',2)):
            label=row['direction_labels'][phase]
            if label.get('label_mask')is not True:continue
            cosine=float(label['label']['cos_to_curve_tangent']);ratio=float(label['label']['log_length_ratio'])
            if not -1<=cosine<=1 or not np.isfinite(ratio):raise ValueError('Invalid relative endpoint label')
            target[offset:offset+2]=(cosine,ratio/LOG_RATIO_SCALE);mask[offset:offset+2]=True
    return dict(raw=row,tensors=tuple(torch.from_numpy(x)for x in encoded),chosen=chosen,
        direction_targets=torch.from_numpy(target),direction_mask=torch.from_numpy(mask))


def balance_tools(train):
    """Equal mass for each demonstrated physical outlet, independent of array order."""
    from collections import Counter
    def keys(row):
        return [tuple(row['tensors'][1][i].tolist()) for i in row['chosen']]
    counts=Counter()
    for row in train:
        for key in keys(row):counts[key]+=1/len(row['chosen'])
    for row in train:
        row['weight']=sum(len(train)/(len(counts)*counts[k]) for k in keys(row))/len(row['chosen'])


def human_batch_loss(outputs,rows):
    preferences=[];predictions=[];targets=[]
    for raw,row in zip(outputs,rows):
        selected=torch.tensor(row['chosen'],dtype=torch.long)
        preferences.append(row.get('weight',1.)*(torch.logsumexp(raw[:,0],0)-torch.logsumexp(raw[selected,0],0)))
        mask=row['direction_mask']
        if mask.any():
            out=raw[row['chosen'][0]]
            direction=torch.stack((torch.tanh(out[1]),out[2],torch.tanh(out[3]),out[4]))
            predictions.append(direction[mask]);targets.append(row['direction_targets'][mask])
    direction=(torch.nn.functional.smooth_l1_loss(torch.cat(predictions),torch.cat(targets),beta=.5)
        if predictions else outputs[0][:,1:].sum()*0.)
    return torch.stack(preferences).mean()+.5*direction


def export_model(model,path,policy,dataset_sha,shift=0.):
    weights={k:v.detach().cpu().numpy()for k,v in model.state_dict().items()}
    if policy=='human_strategy':
        weights.update(feature_version=np.asarray(HUMAN_FEATURE),architecture=np.asarray(ARCHITECTURE),
            label_version=np.asarray(LABEL_VERSION),hidden=np.asarray(model.hidden),tip_scale_m=np.asarray(TIP_SCALE_M),
            log_ratio_decode_scale=np.asarray(LOG_RATIO_SCALE),training_dataset_sha256=np.asarray(dataset_sha))
    else:weights.update(feature_version=np.asarray(CONTACT_FEATURE),hidden=np.asarray(model.hidden),
        rounds=np.asarray(model.rounds),class_logit_shift=np.asarray(shift))
    np.savez_compressed(path,**weights)


def measure(model,rows,policy,shift):
    encoded=[item for row in rows if(item:=encode_labeled(row,policy))is not None]
    report=dict(rows=len(rows),labeled_rows=len(encoded),physical_feasibility_evaluated=False)
    if not encoded:return report
    with torch.no_grad():outputs=[model(r['tensors']).numpy()for r in encoded]
    if policy=='human_strategy':
        report['demonstrated_set_top_one_accuracy']=float(np.mean([int(np.argmax(v[:,0]))in r['chosen']for r,v in zip(encoded,outputs)]))
        errors=[[]for _ in range(4)]
        for row,raw in zip(encoded,outputs):
            if len(row['chosen'])!=1:continue
            v=raw[row['chosen'][0]];decoded=np.asarray([np.tanh(v[1]),v[2],np.tanh(v[3]),v[4]])
            difference=np.abs(decoded-row['direction_targets'].numpy())*np.asarray([1.,LOG_RATIO_SCALE,1.,LOG_RATIO_SCALE])
            for i in range(4):
                if row['direction_mask'][i]:errors[i].append(float(difference[i]))
        report['relative_direction_MAE']={key:(float(np.mean(e))if e else None)for key,e in zip(
            ('approach_cos','approach_log_ratio','retreat_cos','retreat_log_ratio'),errors)}
    else:
        p=np.asarray([1/(1+np.exp(-np.clip(float(v[0])-shift,-40,40)))for v in outputs]);y=np.asarray([r['target']for r in encoded])
        report.update(brier=float(np.mean((p-y)**2)),log_loss=float(np.mean(-y*np.log(np.clip(p,1e-7,1))-(1-y)*np.log(np.clip(1-p,1e-7,1)))))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--balance-tools',action='store_true')
    parser.add_argument('--policy',required=True,choices=('human_strategy','contact_action'))
    parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int);parser.add_argument('--seed',type=int)
    args=parser.parse_args();policy=args.policy
    epochs=args.epochs if args.epochs is not None else(60 if policy=='human_strategy'else 40)
    seed=args.seed if args.seed is not None else(20261204 if policy=='human_strategy'else 20261203)
    if epochs<1:parser.error('A positive number of epochs is required')
    rows,audit=read_metadata(args.dataset)
    train=[item for row in rows if row['split']=='train'and(item:=encode_labeled(row,policy))is not None]
    if not train:raise ValueError('No observed training labels')
    if args.balance_tools:
        if policy!='human_strategy':parser.error('--balance-tools requires human_strategy')
        balance_tools(train)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    model=HumanStrategyNetwork()if policy=='human_strategy'else ContactActionNetwork()
    shift=0.;weight=None
    if policy=='contact_action':
        positive=sum(r['target']for r in train)
        if not 0<positive<len(train):raise ValueError('Both actual clear and failed training edges are required')
        weight=torch.tensor((len(train)-positive)/positive);shift=float(torch.log(weight))
    args.output.mkdir(parents=True,exist_ok=False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);rng=random.Random(seed);curve=[];begun=perf_counter()
    for epoch in range(epochs):
        order=list(range(len(train)));rng.shuffle(order);total=0.
        for left in range(0,len(order),16):
            batch=[train[i]for i in order[left:left+16]];outputs=[model(row['tensors'])for row in batch]
            loss=(human_batch_loss(outputs,batch)if policy=='human_strategy'else torch.stack([
                torch.nn.functional.binary_cross_entropy_with_logits(output[0],output.new_tensor(row['target']),pos_weight=weight)
                for row,output in zip(batch,outputs)]).mean())
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.detach())*len(batch)
        curve.append(dict(epoch=epoch+1,training_loss=total/len(train)))
    dataset_sha=sha256(args.dataset.read_bytes()).hexdigest();target=args.output/('tool_direction_ranker.npz'if policy=='human_strategy'else'air_feedback_ranker.npz')
    export_model(model,target,policy,dataset_sha,shift)
    model.eval();inference=ToolDirectionRanker(target)if policy=='human_strategy'else FeedbackRanker(target);errors=[]
    with torch.no_grad():
        for row in train[:32]:
            expected=model(row['tensors']).numpy()
            if policy=='human_strategy':errors.append(float(np.max(np.abs(expected-inference.predict_raw(row['raw'])))))
            else:errors.append(abs(float(torch.sigmoid(torch.tensor(float(expected[0])-shift)))-inference.predict(row['raw']['features'])['ordering_score']))
    if max(errors)>2e-5:raise ValueError('Torch/exported NumPy inference parity failed')
    report=dict(schema='geometry_policy_training/v1',policy=policy,seed=seed,epochs=epochs,parameters=sum(p.numel()for p in model.parameters()),
        dataset_sha256=dataset_sha,model_sha256=sha256(target.read_bytes()).hexdigest(),split_audit=audit,
        effective_train_labels=len(train),tool_weighting='inverse_training_frequency' if args.balance_tools else 'uniform',
        checkpoint_policy='fixed_final_epoch; held-out labels scored after export',
        optimizer=dict(name='AdamW',learning_rate=.001,weight_decay=.0001,batch_size=16),
        loss='demonstrated-set CE + 0.5 masked SmoothL1(beta=0.5)'if policy=='human_strategy'else'positive-weighted observed edge BCE; calibrated export shift',
        numpy_export_maximum_error=max(errors),training_curve=curve,
        metrics={split:measure(model,[r for r in rows if r['split']==split],policy,shift)for split in('train','validation','evaluation')},
        training_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),wall_s=perf_counter()-begun,
        new_geometry_queries=0,physical_execution_evaluated=False,deployed=False)
    (args.output/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps({k:v for k,v in report.items()if k!='training_curve'},ensure_ascii=False))


if __name__=='__main__':main()
