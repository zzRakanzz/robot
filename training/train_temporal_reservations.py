"""Train a fixed temporal policy and a last-state ablation on disjoint route pairs."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json,random,sys,inspect,argparse
import numpy as np
import torch
from torch import nn
from glueplan.temporal import TemporalReservationRanker,FEATURE_VERSION,ARCHITECTURE,encode_history

parser=argparse.ArgumentParser(description='Train reservation forecasts from private numeric feedback')
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();DATA=args.data;O=args.output
O.mkdir(exist_ok=False)
seed=20261211;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
path=DATA/'temporal_dataset.npz';assert sha256(path.read_bytes()).hexdigest()==manifest['dataset_sha256']
with np.load(path,allow_pickle=False)as z:arrays={name:z[name].copy()for name in z.files}
tensors={k:torch.from_numpy(v)for k,v in arrays.items()}
train=np.where(arrays['split']==0)[0];validation=np.where(arrays['split']==1)[0];test=np.where(arrays['split']==2)[0]
for indices in(train,validation,test):
 if set(arrays['labels'][indices])!={0.,1.}:raise ValueError('Each held-out split must contain actual clear and conflict observations')


class ReservationNetwork(nn.Module):
 def __init__(self,hidden=32,heads=4,last_only=False):
  super().__init__();H=hidden;self.hidden=H;self.heads=heads;self.last_only=last_only
  self.axis=nn.Sequential(nn.Linear(12,H),nn.Tanh(),nn.Linear(H,H))
  self.axis_query=nn.Linear(H,H);self.axis_key=nn.Linear(H,H);self.axis_value=nn.Linear(H,H);self.axis_out=nn.Linear(H,H)
  self.axis_distance_bias=nn.Parameter(torch.tensor([4.,8.,16.,32.]))
  self.pair=nn.Linear(4*H+21,H);self.time_age=nn.Linear(1,H)
  self.query=nn.Linear(H,H);self.key=nn.Linear(H,H);self.value=nn.Linear(H,H);self.attention_out=nn.Linear(H,H)
  self.feed=nn.Sequential(nn.Linear(H,2*H),nn.Tanh(),nn.Linear(2*H,H));self.output=nn.Linear(H,1)
 def forward(self,axes,axis_mask,context,time_mask):
  B,T,_,N,_=axes.shape;H=self.hidden;heads=self.heads;d=H//heads
  encoded=torch.tanh(self.axis(axes))
  q=self.axis_query(encoded).reshape(B,T,2,N,heads,d).permute(0,1,2,4,3,5)
  k=self.axis_key(encoded).reshape(B,T,2,N,heads,d).permute(0,1,2,4,3,5)
  v=self.axis_value(encoded).reshape(B,T,2,N,heads,d).permute(0,1,2,4,3,5)
  opposite=torch.tensor([1,0],device=axes.device)
  logits=q@k[:,:,opposite].transpose(-1,-2)/(d**.5)
  distance=(axes[:,:,:,None,:,None,:3]-axes[:,:,opposite,None,None,:,:3]).square().sum(-1)
  logits=logits-torch.nn.functional.softplus(self.axis_distance_bias)[None,None,None,:,None,None]*distance
  weights=torch.softmax(logits.masked_fill(~axis_mask[:,:,opposite,None,None,:],-1e9),dim=-1)
  message=(weights@v[:,:,opposite]).permute(0,1,2,4,3,5).reshape(B,T,2,N,H)
  encoded=torch.tanh(encoded+self.axis_out(message))
  mean=(encoded*axis_mask[...,None]).sum(3)/axis_mask.sum(3).clamp_min(1)[...,None]
  maximum=encoded.masked_fill(~axis_mask[...,None],-1e9).amax(3)
  maximum=torch.where(axis_mask.any(3)[...,None],maximum,0.)
  pooled=torch.cat((mean,maximum),dim=-1)
  pair=torch.cat((.5*(pooled[:,:,0]+pooled[:,:,1]),(pooled[:,:,0]-pooled[:,:,1]).abs(),context),dim=-1)
  elapsed=torch.expm1(context[:,:,-1]).cumsum(1);age=elapsed-elapsed[:,-1:]
  x=torch.tanh(self.pair(pair)+self.time_age(age[...,None]));q=self.query(x).reshape(B,T,heads,d).transpose(1,2)
  k=self.key(x).reshape(B,T,heads,d).transpose(1,2);v=self.value(x).reshape(B,T,heads,d).transpose(1,2)
  valid=time_mask.clone()
  if self.last_only:valid[:,:-1]=False
  allowed=torch.ones(T,T,dtype=torch.bool,device=x.device).tril()[None,None,:,:]&valid[:,None,None,:]
  attention=torch.softmax((q@k.transpose(-1,-2)/(d**.5)).masked_fill(~allowed,-1e9),dim=-1)
  attended=(attention@v).transpose(1,2).reshape(B,T,H)
  x=torch.tanh(x+self.attention_out(attended));x=torch.tanh(x+self.feed(x))
  return self.output(x[:,-1]).squeeze(-1)


def batch(indices):return tuple(tensors[name][indices]for name in('axes','axis_mask','context','time_mask'))
def measured(model,indices):
 model.eval();values=[]
 with torch.no_grad():
  for left in range(0,len(indices),256):values.extend(torch.sigmoid(model(*batch(indices[left:left+256]))).tolist())
 p=np.asarray(values);y=arrays['labels'][indices]
 positives=p[y==1];negatives=p[y==0]
 # Mann-Whitney AUC with exact tie credit; no test-driven threshold/model selection.
 auc=float(np.mean([(np.sum(value>negatives)+.5*np.sum(value==negatives))/len(negatives)for value in positives]))
 return dict(rows=len(indices),conflict=int(np.sum(y)),auc=auc,brier=float(np.mean((p-y)**2)),
  log_loss=float(np.mean(-y*np.log(np.clip(p,1e-7,1))-(1-y)*np.log(np.clip(1-p,1e-7,1)))),
  conflict_recall_at_half=float(np.mean(p[y==1]>=.5)),clear_specificity_at_half=float(np.mean(p[y==0]<.5)))

report=dict(schema='temporal_reservation_training/v1',seed=seed,epochs=40,hidden=32,heads=4,
 forecast_horizon_s=manifest['forecast_horizon_s'],prediction_target='native CAD interference after the declared forecast horizon',
 architecture=ARCHITECTURE,dataset_sha256=manifest['dataset_sha256'],split_counts=manifest['split_counts'],
 training_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
 feature_encoder_source_sha256=sha256(inspect.getsource(encode_history).encode()).hexdigest(),
 loss='binary cross entropy; equally sampled actual clear/conflict training observations',
 selection='fixed 40 epochs; validation/test not used to choose model weights',models={},
 new_geometry_queries=0,new_vehicle_experiment=False,used_in_live_planning=False)
started=perf_counter()
for name,last_only in(('temporal',False),('last_state',True)):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);model=ReservationNetwork(last_only=last_only)
 optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001)
 classes=[train[arrays['labels'][train]==label]for label in(0,1)];curve=[]
 for epoch in range(40):
  model.train();n=max(len(v)for v in classes);order=np.r_[rng.choice(classes[0],n,replace=True),rng.choice(classes[1],n,replace=True)];rng.shuffle(order);total=0.
  for left in range(0,len(order),128):
   indices=order[left:left+128];logits=model(*batch(indices))
   loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,tensors['labels'][indices])
   optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(indices)
  curve.append(dict(epoch=epoch+1,balanced_training_loss=total/len(order)))
  if epoch in(0,9,19,39):print(json.dumps(dict(model=name,**curve[-1])),flush=True)
 model.eval();metrics={split:measured(model,indices)for split,indices in(('train',train),('validation',validation),('test',test))}
 weights={k:v.detach().numpy()for k,v in model.state_dict().items()};weights.update(feature_version=np.asarray(FEATURE_VERSION),architecture=np.asarray(ARCHITECTURE),hidden=np.asarray(32),heads=np.asarray(4),dataset_sha256=np.asarray(manifest['dataset_sha256']),history_mode=np.asarray(name),forecast_horizon_s=np.asarray(manifest['forecast_horizon_s']))
 target=O/(name+'_ranker.npz');np.savez_compressed(target,**weights)
 parity=None
 if True:
  inference=TemporalReservationRanker(target);errors=[];swap_errors=[];padding_errors=[];permutation_errors=[];history_effect=[]
  for i in test[:64]:
   f=tuple(arrays[k][i]for k in('axes','axis_mask','context','time_mask'))
   with torch.no_grad():p=float(torch.sigmoid(model(*batch(np.array([i]))))[0])
   q=inference.score_features(f)['collision_risk_score'];errors.append(abs(p-q))
   swapped=(f[0][:,[1,0]],f[1][:,[1,0]],f[2],f[3]);swap_errors.append(abs(q-inference.score_features(swapped)['collision_risk_score']))
   padded=(np.pad(f[0],((0,0),(0,0),(0,3),(0,0))),np.pad(f[1],((0,0),(0,0),(0,3))),f[2],f[3])
   padding_errors.append(abs(q-inference.score_features(padded)['collision_risk_score']))
   permutation=np.arange(f[0].shape[2])[::-1];reordered=(f[0][:,:,permutation],f[1][:,:,permutation],f[2],f[3])
   permutation_errors.append(abs(q-inference.score_features(reordered)['collision_risk_score']))
   order=np.r_[np.arange(7)[::-1],7];shuffled=(f[0][order],f[1][order],f[2].copy(),f[3])
   shuffled[2][:-1,:-1]=f[2][order[:-1],:-1]
   history_effect.append(abs(q-inference.score_features(shuffled)['collision_risk_score']))
  parity=dict(torch_numpy_max_abs_error=max(errors),robot_pair_swap_max_abs_error=max(swap_errors),
      masked_extra_axes_max_abs_error=max(padding_errors),axis_token_order_max_abs_error=max(permutation_errors),
      mean_past_order_effect=float(np.mean(history_effect)),samples=len(errors))
  assert max(errors)<2e-5 and max(swap_errors)<2e-6 and max(padding_errors)<2e-6 and max(permutation_errors)<2e-6,parity
  if last_only:assert max(history_effect)<2e-6,parity
 report['models'][name]=dict(parameters=sum(p.numel()for p in model.parameters()),checkpoint_sha256=sha256(target.read_bytes()).hexdigest(),metrics=metrics,curve=curve,parity=parity)
 print(json.dumps(dict(model=name,metrics=metrics,parity=parity)),flush=True)
report['wall_s']=perf_counter()-started
(O/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items()if k!='models'}),flush=True)
