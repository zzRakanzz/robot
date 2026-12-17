"""Kinematics-conditioned temporal ordering of reservation actions.

Inputs contain commanded motion only. Native distance/contact observations
are training labels, never input features. Scores do not accept any motion.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np

FEATURE_VERSION='kinematic_pair_temporal/v1'
ARCHITECTURE='axis_cross_attention_causal_reservation/v1'
AXIS_DIM,GLOBAL_DIM,HISTORY=12,21,8


def pair_reference(base_a_m,base_b_m,reference_rotation_world):
    """Use the same two registered initial base centers for all histories of a pair."""
    points=np.array([base_a_m,base_b_m],dtype=float)
    rotation=np.asarray(reference_rotation_world,float)
    if (points.shape!=(2,3) or rotation.shape!=(3,3) or
            not np.isfinite(points).all() or not np.isfinite(rotation).all()):
        raise ValueError('Expected two finite XYZ centers and a 3 by 3 workpiece rotation')
    scale=float(np.max(np.abs((points[0]-points[1])@rotation)))
    if scale<=0.:
        raise ValueError('Pair normalization requires distinct initial base centers')
    return dict(origin_world_m=points.mean(axis=0),length_scale_m=scale,reference_rotation_world=rotation)


def arm_descriptor(arm,state):
    """Adapter for the current rail + revolute CAD model, not the network schema."""
    q=np.asarray(state['q7'],float);chain=arm.transforms(q)
    points=[chain[0][:3,3]]
    directions=[np.asarray((arm.rail_sign,0.,0.))]
    for transform,pivot,axis in zip(chain[:-1],arm.pivots,arm.axes,strict=True):
        points.append(transform[:3,:3]@pivot+transform[:3,3])
        directions.append(transform[:3,:3]@axis)
    point,direction,outlet=arm.process_point_from_chain(chain)
    return dict(q=q,bounds=np.asarray(arm.axis_bounds,float),axis_points_m=np.asarray(points),
        axis_directions=np.asarray(directions),prismatic=np.r_[1.,np.zeros(arm.joint_count)],
        process_point_m=np.asarray(point),outlet_m=np.asarray(outlet),spray_axis=np.asarray(direction),
        virtual_extension_m=float(arm.virtual_extension_m))


def encode_history(history,describe,*,origin_world_m,length_scale_m,reference_rotation_world=None):
    """Variable axis/robot counts enter as pair histories and masked axis sets.

    describe(robot_id,state) returns explicit per-axis geometry and bounds;
    another kinematics adapter can implement the same numeric contract.
    """
    history=list(history)[-HISTORY:]
    if not history:raise ValueError('A nonempty commanded pair history is required')
    origin=np.asarray(origin_world_m,float);scale=float(length_scale_m)
    rotation=np.eye(3)if reference_rotation_world is None else np.asarray(reference_rotation_world,float)
    if origin.shape!=(3,)or not np.isfinite(origin).all()or not np.isfinite(scale)or scale<=0:
        raise ValueError('An explicit finite station normalization is required')
    if rotation.shape!=(3,3)or not np.isfinite(rotation).all():raise ValueError('An explicit finite reference rotation is required')
    pair=(history[0]['robot_a'],history[0]['robot_b'])
    if pair[0]==pair[1]:raise ValueError('Two distinct robots are required')
    if any((r['robot_a'],r['robot_b'])!=pair for r in history):
        raise ValueError('A history cannot change its robot pair')
    times=np.asarray([r['time_s']for r in history],float)
    dt=np.diff(times,prepend=times[0])
    if not np.isfinite(times).all() or (dt<0).any():raise ValueError('Commanded history must be time ordered')
    rows=[[describe(robot,r['state_'+side])for r in history]for side,robot in zip(('a','b'),pair)]
    width=max(len(group[0]['q'])for group in rows)
    axes=np.zeros((HISTORY,2,width,AXIS_DIM),np.float32);mask=np.zeros(axes.shape[:-1],bool)
    context=np.zeros((HISTORY,GLOBAL_DIM),np.float32);valid=np.zeros(HISTORY,bool)
    start=HISTORY-len(history);valid[start:]=True
    for i,group in enumerate(rows):
        n=len(group[0]['q'])
        if any(len(d['q'])!=n for d in group):raise ValueError('Axis roster changed within a history')
        q=np.asarray([d['q']for d in group],float)
        bounds=np.asarray([d['bounds']for d in group],float)
        if n<1 or bounds.shape!=(len(history),n,2)or (bounds[:,:,1]<=bounds[:,:,0]).any():
            raise ValueError('Invalid explicit axis bounds')
        span=bounds[:,:,1]-bounds[:,:,0]
        delta=np.diff(q,axis=0,prepend=q[:1])
        velocity=np.divide(delta/span,dt[:,None],out=np.zeros_like(q),where=dt[:,None]>1.e-9)
        points=np.asarray([d['axis_points_m']for d in group])
        directions=np.asarray([d['axis_directions']for d in group])
        if points.shape!=(len(history),n,3) or directions.shape!=points.shape:
            raise ValueError('Axis geometry has inconsistent dimensions')
        features=axes[start:,i,:n]
        features[:,:,:3]=((points-origin)@rotation)/scale
        features[:,:,3:6]=directions@rotation
        features[:,:,6]=2*(q-bounds[:,:,0])/span-1
        features[:,:,7]=np.arcsinh(velocity)
        features[:,:,8]=[d['prismatic']for d in group]
        features[:,:,9]=(q-bounds[:,:,0])/span
        features[:,:,10]=(bounds[:,:,1]-q)/span
        features[:,:,11]=np.arange(n)/max(n-1,1)
        mask[start:,i,:n]=True
    ctx=context[start:]
    for j,key in enumerate(('outlet_m','process_point_m','spray_axis')):
        a,b=(np.asarray([d[key]for d in group])for group in rows)
        if j<2:ctx[:,3*j:3*j+3]=np.abs((a-b)@rotation)/scale
        else:
            ctx[:,6:9]=.5*(a+b)@rotation
            ctx[:,9:12]=np.abs((a-b)@rotation)
    for i,(a,b)in enumerate(zip(*rows)):
        sa,sb=history[i]['state_a'],history[i]['state_b']
        for j,(x,y) in enumerate(((float(sa['glue_on']),float(sb['glue_on'])),
                (int(sa.get('phase')=='process'),int(sb.get('phase')=='process')),
                (int(sa.get('phase')=='hold'),int(sb.get('phase')=='hold')),
                (a['virtual_extension_m']/scale,b['virtual_extension_m']/scale))):
            ctx[i,12+2*j]=.5*(x+y);ctx[i,13+2*j]=abs(x-y)
    ctx[:,-1]=np.log1p(dt)
    if not np.isfinite(context).all() or not np.isfinite(axes).all():
        raise ValueError('Nonfinite or inconsistent temporal features')
    return axes,mask,context,valid


def _softmax(value):
    value=np.exp(value-np.max(value,axis=-1,keepdims=True))
    return value/np.sum(value,axis=-1,keepdims=True)


class TemporalReservationRanker:
    """Exported NumPy inference; native geometry remains the acceptance rule."""
    def __init__(self,checkpoint):
        path=Path(checkpoint);self.model_sha256=sha256(path.read_bytes()).hexdigest()
        self.forward_calls=0
        with np.load(path,allow_pickle=False)as z:self.weights={k:z[k].copy()for k in z.files}
        if self.weights.pop('feature_version').item()!=FEATURE_VERSION or self.weights.pop('architecture').item()!=ARCHITECTURE:
            raise ValueError('Different temporal feature/model definition')
        self.hidden=int(self.weights.pop('hidden'));self.heads=int(self.weights.pop('heads'))
        self.dataset_sha256=str(self.weights.pop('dataset_sha256').item())
        self.forecast_horizon_s=float(self.weights.pop('forecast_horizon_s'))
        if not np.isfinite(self.forecast_horizon_s)or self.forecast_horizon_s<0:raise ValueError('Invalid prediction horizon')
        mode=str(self.weights.pop('history_mode').item())
        if mode not in('temporal','last_state'):raise ValueError('Unknown history mode')
        self.last_only=mode=='last_state'
        if self.hidden%self.heads:raise ValueError('Attention heads must divide the hidden size')

    def _linear(self,name,value):return value@self.weights[name+'.weight'].T+self.weights[name+'.bias']

    def score_features(self,features):
        axes,mask,context,valid=features
        if axes.shape[-1]!=AXIS_DIM or context.shape!=(HISTORY,GLOBAL_DIM)or not valid[-1]:
            raise ValueError('Inconsistent temporal feature shapes')
        valid=valid.copy()
        if self.last_only:valid[:-1]=False
        encoded=np.tanh(self._linear('axis.2',np.tanh(self._linear('axis.0',axes))))
        H=self.hidden;heads=self.heads;d=H//heads;n=axes.shape[2]
        q=self._linear('axis_query',encoded).reshape(HISTORY,2,n,heads,d).transpose(0,1,3,2,4)
        k=self._linear('axis_key',encoded).reshape(HISTORY,2,n,heads,d).transpose(0,1,3,2,4)
        v=self._linear('axis_value',encoded).reshape(HISTORY,2,n,heads,d).transpose(0,1,3,2,4)
        opposite=np.asarray((1,0));scores=q@k[:,opposite].transpose(0,1,2,4,3)/np.sqrt(d)
        distances=np.sum((axes[:,:,None,:,None,:3]-axes[:,opposite,None,None,:,:3])**2,axis=-1)
        strength=np.logaddexp(0.,self.weights['axis_distance_bias'])
        scores-=strength[None,None,:,None,None]*distances
        weights=_softmax(np.where(mask[:,opposite,None,None,:],scores,-1e9))
        message=(weights@v[:,opposite]).transpose(0,1,3,2,4).reshape(HISTORY,2,n,H)
        encoded=np.tanh(encoded+self._linear('axis_out',message))
        mean=(encoded*mask[...,None]).sum(axis=2)/np.maximum(mask.sum(axis=2)[...,None],1)
        maximum=np.where(mask[...,None],encoded,-1e9).max(axis=2)
        maximum=np.where(mask.any(axis=2)[...,None],maximum,0.)
        pooled=np.concatenate((mean,maximum),axis=-1)
        pair=np.concatenate((.5*(pooled[:,0]+pooled[:,1]),np.abs(pooled[:,0]-pooled[:,1]),context),axis=-1)
        elapsed=np.cumsum(np.expm1(context[:,-1]));age=elapsed-elapsed[-1]
        x=np.tanh(self._linear('pair',pair)+self._linear('time_age',age[:,None]))
        q=self._linear('query',x).reshape(HISTORY,heads,d).transpose(1,0,2)
        k=self._linear('key',x).reshape(HISTORY,heads,d).transpose(1,0,2)
        v=self._linear('value',x).reshape(HISTORY,heads,d).transpose(1,0,2)
        logits=q@k.transpose(0,2,1)/np.sqrt(d)
        allowed=np.tril(np.ones((HISTORY,HISTORY),bool))&valid[None,:]
        attention=_softmax(np.where(allowed[None,:,:],logits,-1e9))
        attended=(attention@v).transpose(1,0,2).reshape(HISTORY,H)
        x=np.tanh(x+self._linear('attention_out',attended))
        x=np.tanh(x+self._linear('feed.2',np.tanh(self._linear('feed.0',x))))
        logit=float(self._linear('output',x[-1])[0]);risk=1./(1.+np.exp(-np.clip(logit,-40,40)))
        self.forward_calls+=1
        return dict(collision_risk_score=float(risk),model_sha256=self.model_sha256,
            dataset_sha256=self.dataset_sha256,physical_acceptance_claimed=False)

    def predict(self,history,describe,*,origin_world_m,length_scale_m,reference_rotation_world=None):
        return self.score_features(encode_history(history,describe,origin_world_m=origin_world_m,length_scale_m=length_scale_m,
            reference_rotation_world=reference_rotation_world))
