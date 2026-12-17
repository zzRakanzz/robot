"""Lightweight pose features for ranking only. Distances here cannot clear a path."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_cdt

WIDE_RADII=(.38,.60,.86,1.12)

def select(vertices,count):
    x=np.asarray(vertices,dtype=float)[::max(1,len(vertices)//4000)]
    d=np.full(len(x),np.inf)
    i=np.argmax(np.sum((x-x.mean(0))**2,axis=1))
    ids=[]
    for _ in range(min(count,len(x))):
        ids.append(i)
        d=np.minimum(d,np.sum((x-x[i])**2,axis=1))
        i=np.argmax(d)
    return x[ids]

def forward(arm,q,partial=False):
    """Vectorized chain for the same external translation as the station model."""
    n=len(q)
    R=np.broadcast_to(arm.base_zero[:3,:3],(n,3,3))
    T=np.broadcast_to(arm.base_zero[:3,3],(n,3)).copy()
    T[:,0]+=arm.rail_sign*q[:,0]
    moves=Rotation.from_rotvec((q[:,1:,None]*arm.axes).reshape(-1,3)).as_matrix().reshape(n,-1,3,3)
    steps=[];pivots=[];axes=[]
    for a,p,w in zip(moves.swapaxes(0,1),arm.pivots,arm.axes,strict=True):
        pivot=R@p+T
        if partial:
            pivots.append(pivot)
            axes.append(R@w)
        R=R@a
        T=pivot-R@p
        steps.append((R,T))
    mount=(R@arm.mount[:3,:3],T+R@arm.mount[:3,3])
    if not partial:
        return [mount,*steps[1:]]
    tcp=mount[0]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+mount[1]
    J=np.empty((n,3,q.shape[1]))
    J[:,:,0]=[arm.rail_sign,0.,0.]
    J[:,:,1:]=np.cross(np.array(axes),tcp-np.array(pivots)).transpose(1,2,0)
    return tcp,J

def proxy_poses(arm,centre,target,dirs):
    """Two batched correction steps to rank directions, never an accepted IK."""
    lo,hi=np.asarray(arm.axis_bounds).T
    radii=np.take(WIDE_RADII,np.arange(len(dirs))%4)
    q=np.clip(centre+dirs*radii[:,None],lo,hi)
    for _ in range(2):
        tcp,J=forward(arm,q,True)
        delta=J.transpose(0,2,1)@np.linalg.solve(J@J.transpose(0,2,1)+1e-6*np.eye(3),(target-tcp)[:,:,None])
        q=np.clip(q+delta[:,:,0],lo,hi)
    return q

class BodyField:
    """Vehicle-relative unsigned proxy; no global coordinates in the feature vector."""
    def __init__(self,vertices,gun,links,cell=.02):
        self.samples=[select(gun,80),*(select(v,24)for v in links)]
        lo=np.min([v.min(0)for v in vertices],axis=0)
        hi=np.max([v.max(0)for v in vertices],axis=0)
        self.cell=max(cell,float(np.max(hi-lo))/320)
        self.origin=lo-.06
        size=np.ceil((hi-self.origin+.06)/self.cell).astype(int)+1
        volume=np.ones(size,dtype=np.uint8)
        for v in vertices:
            for i in range(0,len(v),50000):
                ids=np.rint((v[i:i+50000]-self.origin)/self.cell).astype(np.intp)
                volume[tuple(ids.T)]=0
        self.dist=distance_transform_cdt(volume,metric='chessboard').clip(0,255).astype(np.uint8)
    def features(self,arm,qs):
        places=forward(arm,qs)
        all_xyz=np.concatenate([X@R.swapaxes(1,2)+T[:,None,:]for X,(R,T) in zip(self.samples,places,strict=True)],axis=1)
        ids=np.rint((all_xyz-self.origin)/self.cell).astype(np.intp)
        size=np.asarray(self.dist.shape)-1
        nearest=np.clip(ids,0,size)
        offset=np.max(abs(ids-nearest),axis=-1)
        d=np.minimum(.20,(self.dist[tuple(nearest.transpose(2,0,1))]+offset)*self.cell)
        f=[]
        for x in (d[:,:len(self.samples[0])],d[:,len(self.samples[0]):]):
            s=np.sort(x,axis=1)
            if s.shape[1]<8:
                s=np.pad(s,((0,0),(0,8-s.shape[1])),mode="edge")
            f.extend([np.log1p(s[:,0]/.01),np.log1p(s[:,3]/.01),np.log1p(s[:,7]/.01),
                      (x<.025).mean(1),(x<.05).mean(1)])
        return np.column_stack(f)



    @classmethod
    def from_station(cls, geo):
        # Each geometric partition references its entire parent vertex array.
        geometry=geo.full_geometry
        module=geo.geometry_module
        unique={id(b.vertices): b.vertices for b in geometry.vehicle}
        vertices=[v[::8] for v in unique.values()]
        pieces={p.name:p.mesh[0] for p in geometry.parts}
        return cls(vertices,pieces[module.TOOL],[pieces[n] for n in module.PRIMARY[2:]])

    def inputs(self,arm,centre,target,directions,turn_score):
        poses=proxy_poses(arm,centre,target,directions)
        delta=poses-centre
        span=np.ptp(arm.axis_bounds[0])
        rail=abs(delta[:,0])/span if span else np.zeros(len(poses))
        motion=np.column_stack([np.linalg.norm(delta[:,-3:],axis=1),
                                np.linalg.norm(delta[:,1:-3],axis=1),rail])
        return np.column_stack([self.features(arm,poses),motion,motion*turn_score])


@lru_cache(maxsize=1)
def _weights():
    path=Path(__file__).parent/'_engine/workspace/abb_planner_release/backend/neural_feedback/expansion.npz'
    with np.load(path,allow_pickle=False) as data:
        return tuple(data[k] for k in ('mean','scale','w','b','v','c'))


def predict(x,weights):
    mean,scale,w,b,v,c=weights
    h=np.tanh(np.clip((x-mean)/scale,-4,4)@w+b[:,None,:])
    logits=np.sum(h*v[:,None,:],axis=2)+c[:,None]
    return (1./(1.+np.exp(-np.clip(logits,-50,50)))).mean(0)


class BlockedPoseOrder:
    """One lazily initialized field per station solve. Rank only extended probes."""
    def __init__(self,geo):
        self.geo=geo
        self.field=None

    def scores(self,arm,centre,target,directions,turn):
        if self.field is None:
            self.field=BodyField.from_station(self.geo)
        x=self.field.inputs(arm,centre,target,directions,turn)
        return predict(x,_weights())

    def __call__(self,arm,centre,target,directions,turn):
        return np.argsort(-self.scores(arm,centre,target,directions,turn),kind='stable')
