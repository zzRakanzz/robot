"""Local CAD shape features for ranking commanded alternatives only."""
import numpy as np


def cover(vertices,levels=5):
    # Recursively split on widest principal dimension of the part.
    groups=[np.asarray(vertices,dtype=float)]
    for _ in range(levels):
        children=[]
        for v in groups:
            if len(v)<4:
                children.append(v);continue
            z=v-v.mean(axis=0)
            axis=np.linalg.eigh(z.T@z)[1][:,-1]
            proj=z@axis
            middle=(proj.max()+proj.min())*.5
            if proj.min()==proj.max():children.append(v);continue
            children.extend([v[proj<=middle],v[proj>middle]])
        groups=children
    points=[];radii=[];axes=[];sizes=[]
    for v in groups:
        p=(v.max(0)+v.min(0))*.5
        z=v-p
        _,basis=np.linalg.eigh(z.T@z)
        points.append(p)
        radii.append(np.linalg.norm(z,axis=1).max())
        axes.append(basis)
        sizes.append(np.abs(z@basis).max(axis=0))
    return tuple(map(np.array,(points,radii,axes,sizes)))


class Envelope:
    def __init__(self,parts):
        arrays=[cover(p.mesh[0]) for p in parts]
        self.p,self.r,self.basis,self.sizes=map(np.concatenate,zip(*arrays))
        self.ids=np.repeat(np.arange(len(arrays)),[len(x[0]) for x in arrays])

    def place(self,pose):
        T=np.asarray([p.transform[:3] for p in pose.parts])
        R=T[self.ids,:,:3]
        return np.einsum('nij,nj->ni',R,self.p)+T[self.ids,:,3],T[:,:,:3]

def observe(left,right,state_a,state_b,margin=.007):
    # Screen at the level of clusters of CAD vertices. No pair_clearance inputs.
    a,A=state_a;b,B=state_b
    from scipy.spatial.distance import cdist
    gap=cdist(a,b)
    gap-=left.r[:,None]
    gap-=right.r
    k=min(12,gap.size)
    pick=np.argpartition(gap.ravel(),k-1)[:k]
    i,j=np.unravel_index(pick,gap.shape)
    dr=a[i]-b[j]
    L=np.linalg.norm(dr,axis=1)
    v=dr/np.maximum(1.e-10,L[:,None])
    r=left.r[i];s=right.r[j]
    def extents(env,mat,idx):
        basis=mat[env.ids[idx]]@env.basis[idx]
        dot=np.abs(np.einsum('bi,bij->bj',v,basis))
        projection=env.sizes[idx]*dot
        return projection.sum(1),np.linalg.norm(projection,axis=1),dot[:,2],basis[:,:,2]
    x,u,h,axis=extents(left,A,i)
    y,w,l,other=extents(right,B,j)
    rel=np.abs(np.sum(axis*other,axis=1))
    scale=r+s+margin
    g=gap[i,j]-margin
    ball=g/scale
    proj=(L-x-y-margin)/scale
    ell=(L-u-w-margin)/scale
    z=ell.argmin()
    return np.array([ball.min(),np.mean(ball),proj.min(),ell[z],np.mean(ell),
         margin/scale[z],abs(r[z]-s[z])/scale[z],rel[z],min(h[z],l[z]),max(h[z],l[z]),
         np.sum(g<0)/k,np.sum(proj<0)/k],np.float32)


def logits(weights,features):
    f=np.asarray(features,dtype=np.float32)
    z=np.clip((f-weights['mu'])/weights['sd'],-6.,6.)
    h=np.tanh(z@weights['point.weight'].T+weights['point.bias'])
    pad=np.zeros((*h.shape[:-2],1,h.shape[-1]),dtype=np.float32)
    g=np.concatenate([pad,h,pad],axis=-2)
    x=h+weights['mix.bias']
    for k in range(3):
        x=x+g[...,k:k+h.shape[-2],:]@weights['mix.weight'][:,:,k].T
    return (np.tanh(x)@weights['head.weight'].T+weights['head.bias'])[...,0]
def score(weights,features):
    return np.max(logits(weights,features),axis=-1)

