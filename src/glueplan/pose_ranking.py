"""Local pose ordering for seven-axis air-motion proposals. No geometric acceptance."""
def _local_features(P,V,Q):
    import numpy as np
    from scipy.spatial import cKDTree
    out=[]
    for mask in [V==1,V==0]:
        if mask.sum()<8:return
        dist,ind=cKDTree(P[mask]).query(Q,k=8)
        offset=P[mask][ind]-Q[:,None]
        out.extend([np.log(dist[:,i]+1.e-7) for i in (0,3,7)])
        out.extend(np.mean(np.abs(offset),axis=1).T)
        out.extend(np.std(offset,axis=1).T)
    d,j=cKDTree(P).query(Q,k=16)
    out.extend([V[j[:,:k]].mean(axis=1) for k in (1,4,8,16)])
    out.append((V[j]/(d+1.e-7)).sum(axis=1)/(1/(d+1.e-7)).sum(axis=1))
    out.append(out[17]-out[0])
    return np.array(out).T

class OnlineAirRanker:
    """Fit a local tanh network to past geometry decisions in one search.

    The hidden projection is fixed. Each observed block is featurized
    against earlier blocks only. The regularized output layer is refitted
    as search accumulates balanced evidence.
    """
    def __init__(self, seed=299):
        self.seed=seed
        self.cursor=0
        self.blocks=[]
        self.model=None
        self.ranked=0
        self.changed=0

    def predict(self,P,V,X):
        import numpy as np
        changed=False
        while self.cursor+24<=len(V):
            i=self.cursor
            self.cursor+=24
            if i<24:
                continue
            xx=_local_features(P[:i],V[:i],P[i:i+24])
            if xx is not None:
                self.blocks.append((xx,V[i:i+24].copy()))
                changed=True
        if changed:
            z=np.vstack([x for x,y in self.blocks])
            y=np.concatenate([y for x,y in self.blocks]).astype(float)
            if min(y.sum(),len(y)-y.sum())>=8:
                mu=z.mean(0)
                sd=z.std(0).clip(.00001)
                rng=np.random.default_rng(self.seed)
                W=rng.normal(0,1/np.sqrt(z.shape[1]),(z.shape[1],48))
                bias=rng.normal(0,.25,48)
                h=np.tanh(np.clip((z-mu)/sd,-5,5)@W+bias)
                freq=y.mean()
                w=np.where(y>0,.5/freq,.5/(1.-freq))
                u=np.linalg.solve(h.T@(w[:,None]*h)+2.*np.eye(h.shape[1]),h.T@(w*(2*y-1)))
                self.model=(mu,sd,W,bias,u)
        if self.model is None:
            return None
        mu,sd,W,bias,u=self.model
        self.ranked+=1
        return np.tanh(np.clip((X-mu)/sd,-5,5)@W+bias)@u


def rank_air_poses(history, candidates, *, weights, target_gaps=None):
    """Use earlier complete static observations for a single scene, arm and outlet.

    history consists of (q7, valid) pairs. Candidates are untested alternative
    poses in the same coordinate system. Optional gaps are distances to the
    opposite reachable set, measured in weighted joint space. During cold
    start use gaps alone if present and preserve the input order otherwise.
    """
    import numpy as np
    Q=np.asarray(candidates,float)
    if Q.size==0:return []
    if Q.ndim!=2 or Q.shape[1]!=7 or not np.isfinite(Q).all():
        raise ValueError('Expected finite seven-axis candidate poses')
    order=list(range(len(Q)))
    gap_rank=None
    if target_gaps is not None:
        gaps=np.asarray(target_gaps,float)
        if gaps.shape!=(len(Q),) or not np.isfinite(gaps).all() or np.any(gaps<0):
            raise ValueError('Expected one finite nonnegative gap per candidate')
        order=np.argsort(gaps,kind='stable').tolist()
        gap_rank=np.argsort(order)
    if not history:return order
    P=np.asarray([p for p,v in history],float)
    V=np.asarray([v for p,v in history])
    if P.shape!=(len(history),7) or not np.isfinite(P).all() or V.shape!=(len(history),) or V.dtype.kind!='b':
        raise ValueError('Only complete observations with Boolean labels are supported')
    if weights is None:return order
    scale=np.asarray([1.5,1,1,1,.45,.55,.35])
    X=_local_features(P*scale,V,Q*scale)
    if X is None:return order
    if isinstance(weights,OnlineAirRanker):
        S=weights.predict(P*scale,V,X)
        if S is None:return order
    else:
        with np.load(weights,allow_pickle=False) as w:
            Z=np.clip((X-w['mu'])/w['sd'],-5,5)
            S=np.tanh(Z@w['W']+w['B'])@w['U']+w['C']
    if S.shape!=(len(Q),) or not np.isfinite(S).all():raise ValueError('Invalid ranking scores')
    learned=np.argsort(-S,kind='stable')
    if gap_rank is None:return learned.tolist()
    result=np.argsort(gap_rank+np.argsort(learned),kind='stable').tolist()
    if isinstance(weights,OnlineAirRanker) and result[0]!=order[0]:
        weights.changed+=1
    return result
