"""Surface-guided ranking of closed-valve connectors."""
import numpy as np


def connector_cost(arm, samples, distance, *, fractions=(.25,.5,.75,1.)):
    """Local CAD point sets keyed by serial chain index, tool at -1.

    Used for ranking only. Independent narrow-phase verification is required.
    """
    from scipy.spatial.transform import Rotation
    f=np.asarray(fractions)[None,None,:,None]
    def score(routes):
        q=np.asarray(routes,float)
        sweep=q[:,:-1,None,:]+f*np.diff(q,axis=1)[:,:,None,:]
        x=sweep.reshape(-1,q.shape[-1])
        R=np.broadcast_to(arm.base_zero[:3,:3],(len(x),3,3))
        b=np.broadcast_to(arm.base_zero[:3,3],(len(x),3)).copy()
        b[:,0]+=arm.rail_sign*x[:,0]
        hit=np.zeros(len(x))
        def add(local):
            v=local@R.transpose(0,2,1)+b[:,None,:]
            d=distance(v)
            return np.maximum(0,1.-d/.028)**2
        for i,(pivot,axis) in enumerate(zip(arm.pivots,arm.axes),1):
            D=Rotation.from_rotvec(x[:,i,None]*axis).as_matrix()
            old=R
            R=R@D
            b+=(old-R)@pivot
            if i in samples:
                hit+=add(samples[i]).mean(axis=1)
        if -1 in samples:
            tool=samples[-1]@arm.mount[:3,:3].T+arm.mount[:3,3]
            hit+=add(tool).mean(axis=1)
        costs=hit.reshape(len(q),-1)
        length=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(axis=1)
        return costs.max(axis=1)+costs.mean(axis=1)+.003*length
    return score
