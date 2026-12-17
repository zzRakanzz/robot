"""Approach a process point from an accessible posture in the same solve."""
import numpy as np
from .rail_seeds import follow_target


def approach_seed(path, arm, curve, seed, clearance, *, margin=.001, budget=32):
    """Grow a short free-space polyline. All edges still require swept review."""
    origin=np.asarray(path['q7'][seed['index']],float)
    goal=np.asarray(curve[seed['goal']],float)
    lo,hi=np.asarray(arm.axis_bounds,float).T
    start=arm.point_and_jacobian(origin)[0]
    if not np.isfinite(goal).all() or margin<0 or budget<1:
        raise ValueError('Invalid approach target or budget')
    q=origin.copy()
    via=[]
    used=0
    step=.09
    while used<budget:
        p,_,J,_=arm.point_and_jacobian(q)
        error=goal-p
        dist=np.linalg.norm(error)
        target=goal if dist<=step else p+step*error/dist
        previous=q
        # Use arm motion first. Reallocate to rail and wrist when obstructed.
        for scale in (.18,1.,3.):
            weights=np.ones(len(q))
            weights[0]=scale
            delta=weights*np.linalg.lstsq(J*weights,target-p,rcond=1e-7)[0]
            base=follow_target(arm,np.clip(q+delta,lo,hi),target)
            if base is None:
                continue
            jac=arm.point_and_jacobian(base)[2]
            P=np.eye(len(q))-np.linalg.pinv(jac)@jac
            directions=[np.zeros(len(q))]
            if scale==1.:
                # Preserve TCP, favour directions that bring the arm back
                # towards a known clear posture.
                back=P@(q-base)
                if np.linalg.norm(back)>1e-6:
                    directions.append(back/np.linalg.norm(back))
                for v in P:
                    if np.linalg.norm(v)>.1:
                        u=v/np.linalg.norm(v)
                        directions.extend([u,-u])
            for v in directions:
                if used>=budget:
                    return dict(stage='budget',queries=used)
                x=follow_target(arm,np.clip(base+min(.09,step)*v,lo,hi),target)
                if x is None or np.max(np.abs(x-q))>.24:
                    continue
                used+=1
                if clearance(x)>=margin:
                    q=x
                    break
            if q is not previous:
                break
        if q is previous:
            step*=.5
            if step<.01:
                return dict(stage='blocked',queries=used)
            continue
        if dist<=step:
            return dict(stage='candidate',queries=used,
                        seed=dict(seed,q=q.tolist(),approach_path=via))
        via.append(q.tolist())
        step=min(.09,step*1.4)
    return dict(stage='budget',queries=used)
