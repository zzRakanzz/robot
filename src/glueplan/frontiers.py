"""Two-sided local extension for an unpowered tool. Candidate paths only."""
from .pose_ranking import rank_air_poses

def extend_air_frontiers(left, right, *, arm, check_static, weights, budget, seed=299, progress=None,
                         lateral=True, edge_clear=None):
    """Connect two sets of prechecked states belonging to the same arm.

    Returned paths each run from a closest node back to its supplied root.
    Parents outside these two trees remain the caller's responsibility.
    Optional edge_clear(a,b) can veto sampled edges before tree insertion.
    """
    from scipy.spatial import cKDTree
    import numpy as np
    from math import ceil
    if not isinstance(budget,int) or budget<0:raise ValueError('Expected nonnegative query budget')
    bounds=np.asarray(arm.axis_bounds,float)
    if bounds.shape!=(7,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>bounds[:,1]):
        raise ValueError('Expected finite seven-axis limits')
    scale=np.array([1.5,1.,1.,1.,.45,.55,.35])
    trees=[];parents=[]
    for points in (left,right):
        q=np.asarray(points,float)
        if q.ndim!=2 or not len(q) or q.shape[1]!=7 or not np.isfinite(q).all() or np.any(q<bounds[:,0]) or np.any(q>bounds[:,1]):
            raise ValueError('Expected nonempty frontiers inside registered limits')
        trees.append(list(q.copy()));parents.append([-1]*len(q))
    distance,near=cKDTree(np.asarray(right)*scale).query(np.asarray(left)*scale)
    pi=int(np.argmin(distance));best=float(distance[pi]);pair=[pi,int(near[pi])]
    rng=np.random.default_rng(seed);history=[];calls=0;iters=0;stall=0;last=-100
    reference=best;last_gain=0;target=None;remaining=0;escapes=0
    tested=set()
    while True:
        done=calls>=budget or best==0 or iters>=max(10,budget*2)
        if done or (progress and calls-last>=100):
            paths=[];roots=[]
            for side,i in enumerate(pair):
                path=[]
                while True:
                    path.append(trees[side][i].tolist())
                    if parents[side][i]<0:break
                    i=parents[side][i]
                roots.append(i);paths.append(path)
            row=dict(paths=paths,roots=roots,closest=best,calls=calls,escapes=escapes,
                     joined=paths[0][0]==paths[1][0],full_verified=False)
            if progress:progress(row)
            if done:return row
            last=calls
        side=iters%2;iters+=1
        cur=trees[side];other=trees[1-side];index=cKDTree(np.array(other)*scale)
        if lateral and reference-best>=.0175:
            reference=best;last_gain=calls;remaining=0
        if lateral and remaining==0 and calls-last_gain>=80:
            # Both trees aim for the same lateral waypoint. Crossing an
            # obstruction can require increasing the inter-tree gap first.
            a,b=(trees[h][pair[h]]*scale for h in (0,1))
            axis=(b-a)/best
            k=escapes%(2*len(scale))
            v=np.eye(len(scale))[k//2]*(-1 if k%2 else 1)
            v-=axis*(v@axis)
            if np.linalg.norm(v)<.1 or escapes>=2*len(scale):
                v=rng.normal(size=len(scale))
                v-=axis*(v@axis)
            radius=np.clip(best*.6,.12,.35)
            target=np.clip(((a+b)/2+radius*v/max(np.linalg.norm(v),1e-12))/scale,*bounds.T)
            remaining=2*int(np.ceil(radius/.035))+8
            escapes+=1
        detour=remaining>0
        if detour:
            remaining-=1
            i=int(np.argmin(np.linalg.norm((np.asarray(cur)-target)*scale,axis=1)))
            if not remaining:last_gain=calls
        elif rng.random()<.35 or stall>6:
            gap,_=index.query(np.array(cur)*scale)
            candidates=np.argsort(gap)[:min(40,len(cur))]
            i=int(rng.choice(candidates));stall=0
        else:i=pair[side]
        x=cur[i];dist,j=index.query(x*scale);v=other[j]-x
        if detour:
            v=target-x
        point,axis,J,D=arm.point_and_jacobian(x)
        M=np.vstack((J,.25*D))/scale
        inv=M.T@np.linalg.inv(M@M.T+.002*np.eye(6))
        basis=np.eye(7)-inv@M
        candidates=[v]
        for k in range(15):
            u=np.r_[rng.normal(size=3)*.016-axis*.011,rng.normal(size=3)*.014]
            candidates.append((inv@u+basis@(v*scale*.18+rng.normal(size=7)*.05))/scale)
        ds=np.array(candidates);delta=ds/np.maximum(1,np.linalg.norm(ds*scale,axis=1)/.035)[:,None]
        opts=np.clip(x+delta,*bounds.T)
        if dist<=.035:opts[0]=other[j]
        gaps,neighbors=index.query(opts*scale)
        costs=gaps
        if detour:
            costs=np.linalg.norm((opts-target)*scale,axis=1)+.15*gaps
        idx=rank_air_poses(history,opts,weights=weights,target_gaps=costs)
        if dist<=.035:idx=[0]+[k for k in idx if k!=0]
        stall+=1
        for k in idx[:4]:
            y=opts[k];dq=abs(y-x)
            if max(dq)==0:continue
            if lateral:
                key=(side,i,tuple(y))
                if key in tested:continue
                tested.add(key)
            n=max(2,ceil(dq[0]/.004),ceil(dq[1:].max()/.01))
            for h in [n,*range(1,n)]:
                if calls>=budget:break
                z=(x+(y-x)*(h/n)).tolist()if h<n else y.tolist()
                ok=check_static(z)
                if not isinstance(ok,(bool,np.bool_)):raise ValueError('Expected a complete Boolean geometric decision')
                calls+=1;history.append((z,bool(ok)))
                if not ok:break
            else:
                if edge_clear is not None:
                    passed=edge_clear(x,y)
                    if not isinstance(passed,(bool,np.bool_)):
                        raise ValueError('Expected a Boolean edge decision')
                    if not passed:
                        continue
                cur.append(y);parents[side].append(i)
                if gaps[k]<best:
                    best=float(gaps[k]);pair[side]=len(cur)-1;pair[1-side]=int(neighbors[k]);stall=0
                break
