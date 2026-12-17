"""Repair hidden interference between feasible process samples.

Use the registered seven-axis model and the original ordered source
polyline. This generates a new hint only. recover_trip is authoritative.
"""
import numpy as np
from scipy.stats import qmc
from glueplan.rail_seeds import follow_target

def problem_edges(line, u, model, point, valid, max_step=.032, tol=.00115):
    gaps=[]
    for i,(a,b) in enumerate(zip(line,line[1:])):
        n=max(2,int(np.ceil(max(abs(b-a))/max_step)))
        for j in range(1,n):
            t=j/n
            x=a+t*(b-a)
            if not valid(x) or np.linalg.norm(model.process_point(x)[0]-point(u[i]+t*(u[i+1]-u[i])))>tol:
                gaps.append(i)
                break
    return gaps


def blocks(bad):
    out=[]
    for i in bad:
        if not out or i>out[-1][1]+1:out.append([i,i+1])
        else:out[-1][1]=i+1
    return out


def arc_repair(line,u,model,point,valid,*,attempts=192,report=None,seed=993,wide=False):
    # Local deformation in the redundant directions. Endpoints of the
    # damaged interval can move; endpoints of the patch stay fixed.
    lo,hi=model.axis_bounds.T
    line=np.array(line, dtype=float, copy=True)
    u=np.asarray(u)
    bad=problem_edges(line,u,model,point,valid)
    if report:report('bad',bad)
    for a,b in blocks(bad):
        centre=(u[a]+u[b])/2
        ref=(line[a]+line[b])/2
        J=model.point_and_jacobian(ref)[2]
        null=np.linalg.svd(J,full_matrices=True)[2][3:].T
        changes=2*qmc.Sobol(6,seed=seed+a).random_base2(int(np.ceil(np.log2(attempts))))-1
        stats={}
        for j,h in enumerate(changes[:attempts]):
            radius=[2,4,7,10,14][j%5]
            left=max(0,a-radius)
            right=min(len(line)-1,b+radius)
            # Move the knot neighbourhood before the failure. Reproject
            # every change on the *original* Cartesian curve.
            shape=0. if j<5 else (.50+.45*h[4] if wide else .18+.18*h[4])
            offset=null@h[:4]*shape
            pivot=centre+(.12 if wide else .3)*h[5]*(u[right]-u[left]) if j>=5 else centre
            pivot=np.clip(pivot,u[left+1],u[right-1])
            A=line[left];B=line[right]
            def pose(x):
                if x<=u[left]:return A
                if x>=u[right]:return B
                t=(x-u[left])/(u[right]-u[left])
                f=(x-u[left])/(pivot-u[left]) if x<pivot else (u[right]-x)/(u[right]-pivot)
                base = line[np.searchsorted(u,x)] if wide and j%2==0 else A+(B-A)*t
                q=np.clip(base+offset*(f*f*(3-2*f)),lo,hi)
                return follow_target(model,q,point(x))
            mid=pose(centre)
            if mid is None or not valid(mid):continue
            pts=line[left:right+1].copy()
            order=sorted(range(a,b+1),key=lambda k:abs(u[k]-centre))
            order+=list(range(a-1,left,-1))+list(range(b+1,right))
            for k in order:
                q=pose(u[k])
                if q is None or not valid(q):
                    stats[k]=stats.get(k,0)+1
                    break
                pts[k-left]=q
            else:
                if np.abs(np.diff(pts,axis=0)).max()>.165:continue
                gaps=problem_edges(pts,u[left:right+1],model,point,valid,.012)
                if gaps:continue
                line[left:right+1]=pts
                if report:report('restored',a,b,left,right,j)
                break
        else:
            if report:report('stalled',a,b,stats)
            continue
    return line


def repair_process(process, curve, model, valid, *, report=None):
    """Try narrow then wide changes. Keep the original parameter samples."""
    points=np.asarray(curve, dtype=float)
    length=np.r_[0., np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    if length[-1]<=0:
        return
    length/=length[-1]
    def point(t):
        return np.array([np.interp(t,length,c) for c in points.T])

    original=np.asarray(process['q7'],dtype=float)
    u=np.asarray(process['source_u'])
    if len(u)<3 or len(u)!=len(original) or np.any(np.diff(u)<=0):
        return
    if not problem_edges(original,u,model,point,valid):
        return
    q=arc_repair(original,u,model,point,valid,report=report)
    if problem_edges(q,u,model,point,valid):
        q=arc_repair(q,u,model,point,valid,attempts=2048,seed=543,
                     wide=True,report=report)
    if np.array_equal(q,original) or not all(valid(row) for row in q):
        return
    if problem_edges(q,u,model,point,valid,max_step=.004):
        return
    return dict(process,q7=q.tolist())
