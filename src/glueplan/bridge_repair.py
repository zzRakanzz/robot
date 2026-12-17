"""Repair failed air edges locally while retaining the rest of the corridor."""
from math import ceil
import numpy as np


def repair_bridge(nodes, bounds, clearance, duration, *, margin=.001, budget=500,
                  radii=(.018,.045,.1,.2), on_failure=None):
    """Insert lateral moves only around an obstructed interval.

    The caller must recheck the final path including its return and peers.
    """
    lo,hi=np.asarray(bounds,float).T
    points=np.asarray(nodes,float)
    if (points.ndim!=2 or len(points)<2 or points.shape[1]!=len(lo)
            or not np.isfinite(points).all() or np.any(points<lo) or np.any(points>hi)):
        raise ValueError('Invalid bridge or axis bounds')
    seen={}
    def free(x):
        key=tuple(x)
        if key not in seen:
            if len(seen)>=budget:
                return False
            seen[key]=bool(clearance(x)>=margin)
        return seen[key]
    def grid(a,b):
        d=abs(b-a)
        n=max(2,ceil(duration(a,b)/.025),ceil(d[0]/.004),ceil(max(d[1:])/.01))
        return a+np.linspace(0.,1.,n+1)[:,None]*(b-a)
    if not all(free(x) for x in points):
        return None
    result=[points[0]]
    for index,(a,b) in enumerate(zip(points,points[1:])):
        line=grid(a,b)
        ok=np.array([free(x)for x in line])
        if ok.all():
            result.append(b)
            continue
        if len(seen)>=budget:
            return None
        blocked=np.flatnonzero(~ok)
        if on_failure:
            on_failure(index,len(line),blocked.tolist())
        # Bracket the obstruction between known clear samples.
        left=max(0,blocked[0]-max(2,len(line)//6))
        right=min(len(line)-1,blocked[-1]+max(2,len(line)//6))
        u,v=line[left],line[right]
        centre=line[blocked[len(blocked)//2]]
        replacement=None
        for radius in radii:
            for direction in np.vstack((np.eye(len(lo)),-np.eye(len(lo)))):
                mid=np.clip(centre+radius*direction,lo,hi)
                if len(seen)>=budget:
                    return None
                if not free(mid):
                    continue
                if not all(free(mid+f*(end-mid))for f in (.5,.25,.75)for end in (u,v)):
                    continue
                if all(free(x)for end in (u,v)for x in grid(mid,end)):
                    replacement=[*([u] if left else []),mid,*([v] if right<len(line)-1 else []),b]
                    break
            if replacement:
                break
        if not replacement:
            return None
        result.extend(replacement)
    return np.asarray(result).tolist()
