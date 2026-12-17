"""Compare air-search policies on synthetic joint-space barriers.

Print CSV to stdout. The analytic barrier check is independent of the
planner's sampling. This is not a vehicle benchmark.
"""
import csv
import sys
import numpy as np
from glueplan.frontiers import extend_air_frontiers
from glueplan.pose_ranking import OnlineAirRanker


class Arm:
    axis_bounds=np.tile([-1.,1.],(7,1))
    def point_and_jacobian(self,q):
        return np.zeros(3),np.array([0.,0.,1.]),np.eye(3,7),np.zeros((3,7))


def crosses(a,b,axis,width):
    """Line segment meets the open rectangular obstruction."""
    lo,hi=0.,1.
    for j,bound in ((0,.03),(axis,width)):
        d=b[j]-a[j]
        if d==0:
            if abs(a[j])>=bound:
                return False
        else:
            t,u=sorted(((-bound-a[j])/d,(bound-a[j])/d))
            lo,hi=max(lo,t),min(hi,u)
    return lo<hi


def run(seed,axis,width,lateral,net,online_check):
    def free(q):
        return abs(q[0])>.03 or abs(q[axis])>=width
    checks=0
    def clear(a,b):
        nonlocal checks
        checks+=1
        return not crosses(a,b,axis,width)
    start=[-.11]+[0.]*6
    end=[.11]+[0.]*6
    row=extend_air_frontiers([start],[end],arm=Arm(),weights=OnlineAirRanker() if net else None,
        check_static=free,budget=1400,lateral=lateral,seed=seed,
        edge_clear=clear if online_check else None)
    checked=row['joined'] and not any(crosses(a,b,axis,width)
        for path in row['paths'] for a,b in zip(path,path[1:]))
    return row['joined'],checked,row['calls'],row['escapes'],checks


if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['seed','axis','width','detour','network','online_check','sampled','continuous','queries','escapes','edge_checks'])
    for seed in (299,411):
        for axis in (1,2,3):
            for width in (.04,.08):
                for net in (False,True):
                    for lateral in (False,True):
                        for online_check in (False,True):
                            args=seed,axis,width,lateral,net,online_check
                            out.writerow([*args,*run(*args)])
