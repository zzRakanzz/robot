"""A local correction for a rejected shared valve-off passage."""
import numpy as np
from transfers import checked_air


def repair_bridge(park_q, row, arm, clearance, duration, limit=120):
    """Return a new bridge hint. Recheck the entire trip and peer clock."""
    bridge=row['bridge']
    process=row['process']
    j=int(np.argmin(abs(np.asarray(process['source_u'])-bridge['u'])))
    points=np.array([park_q,*bridge['via'],process['q7'][j]],float)
    lo,hi=arm.axis_bounds.T
    revised=[]
    def passes(a,b):
        dt=duration(a,b)
        return dt is not None and np.isfinite(dt) and dt>0 and checked_air(a,b,dt,clearance)
    def detours():
        # Start with one axis. A local rail shift moves the whole assembly;
        # wrist rotation alone cannot clear a trapped elbow.
        for scale in [.002,.005,.012,.025]:
            for axis in [0,1,2,3,4,5,6]:
                for sign in [1,-1]:
                    yield sign*scale*np.eye(7)[axis]
        from scipy.stats import qmc
        for v in qmc.Sobol(7,seed=371).random_base2(7):
            yield .05*(v-.5)
    for a,b in zip(points,points[1:]):
        failed=[]
        def observe(q):
            v=clearance(q)
            if not v>=.001:
                failed.append(q)
            return v
        if not checked_air(a,b,duration(a,b),observe) or not checked_air(b,a,duration(b,a),observe):
            if not failed:
                return
            delta=b-a
            if not delta@delta:return
            f=np.clip((failed[0]-a)@delta/(delta@delta),.1,.9)
            for i,step in enumerate(detours()):
                if i>=limit:return
                q=a+delta*f+step
                if not ((lo<=q)&(q<=hi)).all() or not clearance(q)>=.001:
                    continue
                if all(passes(x,y) for x,y in ((a,q),(q,b),(b,q),(q,a))):
                    revised.append(q.tolist())
                    break
            else:return
        revised.append(b.tolist())
    if len(revised)==len(points)-1:return
    return dict(row,bridge=dict(bridge,via=revised[:-1]))
