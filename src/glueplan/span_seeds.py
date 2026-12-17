"""Rank entry postures against the entire curve, including its far end."""
import numpy as np


def span_seeds(paths, curves, arms, *, limit=3):
    """Rank by worst knot distance after a common admissible rail shift.

    A centred longitudinal interval equalizes the axial extreme errors.
    Scores use the resulting full 3D residuals, before actual IK and checking.
    """
    pools={k:[] for k in curves}
    for robot,path in paths.items():
        times=np.asarray(path['time_s'])
        air=np.zeros(len(times),bool)
        for e in path['events']:
            if e['phase'] in ('air','enter','exit'):
                air |= (times>=e['start']) & (times<=e['end'])
        indices=np.flatnonzero(air)
        if not len(indices):
            continue
        q=np.asarray(path['q7'],float)[indices]
        for (rid,tool),arm in arms.items():
            if rid!=robot:
                continue
            p=np.array([arm.process_point(x)[0] for x in q])
            axis=arm.point_and_jacobian(q[0])[2][:,0]
            lo,hi=arm.axis_bounds[0]
            for key,curve in curves.items():
                c=np.asarray(curve,float)
                axial=c@axis
                delta=((.5*(axial.min()+axial.max())-p@axis)/(axis@axis or 1.)).clip(lo-q[:,0],hi-q[:,0])
                moved=p+delta[:,None]*axis
                worst=np.zeros(len(q))
                for target in c:
                    worst=np.maximum(worst,np.linalg.norm(moved-target,axis=1))
                scores=worst+.1*abs(delta)
                keep=[]
                for i in np.argsort(scores):
                    if len(keep)>=limit:
                        break
                    x=q[i].copy()
                    x[0]=np.clip(x[0]+delta[i],lo,hi)
                    if any(np.linalg.norm(x-y)<.24 for y in keep):
                        continue
                    keep.append(x)
                    goal=int(np.argmin(np.linalg.norm(c-moved[i],axis=1)))
                    pools[key].append(dict(robot=robot,tool=tool,index=int(indices[i]),
                        goal=goal,q=x.tolist(),score=float(scores[i]),span_m=float(worst[i])))
    return {k:sorted(v,key=lambda s:s['score']) for k,v in pools.items()}
