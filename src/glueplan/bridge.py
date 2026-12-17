"""Propose gun-off transfer poses by sequencing rail, arm and wrist motion."""
import numpy as np


def timed_anchors(path, process, speeds, *, limit=9):
    """Propose diverse air-to-stroke links by the slowest moving axis.

    Times are lower bounds only. The caller must validate the entire trip.
    """
    from scipy.spatial import cKDTree
    rates=np.asarray(speeds,float)
    if rates.shape!=(7,) or not np.isfinite(rates).all() or np.any(rates<=0):
        raise ValueError('Seven positive registered axis speeds required')
    if limit<=0:return []
    times=np.asarray(path['time_s'])
    active=np.zeros(len(times),bool)
    for e in path['events']:
        if e['phase'] in ('air','enter','exit'):
            active|=(times>=e['start'])&(times<=e['end'])
    indices=np.flatnonzero(active)
    if not len(indices):return []
    air=np.asarray(path['q7'])[indices]/rates
    stroke=np.asarray(process['q7'])/rates
    gaps,j=cKDTree(stroke).query(air,p=np.inf)
    keep=[]
    for i in np.argsort(gaps,kind='stable'):
        if gaps[i]<=1e-10:continue
        if any(np.max(abs(air[i]-air[k]))<.05 and
               np.max(abs(stroke[j[i]]-stroke[j[k]]))<.05 for k in keep):
            continue
        keep.append(i)
        if len(keep)==limit:break
    return [dict(index=int(indices[i]),via=[],u=float(process['source_u'][j[i]]),
                 lower_bound_s=float(gaps[i])) for i in keep]


def staged_bridges(start, end, bounds, *, group_ends=(1,4,7)):
    """Yield distinct bounded posture proposals. Each leg needs motion checks."""
    a,b=np.asarray(start,float),np.asarray(end,float)
    lo,hi=np.asarray(bounds,float).T
    if a.shape!=b.shape or a.shape!=lo.shape or not np.isfinite([a,b]).all():
        raise ValueError('Invalid endpoints')
    if not (np.all(lo<=np.minimum(a,b)) and np.all(np.maximum(a,b)<=hi)):
        raise ValueError('Endpoint outside bounds')
    edges=(0,*group_ends)
    if edges[-1]!=len(a) or any(x>=y for x,y in zip(edges,edges[1:])):
        raise ValueError('Invalid joint groups')
    seen={tuple(a),tuple(b)}
    for lead,lag in ((.85,.15),(1.,0.),(.65,.35)):
        for l,h in zip(edges,edges[1:]):
            for first,other in ((lead,lag),(lag,lead)):
                w=np.full(len(a),other)
                w[l:h]=first
                q=np.clip(a+w*(b-a),lo,hi)
                key=tuple(np.round(q,12))
                if key not in seen and min(np.linalg.norm(q-a),np.linalg.norm(q-b))>1e-8:
                    seen.add(key)
                    yield q
