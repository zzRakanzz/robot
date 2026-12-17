"""Retarget a turning approach found in the current station's own dry motions."""
from itertools import groupby
import numpy as np


def sweep_segments(path):
    """Find a coupled carriage/shoulder turn with the distal joints fixed."""
    q=np.asarray(path['q7'],float)
    if q.ndim!=2 or q.shape[1]!=7:
        return
    indices={t:i for i,t in enumerate(path['time_s'])}
    for e in path['events']:
        if e['phase'] not in ('air','enter','exit'):
            continue
        if e['start'] not in indices or e['end'] not in indices:
            continue
        a,b=(indices[e[k]] for k in ('start','end'))
        for _,group in groupby(range(a,b+1),key=lambda j:tuple(q[j,2:])):
            ids=list(group)
            if len(ids)<5 or np.ptp(q[ids,0])<.10:
                continue
            # Search from the outside of the turn. Keep the original dry
            # knot just before the sweep as a branching point.
            if abs(q[ids[0],1])<abs(q[ids[-1],1]):
                ids.reverse()
            change=q[ids[-1],1]-q[ids[0],1]
            if abs(change)<.5 or np.any(change*np.diff(q[ids,1])<0):
                continue
            anchor=ids[0]+(1 if ids[0]>ids[-1] else -1)
            if a<=anchor<=b:
                yield anchor,q[ids]


def crossing(arm,q,y):
    chain=arm.transforms(q)
    a,b=(chain[k][:3,:3]@arm.pivots[k]+chain[k][:3,3] for k in (3,4))
    if abs(b[1]-a[1])<1.e-9:
        return None
    f=(y-a[1])/(b[1]-a[1])
    if not 0.<=f<=1.:
        return None
    return float(a[0]+f*(b[0]-a[0]))


def sweep_entry(path,modes,arm,clearance,*,plane_y,budget,margin=.001):
    """Shift the turn by the forearm crossing difference, then adjust the wrist.

    plane_y is an estimate on the near side of the current body. It is used
    for proposing motions only. The caller qualifies every returned edge.
    """
    if budget<=0 or not arm.rail_sign or not modes:
        return None,0
    lo,hi=np.asarray(arm.axis_bounds,float).T
    if len(lo)!=7 or not np.isfinite(plane_y):
        return None,0
    seen={}
    class Spent(Exception):
        pass
    def free(q):
        if not np.isfinite(q).all() or np.any(q<lo) or np.any(q>hi):
            return False
        k=tuple(q)
        if k not in seen:
            if len(seen)>=budget:
                raise Spent
            seen[k]=bool(clearance(q)>=margin)
        return seen[k]
    def leg(a,b):
        return all(free(a+(b-a)*u) for u in (.5,.125,.875,.25,.75,.02,.98))
    def candidates():
        for anchor,sweep in sweep_segments(path):
            old=crossing(arm,sweep[-1],plane_y)
            if old is None:
                continue
            for idx,m in enumerate(modes):
                if m.get('tool')!=modes[0].get('tool'):
                    continue
                proc=m['process']
                for k in (len(proc['q7'])-1,0):
                    q=np.asarray(proc['q7'][k],float)
                    new=crossing(arm,q,plane_y)
                    if new is None or abs(new-old)<.10:
                        continue
                    delta=(new-old)/arm.rail_sign
                    yield anchor,sweep,idx,k,q,delta
    try:
        for anchor,sweep,idx,k,goal,delta in candidates():
            start=np.asarray(path['q7'][anchor],float)
            end=sweep[-1].copy()
            end[0]=np.clip(end[0]+delta,lo[0],hi[0])
            if not free(end) or not leg(end,goal):
                continue
            phase=(sweep[:,1]-sweep[0,1])/(sweep[-1,1]-sweep[0,1])
            # Leave the goal-side crossing fixed while moving the bend
            # away from the frame. Respect the carriage stops throughout.
            radius=min((hi[0]-lo[0])*.2,abs(delta)*.75)
            pitch=min(.04,radius/4)
            if pitch<=0:
                continue
            for extra in np.arange(0.,radius+1.e-9,pitch):
                track=sweep.copy()
                shift=delta+np.sign(delta)*extra*np.minimum(1.,2*(1.-phase))
                track[:,0]=np.clip(track[:,0]+shift,lo[0],hi[0])
                # A late obstruction needs more carriage room first.
                if any(not free(q) for q in track[::-1] if abs(q[0]-lo[0])>1.e-8 and abs(q[0]-hi[0])>1.e-8):
                    continue
                clipped=np.flatnonzero((track[:,0]==lo[0])|(track[:,0]==hi[0]))
                release=phase[clipped[-1]] if len(clipped) else 0.
                taper=np.clip(1.-(phase-release)/.20,0.,1.)
                taper[-1]=0.
                for wrist in (0.,-.08,.08,-.16,.16,-.24,.24,-.32,.32):
                    nodes=track.copy()
                    nodes[:,5]+=wrist*taper
                    if not all(free(q) for q in nodes):
                        continue
                    if not all(leg(a,b) for a,b in zip([start,*nodes[:-1]],nodes)):
                        continue
                    mode=modes[idx]
                    hit=dict(method='opening_sweep',joined=True,closest=0.,escapes=0,
                             task=mode['task'],mode_index=idx,process_index=k,index=anchor,
                             calls=len(seen),rail_offset_m=float(delta),bend_m=float(extra),
                             wrist_offset_rad=wrist,bridge=dict(index=anchor,via=nodes.tolist(),
                             u=mode['process']['source_u'][k]))
                    return hit,len(seen)
    except Spent:
        pass
    return None,len(seen)



def body_sweep_entry(path, modes, arm, clearance, geometry, budget, margin):
    if next(sweep_segments(path),None) is None:
        return None,0
    geometry.ensure_body()
    vertices={id(b.vertices):b.vertices for b in geometry.full_geometry.vehicle}
    if not vertices:
        return None,0
    lo=min(v[:,1].min() for v in vertices.values())
    hi=max(v[:,1].max() for v in vertices.values())
    center=(lo+hi)/2
    plane=center+np.sign(arm.base_zero[1,3]-center)*.4*(hi-lo)
    return sweep_entry(path,modes,arm,clearance,plane_y=plane,budget=budget,margin=margin)
