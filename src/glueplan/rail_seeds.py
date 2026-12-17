"""Transfer poses found in the current solve along a registered linear rail."""
import numpy as np


def rail_seeds(states, tcp, goals, *, travel, direction, available,
               travel_weight=.04, separation=.3, limit=3, radius=.65, nearest_if_empty=False):
    """Rank candidate seeds for one arm and one nozzle, separately per goal.

    states[:,0] uses metres. direction is world translation per metre of
    rail displacement. available excludes stops that would interrupt a bead.
    The returned indices reference the current run. No route is certified.
    """
    q, p, g, v = [np.asarray(x, float) for x in (states, tcp, goals, direction)]
    ok = np.asarray(available)
    lo, hi = travel
    if (q.ndim != 2 or q.shape[1] < 1 or p.shape != (len(q),3)
            or g.ndim != 2 or g.shape[1] != 3 or v.shape != (3,)
            or ok.shape != (len(q),) or ok.dtype.kind != 'b'
            or not all(np.isfinite(x).all() for x in (q,p,g,v,travel))
            or lo > hi or (q[:,0] < lo).any() or (q[:,0] > hi).any()
            or not np.isfinite([travel_weight,separation,radius]).all()
            or min(travel_weight,separation,radius) < 0 or limit < 1):
        raise ValueError("Invalid rail registration, samples or search parameters")
    norm2 = v @ v
    if not norm2 and lo < hi:
        raise ValueError("Movable rail needs a displacement direction")
    rows = []
    remote = None
    for j, target in enumerate(g):
        delta = ((target-p) @ v / (norm2 or 1.)).clip(lo-q[:,0], hi-q[:,0])
        gap = np.linalg.norm(p + delta[:,None]*v - target,axis=1)
        scores = gap + travel_weight * abs(delta)
        if nearest_if_empty and not rows and ok.any():
            i=int(np.argmin(np.where(ok,scores,np.inf)))
            if remote is None or scores[i]<remote['score']:
                remote=dict(score=float(scores[i]),gap_m=float(gap[i]),index=i,
                            goal=j,displacement_m=float(delta[i]),distant=True)
        chosen = []
        for i in np.argsort(np.where(ok,scores,np.inf),kind="stable"):
            if not ok[i] or scores[i] > radius:
                break
            if any(np.linalg.norm(q[i]-q[k]) < separation for k in chosen):
                continue
            chosen.append(i)
            rows.append(dict(score=float(scores[i]), gap_m=float(gap[i]),
                             index=int(i), goal=j, displacement_m=float(delta[i])))
            if len(chosen) >= limit:
                break
    if not rows and remote is not None:
        return [remote]
    return sorted(rows,key=lambda x:x['score'])


def follow_target(arm, seed, target, *, tolerance_m=.00005, iterations=24):
    """Bounded position IK for a virtual TCP. Caller checks the swept arm."""
    from scipy.optimize import lsq_linear
    lo, hi = np.asarray(arm.axis_bounds, float).T
    x = np.asarray(seed, float)
    goal = np.asarray(target, float)
    if (x.shape != lo.shape or goal.shape != (3,) or not np.isfinite(x).all()
            or not np.isfinite(goal).all() or (x < lo).any() or (x > hi).any()
            or not np.isfinite(tolerance_m) or tolerance_m <= 0):
        raise ValueError("Invalid bounded IK request")
    moving = hi > lo
    for step in range(iterations + 1):
        point, _, J, _ = arm.point_and_jacobian(x)
        e = goal-point
        if np.linalg.norm(e) < tolerance_m:
            return x
        if step == iterations or not moving.any():
            return None
        A = J[:,moving]
        dx = np.linalg.lstsq(A,e,rcond=1e-7)[0]
        lower, upper = (lo-x)[moving], (hi-x)[moving]
        if (dx < lower).any() or (dx > upper).any():
            dx = lsq_linear(A,e,bounds=(lower,upper),method='bvls').x
        x = x.copy()
        x[moving] += dx/max(1.,abs(dx).max()/.1)
        x = np.clip(x,lo,hi)
