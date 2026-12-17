"""Recover a local loss of clearance along an ordered Cartesian curve."""
import numpy as np
from .rail_seeds import follow_target


def continue_curve(arm, targets, start, seed, clearance, *, margin=.001,
                   radii=(.016,.04,.085,.14), max_step=.17, clearance_cap=np.inf):
    """Track in both directions from a local seed, repairing individual knots.

    clearance(q) returns signed distance in metres. The result contains
    node-level candidates only. Check swept motion and speeds separately.
    The seed can itself be a rejected pose at a known bottleneck.
    """
    points = np.asarray(targets, float)
    if not 0 <= start < len(points) or margin < 0 or max_step <= 0:
        raise ValueError('Invalid seed index, margin or step')
    lo, hi = np.asarray(arm.axis_bounds).T
    path = {}
    repairs = []
    order = [start, *range(start-1, -1, -1), *range(start+1, len(points))]
    for i in order:
        prev = seed if i == start else path[i+1 if i < start else i-1]
        q = follow_target(arm, prev, points[i])
        if q is None:
            return dict(failed=i, visited=len(path), reason='ik', repairs=repairs)
        if not ((i == start or np.max(abs(q-prev)) <= max_step) and clearance(q) >= margin):
            J = arm.point_and_jacobian(q)[2]
            P = np.eye(len(q)) - np.linalg.pinv(J) @ J
            selected=None
            for radius in radii:
                candidates=[]
                for v in P:
                    norm = np.linalg.norm(v)
                    if norm < .05:
                        continue
                    for sign in (-1,1):
                        x = np.clip(q + sign * radius * v / norm, lo, hi)
                        y = follow_target(arm, x, points[i])
                        if y is None or (i != start and np.max(abs(y-prev)) > max_step):
                            continue
                        candidates.append((.02*np.linalg.norm(y-prev),len(candidates),y))
                # Evaluate lowest displacement first. Even perfect clearance
                # cannot overcome the displacement cost past this bound.
                best=None
                for penalty,rank,y in sorted(candidates):
                    bound=(min(clearance_cap-margin,.012)-penalty,-rank)
                    if best is not None and bound<=best:
                        break
                    gap=clearance(y)
                    if gap>=margin:
                        score=(min(gap-margin,.012)-penalty,-rank)
                        if best is None or score>best:
                            best=score
                            selected=y
                if selected is not None:
                    break
            if selected is None:
                return dict(failed=i, visited=len(path), reason='no_local_step', repairs=repairs)
            q = selected
            repairs.append(i)
        path[i] = q
    return dict(failed=None, visited=len(path), repairs=repairs,
                q7=[path[i].tolist() for i in range(len(points))])


def refine_failed_edges(arm, progress, knots, failures, target_at, clearance,
                        *, margin=.001, max_step=.17, clearance_cap=np.inf):
    """Insert one corrected knot in each failed interval of a sampled curve.

    failures maps a zero-based edge index to failed local fractions.
    The caller must re-time the curve and recheck both new edges.
    """
    if len(progress) != len(knots) or not len(knots) or not np.all(np.diff(progress)>0):
        raise ValueError('Expected strictly increasing progress at every knot')
    if any(not 0 <= i < len(knots)-1 for i in failures):
        raise ValueError('Failure outside path')
    out = [(progress[0], knots[0])]
    for i, (x, y) in enumerate(zip(knots, knots[1:])):
        if i in failures:
            fractions = np.asarray(failures[i],float)
            if not fractions.size or not np.all((fractions>0) & (fractions<1)):
                raise ValueError('Only interior samples can be refined')
            f = float(np.median(fractions))
            u = progress[i] + f*(progress[i+1]-progress[i])
            q = x + f*np.subtract(y,x)
            v = continue_curve(arm, [target_at(u)], 0, q, clearance,
                               margin=margin, radii=(.005,.012,.023,.04,.08),
                               clearance_cap=clearance_cap)
            if v['failed'] is not None:
                return dict(failed=i, reason=v['reason'])
            mid = v['q7'][0]
            if any(np.max(abs(np.subtract(mid,k)))>max_step for k in (x,y)):
                return dict(failed=i, reason='step_limit')
            out.append((u,mid))
        out.append((progress[i+1],y))
    return dict(failed=None, u=[p for p,_ in out], q7=[q for _,q in out])


def repair_curve(arm, progress, knots, target_at, clearance, check_edge, *,
                 margin=.001, rounds=4, max_step=.17, clearance_cap=np.inf):
    """Refine sampled, static, edge-local failures until all edges pass.

    check_edge(u0,u1,q0,q1) must recompute timing and sample both endpoints.
    It returns (duration_seconds, failed_fractions). Raise on timing failure.
    Only unchanged edges within this invocation reuse evidence. Dynamic
    peer checks require the resulting schedule and are never cached here.
    """
    u = list(progress)
    q = np.asarray(knots, dtype=float).tolist()
    if len(u) < 2 or len(u) != len(q) or not np.all(np.diff(u)>0) or rounds < 0:
        raise ValueError('Expected an ordered nonempty edge set and a repair budget')
    cache = {}
    history = []
    for iteration in range(rounds+1):
        failed = {}
        durations = []
        for i, (x,y) in enumerate(zip(q,q[1:])):
            key = (u[i],u[i+1],tuple(x),tuple(y))
            if key not in cache:
                dt, samples = check_edge(u[i],u[i+1],x,y)
                samples = tuple(samples)
                if not np.isfinite(dt) or dt <= 0 or not all(0<=f<=1 for f in samples):
                    raise ValueError('Invalid duration or failed fraction')
                cache[key] = dt,samples
            dt,samples = cache[key]
            durations.append(dt)
            if samples:
                failed[i] = samples
        history.append(dict(edges=len(durations), rejected=len(failed),
                            samples=sum(map(len,failed.values())), checked=len(cache)))
        if not failed:
            return dict(failed=None, u=u, q7=q, durations_s=durations, history=history)
        for i,samples in failed.items():
            if 0 in samples or 1 in samples:
                return dict(failed=i, reason='knot', history=history)
        if iteration == rounds:
            return dict(failed=min(failed), reason='budget', history=history)
        revised = refine_failed_edges(arm,u,q,failed,target_at,clearance,
                                      margin=margin,max_step=max_step,clearance_cap=clearance_cap)
        if revised['failed'] is not None:
            return dict(revised,history=history)
        u,q = revised['u'],revised['q7']
