"""Rank local transfer proposals from this station's connected motion samples."""
import numpy as np

def transfer_sites(points, positions, recommendation, *, neighbors=6):
    """Return proposals for all nonempty (robot, outlet) banks in score order.

    positions maps each key to an N x 3 array of virtual targets in metres.
    Indices refer to the caller's own prefix bank. No geometry verdict is inherited.
    """
    curve = np.asarray(points, float)
    if (curve.ndim != 2 or curve.shape[1]!=3 or len(curve)<2 or
            not np.isfinite(curve).all() or neighbors < 1):
        raise ValueError("Expected a finite 3-D curve and positive neighbor count")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0),axis=1))]
    if not arc[-1]>0:
        raise ValueError("Zero-length task")
    tangents = np.diff(curve,axis=0)[np.diff(arc)>0]
    tangents /= np.linalg.norm(tangents,axis=1)[:,None]
    sites = (0,len(curve)-1,int(np.argmin(abs(arc-.5*arc[-1]))))
    result=[]
    for (robot,tool), raw in positions.items():
        bank=np.asarray(raw,float)
        if bank.size==0:
            continue
        if bank.ndim!=2 or bank.shape[1]!=3 or not np.isfinite(bank).all():
            raise ValueError("Invalid virtual target bank")
        p=1. if recommendation is None else float(recommendation['preference_probabilities'][tool])
        if not 0<=p<=1:
            raise ValueError("Invalid outlet probability")
        style=None if recommendation is None else recommendation['relative_strategy_by_tool'][tool]
        for site in dict.fromkeys(sites):
            move=curve[site]-bank
            distance=np.linalg.norm(move,axis=1)
            order=np.argsort(distance,kind='stable')[:neighbors]
            miss=np.zeros(len(order))
            if style is not None and site in (0,len(curve)-1):
                forward=site==0
                pred=style['approach' if forward else 'retreat']
                v=move[order] if forward else -move[order]
                tangent=tangents[0] if forward else tangents[-1]
                d=np.maximum(distance[order],1.e-10)
                cosine=v@tangent/d
                miss=np.minimum(4.,np.hypot((cosine-pred['cos'])/.25,
                                    np.log(d/arc[-1])-pred['log_ratio']))
                miss[distance[order]<1.e-10]=0.
            # Learned preferences are bounded so that low-ranked tools survive.
            cost=distance[order]/arc[-1]+.12*(1-p)+.025*miss
            for i,j in enumerate(order):
                result.append((float(cost[i]),robot,tool,site,int(j)))
    return sorted(result)


def return_splices(reference, available, cycle, lead_end, *, tolerance=1.e-10):
    """Find equal outbound/return poses on a registered, dry reference path.

    Each result is (reference index, first cycle index, last cycle index).
    The symmetric prefix must already have been verified in both directions.
    The caller supplies the guard for shared occupancy and gun transitions.
    """
    a,b=np.asarray(reference,float),np.asarray(cycle,float)
    mask=np.asarray(available,bool)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or
            mask.shape!=(len(a),) or not 0<=lead_end<(len(b)-1)/2 or
            not np.isfinite(a).all() or not np.isfinite(b).all() or
            not 0<=tolerance<=1.e-9):
        raise ValueError("Invalid reference, tolerance or return segment")
    if not np.allclose(b[:lead_end+1],b[::-1][:lead_end+1],atol=tolerance,rtol=0):
        raise ValueError("Return prefix differs from entry")
    indices=np.flatnonzero(mask)
    if not len(indices):return []
    # One sorted axis narrows the lookup. All axes must match.
    axis=int(np.argmax(np.ptp(a[indices],axis=0)))
    idx=indices[np.argsort(a[indices,axis],kind='stable')]
    values=a[idx,axis]
    keys=b[:lead_end+1,axis]
    lo=np.searchsorted(values,keys-tolerance)
    hi=np.searchsorted(values,keys+tolerance,side='right')
    out=[]
    for i in range(lead_end,-1,-1):
        group=idx[lo[i]:hi[i]]
        if not len(group):continue
        matches=(np.max(abs(a[group]-b[i]),axis=1)<=tolerance)&(np.max(abs(a[group]-b[-1-i]),axis=1)<=tolerance)
        for j in group[matches]:
            out.append((int(j),i,len(b)-1-i))
    return out


def rank_entry_modes(distances, preferences=None, *, prior_span_m=.03):
    """Choose one seed per (arm, outlet), then rank by distance and prior.

    distances contains (robot, outlet, prefix_id, nearest_distance_m).
    preferences maps each outlet to a probability from the tool-direction
    model. Return (cost_m, robot, outlet, prefix_id). Keep the caller's
    order for ties and all eligible outlets for later geometry checks.
    """
    if not np.isfinite(prior_span_m) or prior_span_m < 0:
        raise ValueError("Invalid prior span")
    selected = {}
    for robot, outlet, prefix, distance in distances:
        p = 1. if preferences is None else float(preferences[outlet])
        if not 0 <= p <= 1 or not np.isfinite(distance) or distance < 0:
            raise ValueError("Invalid probability or distance")
        score = float(distance) + prior_span_m * (1. - p)
        key = (robot, outlet)
        if key not in selected or score < selected[key][0]:
            selected[key] = (score, robot, outlet, prefix)
    return sorted(selected.values(), key=lambda row: row[0])


def opposite_entry_seed(axes, *, source_origin, target_origin, source_sign,
                        target_sign, joint_signs, limits, home):
    """Transport an approach between registered parallel longitudinal rails.

    axes contains rail position followed by joint angles, starting at rest.
    The target's first pose is its own home. The caller registers a mapping
    of joint signs for corresponding mechanisms. A missing longitudinal
    position is not saturated to an end stop. No process targets are moved.
    This is an IK seed only. Check every subsequent motion in the target CAD.
    """
    path = np.asarray(axes, dtype=float)
    signs = np.asarray(joint_signs, dtype=float)
    bounds = np.asarray(limits, dtype=float)
    origin = np.asarray(home, dtype=float)
    if (path.ndim != 2 or len(path) < 2 or path.shape[1] < 2
            or signs.shape != (path.shape[1]-1,)
            or origin.shape != (path.shape[1],)
            or bounds.shape != (path.shape[1], 2)
            or not all(np.isfinite(v).all() for v in
                       (path, bounds, origin, source_origin, target_origin))
            or source_sign not in (-1, 1) or target_sign not in (-1, 1)
            or not np.all(np.abs(signs) == 1)
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError("Invalid rail registration or joint correspondence")
    mapped = path.copy()
    mapped[:, 0] = (source_origin + source_sign*path[:, 0] - target_origin)/target_sign
    mapped[:, 1:] *= signs
    mapped[0] = origin
    if (np.any(mapped < bounds[:, 0] - 1e-10)
            or np.any(mapped > bounds[:, 1] + 1e-10)):
        return None
    return np.clip(mapped, *bounds.T)


def transfer_curve_seed(source_xyz, source_axes, target_xyz, *, reverse_seed=False):
    """Interpolate a donor motion by normalized arc length in either direction.

    Only the donor can reverse. The target row order never changes. Returns
    joint seeds and a discrepancy in metres for ranking before IK. The donor
    and target must already be in the same registered station coordinates.
    """
    xyz = np.asarray(source_xyz, float)
    q = np.asarray(source_axes, float)
    target = np.asarray(target_xyz, float)
    if (q.ndim != 2 or not q.shape[1] or xyz.shape != (len(q), 3)
            or target.ndim != 2 or target.shape[1] != 3
            or not all(np.isfinite(v).all() for v in (xyz, q, target))):
        raise ValueError("Invalid motion template")
    def progress(points):
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if length[-1] <= 0:
            raise ValueError("Zero-length motion")
        return length / length[-1]
    src = progress(xyz)
    dst = progress(target)
    if reverse_seed:
        dst = 1.-dst
    repeated = np.diff(src) == 0
    if np.any(repeated & np.any(np.diff(q, axis=0) != 0, axis=1)):
        raise ValueError("In-place rotation needs a separate motion segment")
    def sample(values):
        return np.column_stack([np.interp(dst, src, column) for column in values.T])
    error = np.linalg.norm(sample(xyz) - target, axis=1)
    return sample(q), float(.45*error.max() + .55*error.mean())


def repair_trace(points, axes, *, project, blocked, propose, step_m=.016,
                 spans_m=(.075,.16,.32), rounds=7):
    """Refine joint motion near a rejected sample while retaining process points.

    project(q, xyz) recomputes the axes for the supplied (unchanged) targets.
    blocked(i, q) checks an individual pose. propose(i, q) yields axis
    increments in preference order. Check the whole trace before returning
    it. Approach, return, timing and multi-arm checks remain separate.
    """
    pts = np.asarray(points, float)
    path = np.array(axes, dtype=float, copy=True)
    if (path.ndim != 2 or len(path) < 2 or pts.shape != (len(path), 3)
            or not np.isfinite(path).all() or not np.isfinite(pts).all()
            or not np.isfinite(step_m) or step_m <= 0 or rounds < 0
            or not len(spans_m) or any(not np.isfinite(v) or v <= 0 for v in spans_m)):
        raise ValueError("Invalid trace or recovery radius")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if arc[-1] <= 0:
        raise ValueError("Zero-length task")
    count = min(len(path), max(2, int(np.ceil(arc[-1]/step_m))+1))
    sites = set(np.searchsorted(arc, np.linspace(0., arc[-1], count)).tolist())
    sites.add(len(path)-1)
    corrections = []
    def failures(ids, q):
        return [i for i in ids if blocked(i, q[i])]
    for iteration in range(rounds+1):
        bad = failures(sorted(sites), path)
        if not bad:
            bad = failures([i for i in range(len(path)) if i not in sites], path)
            if not bad:
                return path, corrections
            sites.update(bad)
        if iteration == rounds:
            break
        bad_set = set(bad)
        # Repair the centre of the longest connected group of failed tests.
        groups = [[]]
        for i in sorted(sites):
            if i in bad_set:
                groups[-1].append(i)
            elif groups[-1]:
                groups.append([])
        group = max(groups, key=len)
        pivot = group[len(group)//2]
        best = None
        for delta in propose(pivot, path[pivot].copy()):
            for span in spans_m:
                dist = np.abs(arc-arc[pivot])/span
                ids = np.flatnonzero(dist < 1.)
                probe = np.array(sorted(sites.intersection(ids.tolist())), int)
                def revised(index):
                    u = dist[index]
                    weights = (1.-u)**2*(1.+2.*u)
                    return project(path[index]+weights[:, None]*delta, pts[index])
                sample = revised(probe)
                if not np.isfinite(sample).all():
                    continue
                residual = []
                for i, q in zip(probe, sample):
                    if blocked(int(i), q):
                        if i not in bad_set or i == pivot:
                            break
                        residual.append(i)
                else:
                    gain = len(bad_set.intersection(probe.tolist()))-len(residual)
                    if best is None or gain > best[0]:
                        trial = revised(ids)
                        if np.isfinite(trial).all():
                            best = gain, ids, trial, span
                    if best and best[0] == len(bad):
                        break
            if best and best[0] == len(bad):
                break
        if best is None:
            break
        gain, ids, trial, span = best
        path[ids] = trial
        corrections.append(dict(sample=int(pivot), radius_m=float(span), removed=int(gain)))
    return None, corrections


def merge_dry_returns(cycles):
    """Select dry cuts for one arm with one rigid applicator.

    When outlets differ, the caller must establish that both have the same
    fixture geometry and a dry change at a shared pose is permitted.

    cycles maps each task ID to (times, axes, dispensing, last_prefix_index).
    q[:last_prefix_index+1] is retraced on the return leg. Use exactly
    matching poses only. Each output slice includes both endpoints, so skip
    the last sample of every nonfinal slice when concatenating. Reschedule
    and check peers on the new clock before accepting the result.
    """
    if not cycles:
        raise ValueError("Empty transfer group")
    records = []
    for key, (times, axes, gun, head) in cycles.items():
        t, q = np.asarray(times, float), np.asarray(axes, float)
        on = np.asarray(gun, bool)
        if (q.ndim != 2 or not q.shape[1] or t.shape != (len(q),)
                or on.shape != t.shape or not isinstance(head, (int, np.integer))
                or not 0 <= head < (len(q)-1)/2 or not np.isfinite(q).all()
                or not np.isfinite(t).all() or not (np.diff(t) > 0).all()
                or on[:head+1].any() or on[::-1][:head+1].any()
                or np.count_nonzero(np.diff(on)) != 2
                or not np.array_equal(q[:head+1], q[::-1][:head+1])):
            raise ValueError("Expected one process and a retraced dry prefix")
        if records and not np.array_equal(records[0][2], q[0]):
            raise ValueError("Different home poses")
        lookup = {tuple(row): i for i, row in enumerate(q[:head+1])}
        records.append((key, t, q[0], lookup))
    joins = {}
    ids = range(len(records))
    for a in ids:
        _, t, _, left = records[a]
        for b in ids:
            if a == b:
                continue
            _, u, _, right = records[b]
            joins[a, b] = max(
                (float((t[-1]-t[-1-left[p]]) + (u[right[p]]-u[0])),
                 len(t)-1-left[p], right[p]) for p in left.keys() & right.keys())

    # Exact ordering for small groups. Larger groups extend the most
    # profitable join first to bound the size of the search.
    if len(records) <= 12:
        states = {(1 << i, i): (0., (i,)) for i in ids}
        for _ in range(1, len(records)):
            nxt = {}
            for (used, i), (value, seq) in states.items():
                for j in ids:
                    if used & (1 << j):
                        continue
                    state = (used | (1 << j), j)
                    option = (value + joins[i, j][0], seq + (j,))
                    if state not in nxt or option > nxt[state]:
                        nxt[state] = option
            states = nxt
        saved, order = max(states.values())
    else:
        order = list(max(joins, key=lambda pair: joins[pair][0]))
        todo = set(ids).difference(order)
        while todo:
            j = max(todo, key=lambda i: (joins[order[-1], i][0], i))
            order.append(j)
            todo.remove(j)
        saved = sum(joins[i, j][0] for i, j in zip(order, order[1:]))
    cuts = []
    for i, j in enumerate(order):
        key, t, _, _ = records[j]
        first = joins[order[i-1], j][2] if i else 0
        last = joins[j, order[i+1]][1] if i+1 < len(order) else len(t)-1
        cuts.append((key, first, last))
    return dict(cuts=cuts, saved_s=saved, optimal_order=len(records) <= 12,
                joint_verified=False)
