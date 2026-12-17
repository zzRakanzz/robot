"""Find a gun-off approach to a continuous trace without reversing the process.

The scorer ranks whole connector polylines (lower is better). Its clearance
proxy is never a verification result. The caller checks geometry and timing
of both air legs, dispensing, and the other robots on the common clock.
"""
import numpy as np


def rail_shortcuts(axes, dispensing, rail_bounds, *, exit_leg=False,
                   rail_index=0, fractions=(1., .8, .6, .4, .2)):
    """Offer shorter endpoint air moves, with unchanged command times.

    The external axis is in metres. Each left endpoint marks the gun state
    of the following interval. Keep both endpoints of every gun-on segment,
    other joint coordinates and all original knots. Candidates are ordered
    by saved total variation. Do not commit without geometry and speed checks.
    """
    q = np.asarray(axes, dtype=float)
    gun = np.asarray(dispensing, dtype=bool)
    bounds = np.asarray(rail_bounds, dtype=float)
    weights = np.asarray(fractions, dtype=float)
    if (q.ndim != 2 or not 0 <= rail_index < q.shape[1]
            or len(q) < 2 or gun.shape != (len(q),) or gun[-1]
            or not np.isfinite(q).all()):
        raise ValueError("Invalid or unfinished trajectory")
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or np.any(q[:, rail_index] < bounds[0])
            or np.any(q[:, rail_index] > bounds[1])):
        raise ValueError("External axis outside its registered interval")
    if (weights.ndim != 1 or not np.all((weights > 0) & (weights <= 1))):
        raise ValueError("Reduction fractions must lie in (0,1]")
    on = np.flatnonzero(gun)
    if not len(on):
        return
    direction = -1 if exit_leg else 1
    last = len(q) - 2 - on[-1] if exit_leg else on[0]
    rail = q[::direction, rail_index][:last+1]
    turn = np.argmax(np.abs(rail - rail[0]))
    join = turn + np.argmin(np.abs(rail[turn:] - rail[0]))
    rail = rail[:join+1]
    lo, hi = sorted((rail[0], rail[-1]))
    correction = np.clip(rail, lo, hi) - rail
    original = np.abs(np.diff(rail)).sum()
    for weight in np.unique(weights)[::-1]:
        shortened = rail + weight * correction
        saving = original - np.abs(np.diff(shortened)).sum()
        if saving <= 1.e-10:
            continue
        trial = q.copy()
        trial[::direction, rail_index][:join+1] = shortened
        diff = trial[:, rail_index] != q[:, rail_index]
        edges = np.flatnonzero(diff[:-1] | diff[1:])
        yield dict(axes=trial, changed_edges=edges, fraction=float(weight),
                   saved_m=float(saving), accepted=False, joint_verified=False)


def projected_trace(seeds, targets, bounds, point_jacobian, mobility, *, passes=6):
    """Project a batch of D-axis seeds to 3D tool targets with joint limits.

    point_jacobian returns (positions[N,3], Jacobian[N,D,3]); the caller
    registers the active orifice and extension. Residuals are returned in m.
    """
    q = np.array(seeds, dtype=float, copy=True)
    xyz = np.asarray(targets, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    weight = np.asarray(mobility, dtype=float)
    if (q.ndim != 2 or not len(q) or xyz.shape != (len(q), 3)
            or limits.shape != (q.shape[1], 2) or weight.shape != (q.shape[1],)
            or not all(np.isfinite(v).all() for v in (q, xyz, limits, weight))
            or (limits[:, 0] > limits[:, 1]).any() or (weight < 0).any()):
        raise ValueError('Inconsistent projection dimensions or axis limits')
    q = np.clip(q, *limits.T)
    for _ in range(passes):
        tip, jac = point_jacobian(q)
        weighted = jac * weight[None, :, None]
        normal = jac.transpose(0, 2, 1) @ weighted + np.eye(3) * .00002
        step = weighted @ np.linalg.solve(normal, (xyz - tip)[:, :, None])
        q = np.clip(q + step[:, :, 0], *limits.T)
    residual = np.linalg.norm(point_jacobian(q)[0] - xyz, axis=1)
    return q, residual


def splice_cycle(prefix, bridge, trace, index):
    """Join through any knot. Input paths include both endpoints."""
    pre, link, task = (np.asarray(x, float) for x in (prefix, bridge, trace))
    if (any(x.ndim != 2 or not len(x) or not np.isfinite(x).all()
            for x in (pre, link, task)) or len(task) < 2
            or not 0 <= index < len(task) or not np.array_equal(pre[-1], link[0])
            or not np.array_equal(link[-1], task[index])):
        raise ValueError('Disconnected approach or trace')
    approach = np.vstack((pre, link[1:]))
    incoming = np.vstack((approach, task[:index][::-1]))
    outgoing = np.vstack((task[index:][::-1], approach[-2::-1]))
    return dict(entry=incoming, process=task.copy(), exit=outgoing,
                join_index=index, joint_verified=False, accepted=False)


def detours(pairs, bounds, score, scale, *, rounds, size, seed):
    """Bend two intermediate poses. Keep the original start and end fixed."""
    paths = np.asarray(pairs, float)
    limits = np.asarray(bounds, float)
    scale = np.asarray(scale, float)
    if (paths.ndim != 3 or paths.shape[1] != 2 or not len(paths)
            or scale.shape != (paths.shape[2],) or limits.shape != (paths.shape[2], 2)
            or not all(np.isfinite(v).all() for v in (paths, limits, scale))
            or np.any(scale <= 0) or np.any(paths < limits[:, 0])
            or np.any(paths > limits[:, 1]) or rounds < 1 or size < 8):
        raise ValueError('Invalid connector endpoints, bounds or search budget')
    rng = np.random.default_rng(seed)
    a, b = paths[:8, 0], paths[:8, 1]
    elite = np.stack([a, .6*a+.4*b, .25*a+.75*b, b], axis=1)
    for k in range(rounds):
        candidates = elite[rng.integers(len(elite), size=size)].copy()
        noise = rng.standard_normal((size, 2, len(scale))) * scale
        diff = (elite[rng.integers(len(elite), size=size)]
                - elite[rng.integers(len(elite), size=size)])[:, 1:-1]
        correlated = rng.random(size) < .5
        noise[correlated, 1] = noise[correlated, 0]
        step = (.55*(1-k/rounds)**1.7+.012)*noise + .4*diff
        candidates[:, 1:-1] = np.clip(candidates[:, 1:-1] + step, *limits.T)
        candidates[:len(elite)] = elite
        costs = np.asarray(score(candidates), float)
        if costs.shape != (size,) or not np.isfinite(costs).any():
            raise ValueError('No finite connector scores')
        selected = []
        for i in np.argsort(costs):
            if not np.isfinite(costs[i]):
                continue
            item = candidates[i]
            if any(np.linalg.norm((item[1:-1]-old[1:-1])/scale) < .19 for old in selected):
                continue
            selected.append(item)
            if len(selected) == 8:
                break
        elite = np.array(selected)
    return elite


def approach_options(starts, trace, bounds, score, *, scale, separation,
                     seed=77, rounds=65, size=80, knots=None):
    """Yield (anchor index, trace index, bridge) proposals in score order.

    Each connection site gets its own search population. Proximity cannot
    suppress another site. The input rows refer to one arm and physical mount.
    """
    q, task = np.asarray(starts, float), np.asarray(trace, float)
    sep = np.asarray(separation, float)
    if (q.ndim != 2 or not len(q) or task.ndim != 2 or len(task) < 2
            or task.shape[1] != q.shape[1] or sep.shape != (q.shape[1],)
            or not np.isfinite(sep).all() or (sep <= 0).any()):
        raise ValueError('Expected compatible anchors and ordered task knots')
    sites = (0, len(task)-1, len(task)//2) if knots is None else knots
    branches = []
    for index in dict.fromkeys(sites):
        if not 0 <= index < len(task):
            raise ValueError('Unknown trace knot')
        lines = np.stack([q, np.broadcast_to(task[index], q.shape)], axis=1)
        costs = np.asarray(score(lines), float)
        if costs.shape != (len(q),):
            raise ValueError('One score per anchor is required')
        chosen = []
        for j in np.argsort(costs):
            if not np.isfinite(costs[j]):
                continue
            if any(np.linalg.norm((q[j]-q[i])/sep) < .36 for i in chosen):
                continue
            chosen.append(j)
            if len(chosen) == 8:
                break
        if chosen:
            branches.append((float(costs[chosen[0]]), index, chosen, lines[chosen]))
    for _, index, selected, pairs in sorted(branches, key=lambda item: item[0]):
        for link in detours(pairs, bounds, score, scale, rounds=rounds, size=size, seed=seed):
            source = next(j for j in selected if np.array_equal(q[j], link[0]))
            yield int(source), int(index), link

def repair_reserved_entry(times, positions, dispensing, conflict_window, bounds,
                          sample_edge, verify, *, margins):
    """Shorten a conflicting gun-off suffix while a peer reserves its pose.

    The last point is the fixed process start. conflict_window is the first
    and last observed contact time on the local clock. sample_edge returns
    local seconds from zero and the dense positions under current limits.
    verify must check the complete approach against the station and the
    reserved peer, including the unchanged prefix. A reservation remains
    fixed during this operation. Other robots and the subsequent release
    require a separate common-clock review.
    """
    t, q, gun, limits = (np.asarray(v) for v in (times, positions, dispensing, bounds))
    if (t.ndim != 1 or len(t) < 2 or q.ndim != 2 or not q.shape[1] or
            len(t) != len(q) or gun.shape != t.shape or gun.any() or
            limits.shape != (q.shape[1], 2) or
            not all(np.isfinite(v).all() for v in (q, t, limits)) or
            np.any(np.diff(t) <= 0) or (q < limits[:, 0]).any() or
            (q > limits[:, 1]).any()):
        raise ValueError("Expected a bounded, strictly ordered gun-off approach")
    first, last = conflict_window
    if not t[0] <= first <= last < t[-1]:
        raise ValueError("Conflict is outside the repairable air segment")
    seen = set()
    for margin in margins:
        if not np.isfinite(margin) or margin <= 0:
            raise ValueError("Positive lead time required")
        i = int(np.searchsorted(t, first - margin))
        if i in seen or t[i] >= first:
            continue
        seen.add(i)
        dt, x = sample_edge(q[i].copy(), q[-1].copy())
        dt, x = np.asarray(dt), np.asarray(x)
        if (dt.ndim != 1 or len(dt) < 2 or x.shape != (len(dt), q.shape[1]) or
                not np.isfinite(dt).all() or not np.isfinite(x).all() or
                dt[0] != 0 or np.any(np.diff(dt) <= 0) or
                not np.array_equal(x[0], q[i]) or not np.array_equal(x[-1], q[-1])):
            raise ValueError("A sampled replacement must preserve both endpoints")
        if (x < limits[:, 0]).any() or (x > limits[:, 1]).any():
            continue
        clock = np.concatenate((t[:i], t[i] + dt))
        path = np.vstack((q[:i], x))
        if np.any(np.diff(clock) <= 0):
            raise ValueError("Non-increasing replacement clock")
        if verify(clock, path) is True:
            return dict(start_index=i, time_s=clock, positions=path,
                        duration_change_s=float(clock[-1]-t[-1]),
                        joint_verified=False, accepted=False)
    return None


def surface_distance_proxy(surface_points_m, *, pitch_m=.012, cell_budget=5500000,
                           cap_m=np.inf):
    """Approximate distances over the complete workpiece for ranking, never acceptance.

    For a finite ranking horizon, pad the workpiece by that distance so
    every outside point is already past the cap. Unbounded queries retain
    the nearest-sample tree outside the field.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from scipy.spatial import cKDTree

    xyz = np.asarray(surface_points_m, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or not np.isfinite(xyz).all() or not np.isfinite(pitch_m)
            or pitch_m <= 0 or not np.isfinite(cell_budget) or cell_budget < 216 or not cap_m > 0):
        raise ValueError("Expected finite surface points and a positive resolution")
    span = np.ptp(xyz, axis=0)
    pitch = float(pitch_m)
    capped = np.isfinite(cap_m)
    while True:
        margin = np.ceil(cap_m / pitch) if capped else 0.
        shape = (np.ceil((span + cap_m) / pitch) + margin + 4 if capped
                 else np.ceil(span / pitch) + 5)
        cells = float(np.prod(shape))
        if cells <= cell_budget:
            break
        pitch *= max(1.02, (cells / cell_budget)**(1/3))
    shape = shape.astype(np.int64)
    origin = xyz.min(axis=0) - (margin+2)*pitch
    indices = np.rint((xyz-origin)/pitch).astype(np.int32)
    grid = np.ones(shape, dtype=bool)
    grid[tuple(indices.T)] = False
    distances = distance_transform_edt(grid).astype(np.float32) * pitch
    tree = None if capped else cKDTree(xyz, copy_data=True)

    def measure(positions):
        points = np.asarray(positions, dtype=float)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError('Expected Cartesian sample positions')
        flat = points.reshape(-1, 3)
        ijk = (flat-origin)/pitch
        d = map_coordinates(distances, ijk.T, order=1, cval=cap_m if capped else -1.).astype(float)
        if not capped:
            outside = d < 0.
            if outside.any():
                d[outside] = tree.query(flat[outside])[0]
        return np.minimum(d, cap_m).reshape(points.shape[:-1])

    return measure, pitch

