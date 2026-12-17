"""Research routines for glueplan 0.1.13.dev50. All coordinates in SI units."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from glueplan.fleet_repair import check_peers
from glueplan.insertions import _check_clock
from glueplan.progress_retiming import _PassingOrder, _probe
from glueplan.window_schedule import _join, _slice


def roll_bridge(left, right, angles, bounds, edge_clear):
    """Propose a common axis-6 angle between two unpowered dry frontiers.

    An endpoint remains fixed. The callback must check the complete assembly
    on all three motions, including changes of roll at the two ends.
    """
    lo, hi = np.asarray(bounds).T
    a, b = np.asarray(left, float), np.asarray(right, float)
    for q in (a, b):
        if q.shape != (7,) or not ((lo <= q) & (q <= hi)).all():
            raise ValueError("Invalid seven-axis pose")
    for angle in angles:
        if not lo[6] <= angle <= hi[6]:
            continue
        x, y = a.copy(), b.copy()
        x[6] = y[6] = angle
        if edge_clear(x, y) and edge_clear(a, x) and edge_clear(y, b):
            return [x.tolist(), y.tolist()]
    return None


def shared_passage(trips):
    """Order closed, independently qualified excursions of one robot.

    Inputs share the same physical mount and station. Only use for tasks
    with free ordering and no mandatory intermediate return. Each splice
    keeps the original dry motions up to and from an identical joint state.
    Tool selection remains attached to each air/glue/exit event.
    Returns a proposal requiring a new multi-robot clock and pair review.
    """
    n = len(trips)
    if not n:
        raise ValueError("No excursions")
    arrivals, returns, ids = [], [], []
    for p in trips:
        _check_clock(p)
        if [x["phase"] for x in p["events"]] != ["air", "glue", "exit"]:
            raise ValueError("Expected a single uninterrupted stroke")
        if p["q7"][0] != trips[0]["q7"][0] or p["q7"][-1] != p["q7"][0]:
            raise ValueError("Expected a common closed departure state")
        event = p["events"][1]
        if not event["task"] or any(e["task"] != event["task"] for e in p["events"]):
            raise ValueError("Mixed stroke identities")
        ids.append(event["task"])
        a, b = [p["time_s"].index(event[t]) for t in ("start", "end")]
        arrivals.append({tuple(p["q7"][j]): j for j in range(a)})
        returns.append({tuple(p["q7"][j]): j for j in range(len(p["q7"])-1, b, -1)})
    if len(set(ids)) != n:
        raise ValueError("Repeated task")
    cost = [p["time_s"][-1] for p in trips]
    cross = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Latest retained departure on j and earliest return on i
            # maximize the eliminated dry interval at this shared pose.
            pairs = returns[i].keys() & arrivals[j].keys()
            cross[i, j] = max(
                (cost[i] - trips[i]["time_s"][returns[i][q]] +
                 trips[j]["time_s"][arrivals[j][q]], returns[i][q], arrivals[j][q])
                for q in pairs)

    @lru_cache(None)
    def score(mask, i):
        if mask == 0:
            return 0., ()
        options = []
        for j in range(n):
            if not mask & (1 << j):
                continue
            gain, rest = score(mask ^ (1 << j), j)
            options.append((gain + (cross[i, j][0] if i >= 0 else 0.), (j,) + rest))
        return max(options)

    if n <= 12:
        saving, order = score((1 << n)-1, -1)
        score.cache_clear()
    else:
        # Larger groups avoid exponential space. Grow a chain from the
        # best shared exit, retaining every original stroke exactly once.
        order = list(max(cross, key=lambda key: cross[key][0]))
        remaining = set(range(n)) - set(order)
        while remaining:
            j = max(remaining, key=lambda k: (cross[order[-1], k][0], k))
            order.append(j)
            remaining.remove(j)
        saving = sum(cross[i, j][0] for i, j in zip(order, order[1:]))
    parts = []
    for k, i in enumerate(order):
        p = trips[i]
        a = 0 if k == 0 else cross[order[k-1], i][2]
        b = len(p["q7"])-1 if k+1 == n else cross[i, order[k+1]][1]
        t, ev = p["time_s"], p["events"]
        src = [dict(ev[0], start=t[a]), ev[1], dict(ev[2], end=t[b])]
        parts.append(dict(q7=p["q7"][a:b+1], time_s=[x-t[a] for x in t[a:b+1]],
                          events=[dict(e, start=e["start"]-t[a], end=e["end"]-t[a]) for e in src]))
    path = _join(parts)
    return path, dict(order=[ids[i] for i in order], saved=saving,
                      separate=sum(cost), grouped=path["time_s"][-1])


def _moving(p, indices):
    _check_clock(p)
    parts = []
    previous = 0.
    for index in sorted(set(indices)):
        if not 0 <= index < len(p["events"]):
            raise ValueError("Unknown waiting interval")
        e = p["events"][index]
        i, j = [p["time_s"].index(e[x]) for x in ("start", "end")]
        if e["phase"] != "wait" or e.get("task") or any(
                u != p["q7"][i] for u in p["q7"][i:j+1]):
            raise ValueError("Only stationary, unassigned, discretionary waits may move")
        if e["start"] > previous:
            parts.append(_slice(p, previous, e["start"]))
        previous = e["end"]
    if previous < p["time_s"][-1]:
        parts.append(_slice(p, previous, p["time_s"][-1]))
    return _join(parts) if parts else p


def retime_passage(fleet, movable, pose, distance, *, rounds=42, probe=None):
    """Reassign only explicitly released waits. Never replace a clock on failure.

    'movable' maps robot ids to event indices. Never release process or
    equipment interlocks. The caller provides complete robot poses and
    pairwise clearance in metres. The broad probe can only propose orders.
    """
    if not fleet["report"]["passed"]:
        raise ValueError("Expected a reviewed clock")
    old = fleet["paths"]
    if not movable.keys() <= old.keys():
        raise ValueError("Unknown robot")
    paths = {r: _moving(p, movable.get(r, ())) for r, p in old.items()}
    horizon = max(p["time_s"][-1] for p in old.values())
    if max(p["time_s"][-1] for p in paths.values()) >= horizon-1e-6:
        return fleet
    clock = _PassingOrder(paths, horizon)
    pairs = list(combinations(paths, 2))
    broad_pose, broad_distance = (pose, distance) if probe is None else probe
    for a, b in pairs:
        ta, left = _probe(a, paths[a], broad_pose)
        tb, right = _probe(b, paths[b], broad_pose)
        near = np.array([[broad_distance(x, y) < .008 for y in right] for x in left])
        clock.reserve(a, b, ta, tb, near)
        del left, right
    for i in range(rounds):
        proposal = clock.propose()
        if proposal is None:
            break
        issues = []
        for a, b in pairs:
            result = check_peers({r: proposal[r] for r in (a, b)}, pose, distance, step=.025)
            if not result["passed"]:
                issues.append(result)
        if not issues:
            report = check_peers(proposal, pose, distance, step=.025)
            if report["passed"] and report["makespan_s"] < horizon-1e-6:
                return dict(fleet, paths=proposal, report=report, retiming_rounds=i+1)
            return fleet
        if not all(clock.feedback(*row["pair"], row["time_s"]) for row in issues):
            break
    return fleet
