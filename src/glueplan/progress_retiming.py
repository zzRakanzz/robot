"""Reassign optional park waits without changing a single spatial motion.

In pair progress space, a connected cluster of close samples suggests a
common passing order. Only the Pareto boundary contributes inequalities.
These orders guide search. A complete joint review decides acceptance.
"""
from bisect import bisect_left, bisect_right
from itertools import combinations
from math import ceil, floor

import numpy as np
from scipy.ndimage import label

from .fleet_export import execution_summary
from .fleet_launch import delayed
from .fleet_repair import check_peers
from .window_schedule import _join, hold_at_node
from .wrist_reservation import _split


def _stops(path, spacing=1.5):
    """Only valve-off nodes and the endpoints of uninterrupted strokes."""
    times = path["time_s"]
    ids = {0}
    for event in path["events"]:
        if event["phase"] == "glue":
            continue
        i = times.index(event["start"])
        ids.add(i)
        for k in range(i + 1, times.index(event["end"])):
            if times[k] - times[i] >= spacing and event["end"] - times[k] > .08:
                ids.add(k)
                i = k
        ids.add(times.index(event["end"]))
    return sorted(ids - {len(times)-1})


def _place(path, indices, offsets):
    for j in range(len(indices)-1, 0, -1):
        amount = offsets[j] - offsets[j-1]
        if amount > 0:
            path = hold_at_node(path, indices[j], amount)
    return delayed(path, offsets[0])


def _frontier(u, v):
    """A later point on the first arm and earlier one on the second dominate."""
    order = np.lexsort((v, -u))
    x, y = u[order], v[order]
    keep = np.r_[True, y[1:] < np.minimum.accumulate(y[:-1])]
    return zip(x[keep], y[keep])


def _probe(robot, path, pose):
    t = path["time_s"]
    # Limit the uniform part of the search grid on long cycles. The final
    # review uses every command node and a fixed maximum time interval.
    grid = np.arange(0., t[-1], max(.25, t[-1] / 720))
    mid = [(e["start"] + e["end"]) * .5 for e in path["events"] if e["phase"] == "glue"]
    times = np.unique(np.r_[grid, t[-1], mid])
    states = np.column_stack([np.interp(times, t, col) for col in np.asarray(path["q7"]).T])
    return times, [pose(robot, q) for q in states]


class _PassingOrder:
    """Integer cumulative waits, one variable at each eligible command node."""
    tick = .05
    padding = .20

    def __init__(self, paths, horizon):
        from ortools.sat.python import cp_model
        self.cp = cp_model
        self.paths = paths
        self.indices = {r: _stops(p) for r, p in paths.items()}
        self.grid = {r: [paths[r]["time_s"][i] for i in ids] for r, ids in self.indices.items()}
        self.variables = {}
        self.model = m = cp_model.CpModel()
        end = m.new_int_var(0, ceil(horizon * 1000), "last_ms")
        for r, p in paths.items():
            duration = p["time_s"][-1]
            cap = max(0, floor((horizon-duration)/self.tick))
            x = [m.new_int_var(0, cap, f"{r}_{i}") for i in range(len(self.indices[r]))]
            self.variables[r] = x
            for a, b in zip(x, x[1:]):
                m.add(b >= a)
            m.add(end >= ceil(duration * 1000) + round(self.tick * 1000) * x[-1])
        m.minimize(end)
        self.labels = {}
        self.switches = {}
        self.seen = set()

    def _precedence(self, r, s, u, v, flag):
        rules = {}
        for x, y in _frontier(u, v):
            # First arm must finish any hold before the other arrives.
            i = bisect_right(self.grid[r], x + 1e-7) - 1
            j = max(0, bisect_left(self.grid[s], y - 1e-7) - 1)
            ticks = ceil((x-y+self.padding)/self.tick - 1e-8)
            if (i, j) not in rules or ticks > rules[i, j]:
                rules[i, j] = ticks
        for (i, j), d in rules.items():
            self.model.add(self.variables[s][j] >= self.variables[r][i]+d).only_enforce_if(flag)

    def reserve(self, r, s, ta, tb, near):
        groups, n = label(near)
        self.labels[r, s] = (ta, tb, groups)
        for key in range(1, n+1):
            a, b = np.nonzero(groups == key)
            u, v = ta[a], tb[b]
            h = self.model.new_bool_var("")
            self.switches[r, s, key] = h
            self._precedence(r, s, u, v, h)
            self._precedence(s, r, v, u, h.Not())

    def propose(self):
        solver = self.cp.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = 15.
        status = solver.solve(self.model)
        if status not in (self.cp.OPTIMAL, self.cp.FEASIBLE):
            return None
        self.model.clear_hints()
        self.offsets = {}
        for r, variables in self.variables.items():
            self.offsets[r] = [solver.value(x)*self.tick for x in variables]
            for x in variables:
                self.model.add_hint(x, solver.value(x))
        return {r: _place(p, self.indices[r], self.offsets[r]) for r, p in self.paths.items()}

    def _local(self, r, t):
        grid, d = self.grid[r], self.offsets[r]
        i = bisect_right([u+v for u, v in zip(grid, d)], t) - 1
        if i < 0:
            return 0.
        stop = grid[i+1] if i+1 < len(grid) else self.paths[r]["time_s"][-1]
        return min(t-d[i], stop)

    def feedback(self, r, s, t):
        if (s, r) in self.labels:
            r, s = s, r
        u, v = self._local(r, t), self._local(s, t)
        ta, tb, groups = self.labels[r, s]
        key = groups[abs(ta-u).argmin(), abs(tb-v).argmin()]
        sig = (r, s, round(u, 6), round(v, 6))
        if sig in self.seen:
            return False
        self.seen.add(sig)
        h = self.switches[r, s, key] if key else self.model.new_bool_var("")
        a, b = np.array([u]), np.array([v])
        self._precedence(r, s, a, b, h)
        self._precedence(s, r, b, a, h.Not())
        return True


def redistribute_waits(fleet, pose, distance, *, rounds, progress=None, probe=None):
    """Try a shorter common clock when no all-arm overlap exists.

    pose(r, q7) and distance(a,b) use the registered arm assemblies in metres.
    Only untagged idle waits at park are released. A proposal never changes
    moving edges, nozzle selection on those edges, task order or coverage.
    """
    if not fleet["report"]["passed"]:
        raise ValueError("Expected a reviewed schedule")
    old = fleet["paths"]
    if rounds <= 0 or len(old) < 2:
        return fleet
    if execution_summary(old)["execution_metrics"]["simultaneous_all_s"] > 1e-8:
        return fleet
    paths = {}
    for r in sorted(old):
        p = old[r]
        if tuple(p["q7"][0]) != tuple(p["q7"][-1]) or not any(e["phase"] == "glue" for e in p["events"]):
            return fleet
        paths[r] = _join(list(_split(p)))
    horizon = max(p["time_s"][-1] for p in old.values())
    if max(p["time_s"][-1] for p in paths.values()) >= horizon-1e-6:
        return fleet
    clock = _PassingOrder(paths, horizon)
    pairs = list(combinations(paths, 2))
    broad_pose, broad_distance = probe if probe is not None else (pose, distance)
    for i, (a, b) in enumerate(pairs):
        if progress:
            progress(dict(stage="progress_conflicts", message=f"{a} / {b}",
                          completed=i, total=len(pairs)))
        ta, left = _probe(a, paths[a], broad_pose)
        tb, right = _probe(b, paths[b], broad_pose)
        near = np.array([[broad_distance(x, y) < .008 for y in right] for x in left])
        clock.reserve(a, b, ta, tb, near)
        del left, right
    for iteration in range(rounds):
        proposed = clock.propose()
        if proposed is None:
            return fleet
        if progress:
            progress(dict(stage="progress_clock", message="复核共同时间表",
                          completed=iteration, total=rounds))
        failures = []
        for a, b in pairs:
            result = check_peers({r: proposed[r] for r in (a,b)}, pose, distance, step=.025)
            if not result["passed"]:
                failures.append(result)
        if not failures:
            result = check_peers(proposed, pose, distance, step=.025)
            if result["passed"]:
                if result["makespan_s"] >= horizon-1e-6:
                    return fleet
                return dict(fleet, paths=proposed, report=result,
                            progress_retiming=dict(rounds=iteration+1, feedback=len(clock.seen),
                                                  saved_s=horizon-result["makespan_s"]))
            failures.append(result)
        for hit in failures:
            if not clock.feedback(*hit["pair"], hit["time_s"]):
                return fleet
    return fleet
