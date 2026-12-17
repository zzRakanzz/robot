"""Data adapter to the product's actual reachability-first allocation algorithm.

The caller supplies whole-route candidates. Fresh physical certificates are
produced only by explicit geometry callbacks, never by trusting a Boolean flag.
"""
from copy import deepcopy
from hashlib import sha256
import importlib.util
from itertools import combinations
import math
from pathlib import Path
import json

from .station import InputError, read_json


class GeometryCallbackError(RuntimeError):
    """A callback failed; partial_result is explicitly unaccepted/unverified."""
    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


def problem_digest(problem):
    return sha256(json.dumps(problem, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def allocation_module():
    path = Path(__file__).parent / "_engine/workspace/abb_planner_release/backend/coupled_task_allocation.py"
    spec = importlib.util.spec_from_file_location("_glueplan_coupled_allocation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CandidateBackend:
    def __init__(self, station):
        self.station = station
        self.problem = read_json(station.root / station.data["problem_file"])
        self._problem_sha256 = problem_digest(self.problem)
        self.module = allocation_module()
        self.validate()

    def _assert_bound(self):
        self.station.assert_unchanged()
        if problem_digest(self.problem) != self._problem_sha256:
            raise InputError("In-memory candidate problem changed; start a new Planner session")

    def validate(self):
        p = self.problem
        if p.get("schema") != "glueplan_reachable_modes/v1":
            raise InputError("Expected glueplan_reachable_modes/v1")
        robots = p.get("robots")
        if not isinstance(robots, dict) or not robots:
            raise InputError("At least one explicit robot is required")
        for rid, robot in robots.items():
            q, bounds, speeds = robot["initial_q"], robot["axis_bounds"], robot["axis_speed_limits"]
            if (not all(isinstance(v, list) for v in (q, bounds, speeds)) or
                    not q or len(q) != len(bounds) or len(q) != len(speeds)):
                raise InputError("Robot axis vectors differ: " + rid)
            if any(not _finite(s) or s <= 0 for s in speeds):
                raise InputError("Positive finite axis speeds required")
            if any(not isinstance(b, list) or len(b) != 2 or not all(map(_finite, b)) or b[0] > b[1]
                   for b in bounds):
                raise InputError("Invalid axis bounds: " + rid)
            if any(not _finite(v) or not lo <= v <= hi for v, (lo, hi) in zip(q, bounds)):
                raise InputError("Initial state outside registered domain: " + rid)
        modes = self._by_id(p["modes"], "mode_id")
        edges = self._by_id(p["transfers"], "proposal_id")
        allowed_modes, allowed_edges, rejected = {}, {}, []
        task_ids = set(p["task_points"])
        for mid, m in modes.items():
            if m["task_id"] not in task_ids or m["robot_id"] not in robots:
                raise InputError("Mode references unknown task/robot")
            if not isinstance(m.get("evidence_ref"), str) or not m["evidence_ref"]:
                raise InputError("Whole-route candidate requires an explicit evidence_ref")
            issue = self._check_path(m["robot_id"], m["process"])
            if issue:
                rejected.append(dict(issue, mode_id=mid, task_id=m["task_id"]))
            else:
                allowed_modes[mid] = m
        for eid, edge in edges.items():
            rid = edge["robot_id"]
            if rid not in robots:
                raise InputError("Transfer references unknown robot: " + eid)
            issue = self._check_path(rid, edge)
            # Check explicit endpoint bindings even if this route is over a limit.
            # A mismatched reference is malformed input, not a physical rejection.
            for end, node, process_node in (("source", 0, -1), ("target", -1, 0)):
                task = edge[end + "_task_id"]
                mid = edge.get(end + "_mode_id")
                if task == "@initial":
                    if mid not in (None, "initial:" + rid):
                        raise InputError("Transfer initial mode mismatch: " + eid)
                    expected = robots[rid]["initial_q"]
                elif task not in task_ids:
                    raise InputError("Transfer references unknown task: " + eid)
                elif mid is None:
                    continue
                else:
                    mode = modes.get(mid)
                    if not mode or mode["robot_id"] != rid or mode["task_id"] != task:
                        raise InputError("Transfer mode mismatch: " + eid)
                    expected = mode["process"]["q7"][process_node]
                if edge["q7"][node] != expected:
                    raise InputError("Transfer endpoint mismatch: " + eid)
            if issue:
                rejected.append(dict(issue, proposal_id=eid, source_task_id=edge["source_task_id"],
                                     target_task_id=edge["target_task_id"]))
            else:
                allowed_edges[eid] = edge
        self._modes, self._edges = allowed_modes, allowed_edges
        self._axis_screen = dict(mode_count=len(modes), transfer_count=len(edges),
                                 passing_mode_count=len(allowed_modes), passing_transfer_count=len(allowed_edges),
                                 rejected=rejected)
        return {"valid": True, "robot_count": len(robots), "mode_count": len(modes),
                "axis_screen": deepcopy(self._axis_screen),
                "input_evidence_is_external": True, "geometry_verified_by_SDK": False}

    @staticmethod
    def _by_id(records, field):
        lookup = {}
        for record in records:
            key = record.get(field)
            if not isinstance(key, str) or not key or key in lookup:
                raise InputError("Missing or duplicate " + field)
            lookup[key] = record
        return lookup

    def _check_path(self, rid, path):
        """Validate all records first, then return the first physical violation."""
        q, times = path["q7"], path["time_s"]
        if (not isinstance(q, list) or not isinstance(times, list) or not q or
                len(q) != len(times) or times[0] != 0 or not all(map(_finite, times))):
            raise InputError("Finite path with zero relative origin required")
        if any(tb <= ta for ta, tb in zip(times, times[1:])):
            raise InputError("Positive path edge durations required")
        robot = self.problem["robots"][rid]
        bounds, speeds = robot["axis_bounds"], robot["axis_speed_limits"]
        if any(not isinstance(row, list) or len(row) != len(bounds) or not all(map(_finite, row)) for row in q):
            raise InputError("Invalid axis state: " + rid)
        for i, row in enumerate(q):
            for j, (value, (lo, hi), limit) in enumerate(zip(row, bounds, speeds)):
                unit = "m" if j == 0 else "rad"
                if not lo <= value <= hi:
                    return dict(reason="axis_bounds", robot_id=rid, sample_index=i, time_s=times[i],
                                axis_index=j, unit=unit, value=value, bounds=[lo, hi])
                if i:
                    dt = times[i] - times[i-1]
                    speed = abs(value - q[i-1][j]) / dt
                    if not math.isfinite(speed):
                        raise InputError("Non-finite path speed: " + rid)
                    if speed > limit and not math.isclose(speed, limit, rel_tol=1e-12):
                        return dict(reason="axis_speed", robot_id=rid, sample_index=i, time_s=times[i],
                                    axis_index=j, unit=unit + "/s", value=speed, limit=limit, duration_s=dt)
        return None

    def allocate(self, *, seam_ids=None, pair_feedback=None):
        self._assert_bound()
        p = self.problem
        selected = set(p["task_points"]) if seam_ids is None else set(seam_ids)
        if not selected or not selected <= set(p["task_points"]):
            raise InputError("Unknown or empty task selection")
        modes = [m for m in self._modes.values() if m["task_id"] in selected]
        result = self.module.plan_reachable_tasks(modes, self._edges.values(), p["task_points"],
            {r: {"side": x["side"], "interval_m": x["axis_bounds"][0]} for r, x in p["robots"].items()},
            axis_speed_limits_by_robot={r: x["axis_speed_limits"] for r, x in p["robots"].items()},
            initial_q7={r: x["initial_q"] for r, x in p["robots"].items()}, pair_clearance=pair_feedback,
            retained_paths_only=True)
        result.update(input_sha256=self.station.identity, external_candidate_evidence=True,
                      requested_task_ids=sorted(selected), axis_screen=deepcopy(self._axis_screen),
                      controller_certified=False)
        search = result["directed_route_search"]
        closed = set(search["closed_task_ids"])
        # An open prefix may be retained for inspection, never for coverage.
        result["unresolved_task_ids"] = sorted(selected - closed)
        result["assigned_task_count"] = len(closed)
        result["pending_task_ids"] = result["unresolved_task_ids"].copy()
        search["complete_retained_chains"] = search["closed_task_count"] == len(selected)
        return result

    def plan(self, allocation):
        self._assert_bound()
        if allocation.get("input_sha256") != self.station.identity:
            raise InputError("Allocation belongs to another station manifest")
        modes, edges = self._modes, self._edges
        chains, missing = {}, []
        for rid, operations in allocation["robot_chains"].items():
            current = self.problem["robots"][rid]["initial_q"]
            rows = [{"time_s": 0., "q": current, "phase": "hold", "gun_on": False, "seam_id": ""}]
            def append(path, start, phase, task, gun):
                nonlocal current
                if not gun and path["robot_id"] != rid:
                    raise InputError("Transfer belongs to another robot")
                if path["q7"][0] != current:
                    raise InputError("Transfer endpoint mismatch")
                for q, t in zip(path["q7"], path["time_s"]):
                    rows.append({"time_s": start+t, "q": list(q), "phase": phase,
                                 "gun_on": gun, "seam_id": task})
                current = path["q7"][-1]
            for op in operations:
                mode = modes.get(op["mode_id"])
                if not mode or mode["robot_id"] != rid or mode["task_id"] != op["task_id"]:
                    raise InputError("Unknown, mismatched or excluded process mode")
                link = edges.get(op["transfer"].get("path_id"))
                if link is None:
                    missing.append({"robot_id": rid, "task_id": op["task_id"], "phase": "transfer"})
                    break
                duration = link["time_s"][-1]
                start = op["process_start_s"]-duration
                if start < rows[-1]["time_s"]-1e-9:
                    raise InputError("Task order reversed")
                if start > rows[-1]["time_s"]:
                    rows.append(dict(rows[-1], time_s=start, phase="wait", gun_on=False))
                append(link, start, "air_move", op["task_id"], False)
                append(mode["process"], op["process_start_s"], "dispense_move", op["task_id"], True)
                rows.append(dict(rows[-1], phase="hold", gun_on=False))
            if operations and not any(m["robot_id"] == rid for m in missing):
                last = operations[-1]
                exit_spec = next(e for e in allocation["pending_final_exits"] if e["robot_id"] == rid)
                exit_path = edges.get(exit_spec.get("path_id"))
                if exit_path is None:
                    missing.append({"robot_id": rid, "task_id": last["task_id"], "phase": "exit"})
                else:
                    append(exit_path, rows[-1]["time_s"], "air_move", last["task_id"], False)
                    if current != self.problem["robots"][rid]["initial_q"]:
                        raise InputError("Final exit does not return to the registered initial state")
            chains[rid] = rows
        unresolved = allocation["unresolved_task_ids"]
        return {"schema": "glueplan_candidate_plan/v1", "input_sha256": self.station.identity,
                "robot_chains": chains, "missing_connections": missing,
                "unresolved_task_ids": list(unresolved),
                "status": "pending_paths" if missing else "unresolved_tasks" if unresolved else "planned_pending_geometry",
                "accepted": False, "joint_verified": False, "controller_certified": False,
                "makespan_s": max(rows[-1]["time_s"] for rows in chains.values()),
                "allocation": allocation}

    def verify(self, plan, *, static_checker=None, pair_checker=None, sample_period_s=.025):
        self._assert_bound()
        if plan.get("input_sha256") != self.station.identity:
            raise InputError("Plan belongs to another station manifest")
        result = deepcopy(plan)
        # A previous successful result is input, not the outcome of this call.
        # No early return, failed callback or exception may inherit its proof.
        result.update(accepted=False, joint_verified=False, controller_certified=False,
                      actual_gun_io_observed=False)
        result.pop("verification", None)
        result.pop("witness", None)
        if plan["missing_connections"] or plan["unresolved_task_ids"]:
            return result
        if static_checker is None or (len(plan["robot_chains"]) > 1 and pair_checker is None):
            result["status"] = "geometry_callbacks_required"
            return result
        if not math.isfinite(sample_period_s) or sample_period_s <= 0:
            raise InputError("Positive sample period required")
        boundaries = {0., plan["makespan_s"]}
        for rows in plan["robot_chains"].values():
            boundaries.update(r["time_s"] for r in rows)
        samples = sorted(boundaries)
        times = [0.]
        for a, b in zip(samples, samples[1:]):
            count = max(1, math.ceil((b-a)/sample_period_s))
            if len(times)+count > 1000000:
                raise InputError("Verification sample budget exceeded")
            times.extend(a+(b-a)*i/count for i in range(1, count+1))
        # Common times are ascending. Advance over all simultaneous transitions
        # before interpolation so the last command at a boundary stays authoritative.
        cursor = {r: 0 for r in plan["robot_chains"]}
        def state(robot, rows, t):
            index = cursor[robot]
            while index+1 < len(rows) and rows[index+1]["time_s"] <= t:
                index += 1
            cursor[robot] = index
            a = rows[index]
            if index == len(rows)-1 or a["time_s"] == t:
                return a["q"]
            b = rows[index+1];alpha = (t-a["time_s"])/(b["time_s"]-a["time_s"])
            return [x+alpha*(y-x) for x,y in zip(a["q"], b["q"])]
        checks = 0
        def call_checker(checker, kind, *arguments):
            try:
                return checker(*arguments)
            except Exception as exc:
                result.update(status="geometry_callback_error", callback_kind=kind,
                              accepted=False, joint_verified=False)
                raise GeometryCallbackError(kind + " geometry callback failed", result) from exc
        for t in times:
            states = {r: state(r, nodes, t) for r, nodes in plan["robot_chains"].items()}
            for rid, q in states.items():
                if call_checker(static_checker, "static", rid, q, t) is not True:
                    result.update(status="static_rejected", witness={"robot_id": rid, "time_s": t})
                    return result
                checks += 1
            for a,b in combinations(states, 2):
                if call_checker(pair_checker, "pair", a, states[a], b, states[b], t) is not True:
                    result.update(status="pair_rejected", witness={"robots": [a,b], "time_s": t})
                    return result
                checks += 1
        result.update(status="sampled_geometry_passed", accepted=True, joint_verified=True,
                      verification={"source": "caller_supplied_geometry_callbacks", "sample_count": len(times),
                                    "check_count": checks, "sample_period_s": sample_period_s,
                                    "continuous_collision_certified": False},
                      actual_gun_io_observed=False)
        return result

