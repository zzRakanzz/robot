"""Allocate and time complete dispensing motions using supplied geometry certificates.

No kinematics, contact solver, or physical uncertainty model is implicit here.
Run with: python scheduler.py problem.json --mode both --node-budget 100000
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path
import sys
from time import perf_counter


Interval = tuple[int, int]  # closed integer interval


class ProblemError(ValueError):
    """Malformed or incompatible certificate input."""


def _object(value, label):
    if not isinstance(value, dict):
        raise ProblemError(f"{label} must be an object")
    return value


def _list(value, label):
    if not isinstance(value, list):
        raise ProblemError(f"{label} must be a list")
    return value


def _id(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ProblemError(f"{label} must be a nonempty string")
    return value


def _int(value, label, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ProblemError(f"{label} is not a valid integer")
    return value


def _number(value, label, minimum=None, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ProblemError(f"{label} must be finite")
    if (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ProblemError(f"{label} is out of range")
    return value


def _unique_ids(value, label):
    result = tuple(_id(item, label) for item in _list(value, label))
    if len(set(result)) != len(result):
        raise ProblemError(f"{label} contains duplicate ids")
    return result


def _interval(value, label):
    items = _list(value, label)
    if len(items) != 2:
        raise ProblemError(f"{label} must contain [lo, hi]")
    lo, hi = (_int(item, label) for item in items)
    if hi < lo:
        raise ProblemError(f"{label} has inverted endpoints")
    return lo, hi


def _union(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1] + 1:
            lo, hi = result[-1][0], max(hi, result[-1][1])
            result[-1] = lo, hi
        else:
            result.append((lo, hi))
    return tuple(result)


def _subtract(intervals, cuts):
    """Subtract closed integer cuts from a small union of intervals."""
    result = tuple(intervals)
    for cut_lo, cut_hi in _union(cuts):
        next_result = []
        for lo, hi in result:
            if hi < cut_lo or lo > cut_hi:
                next_result.append((lo, hi))
            else:
                if lo < cut_lo:
                    next_result.append((lo, cut_lo - 1))
                if cut_hi < hi:
                    next_result.append((cut_hi + 1, hi))
        result = tuple(next_result)
    return result


@dataclass(frozen=True)
class Candidate:
    id: str
    seam_id: str
    robot_id: str
    approach_s: float
    process_s: float
    exit_s: float
    duration_ticks: int
    evidence_ref: str | None
    certificate_method: str | None
    parked_robots_checked: bool
    full_process_checked: bool
    clearance: dict


@dataclass(frozen=True)
class PairCertificate:
    evidence_ref: str
    method: str
    checked_clearance_m: float
    by_scenario: dict


@dataclass(frozen=True)
class Problem:
    scene_id: str
    required_seams: tuple[str, ...]
    tick_s: float
    horizon_ticks: int
    warning_distance_m: float
    nominal: str
    robust: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    pairs: dict


def _method(value, label):
    if value not in ("sampled_geometry", "bounded_continuous_geometry"):
        raise ProblemError(f"{label}: unsupported geometry evidence method")
    return value


def parse_problem(raw) -> Problem:
    raw = _object(raw, "problem")
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ProblemError("expected schema_version=1")
    scene_id = _id(raw.get("scene_id"), "scene_id")
    required = _unique_ids(raw.get("required_seams"), "required_seams")
    if not required:
        raise ProblemError("at least one required seam is needed")
    tick = _number(raw.get("tick_s"), "tick_s", positive=True)
    horizon = _int(raw.get("horizon_ticks"), "horizon_ticks", 1)
    threshold = _number(raw.get("warning_distance_m", 0.01), "warning_distance_m", 0.01)
    scenarios = _object(raw.get("scenarios"), "scenarios")
    nominal = _id(scenarios.get("nominal"), "scenarios.nominal")
    robust = _unique_ids(scenarios.get("robust"), "scenarios.robust")
    if nominal not in robust or len(robust) < 2:
        raise ProblemError("robust scenarios must include nominal and at least one perturbation")
    modes = {}
    for raw_mode in _list(raw.get("candidates"), "candidates"):
        row = _object(raw_mode, "candidate")
        mode_id = _id(row.get("id"), "candidate.id")
        seam = _id(row.get("seam_id"), f"{mode_id}.seam_id")
        robot = _id(row.get("robot_id"), f"{mode_id}.robot_id")
        if mode_id in modes or seam not in required:
            raise ProblemError(f"{mode_id}: duplicate id or unknown seam")
        approach = _number(row.get("approach_s"), f"{mode_id}.approach_s", 0)
        process = _number(row.get("process_s"), f"{mode_id}.process_s", positive=True)
        exit_time = _number(row.get("exit_s"), f"{mode_id}.exit_s", 0)
        duration = int((sum(map(Decimal, map(str, (approach, process, exit_time)))) /
                        Decimal(str(tick))).to_integral_value(rounding=ROUND_CEILING))
        evidence_ref = method = None
        park = process_checked = False
        values = {}
        if row.get("certificate") is not None:
            cert = _object(row["certificate"], f"{mode_id}.certificate")
            evidence_ref = _id(cert.get("evidence_ref"), f"{mode_id}.evidence_ref")
            method = _method(cert.get("method"), mode_id)
            park = cert.get("returns_to_fixed_park_and_checks_other_parks") is True
            process_checked = cert.get("full_process_pose_checked") is True
            for scenario, value in _object(cert.get("by_scenario"), f"{mode_id}.by_scenario").items():
                if scenario not in robust:
                    raise ProblemError(f"{mode_id}: unknown scenario {scenario}")
                values[scenario] = _number(value, f"{mode_id}.{scenario}.clearance_m")
        modes[mode_id] = Candidate(mode_id, seam, robot, approach, process, exit_time,
                                   duration, evidence_ref, method, park, process_checked, values)
    pairs = {}
    for raw_pair in _list(raw.get("pair_certificates", []), "pair_certificates"):
        row = _object(raw_pair, "pair certificate")
        a, b = (_id(row.get(key), f"pair.{key}") for key in ("a", "b"))
        if a not in modes or b not in modes or modes[a].robot_id == modes[b].robot_id:
            raise ProblemError(f"{a}/{b}: pair must identify candidates of different robots")
        key = tuple(sorted((a, b)))
        if key in pairs:
            raise ProblemError(f"{a}/{b}: duplicate pair")
        method = _method(row.get("method"), f"{a}/{b}")
        evidence_ref = _id(row.get("evidence_ref"), f"{a}/{b}.evidence_ref")
        checked = _number(row.get("checked_clearance_m"), f"{a}/{b}.checked_clearance_m", positive=True)
        values = {}
        for scenario, raw_entry in _object(row.get("by_scenario"), f"{a}/{b}.by_scenario").items():
            if scenario not in robust:
                raise ProblemError(f"{a}/{b}: unknown scenario {scenario}")
            entry = _object(raw_entry, f"{a}/{b}.{scenario}")
            lo, hi = _interval(entry.get("offset_bounds"), f"{a}/{b}.{scenario}.offset_bounds")
            cuts = [_interval(item, f"{a}/{b}.{scenario}.forbidden")
                    for item in _list(entry.get("forbidden"), f"{a}/{b}.{scenario}.forbidden")]
            if any(cut_lo < lo or cut_hi > hi for cut_lo, cut_hi in cuts):
                raise ProblemError(f"{a}/{b}.{scenario}: forbidden offset outside certified bounds")
            if a != key[0]:
                lo, hi = -hi, -lo
                cuts = [(-cut_hi, -cut_lo) for cut_lo, cut_hi in cuts]
            values[scenario] = ((lo, hi), _union(cuts))
        pairs[key] = PairCertificate(evidence_ref, method, checked, values)
    return Problem(scene_id, required, tick, horizon, threshold, nominal, robust,
                   tuple(modes.values()), pairs)


def _unary_reasons(candidate, problem, scenarios):
    reasons = []
    if candidate.evidence_ref is None:
        reasons.append("missing_geometry_certificate")
    if not candidate.parked_robots_checked:
        reasons.append("missing_fixed_park_evidence")
    if not candidate.full_process_checked:
        reasons.append("missing_full_process_pose_evidence")
    if candidate.duration_ticks > problem.horizon_ticks:
        reasons.append("exceeds_horizon")
    for scenario in scenarios:
        if scenario not in candidate.clearance:
            reasons.append(f"missing_scenario:{scenario}")
        elif candidate.clearance[scenario] < problem.warning_distance_m:
            reasons.append(f"warning_distance_violation:{scenario}")
    return reasons


def _relative_cuts(problem, first, second, scenarios):
    """Forbidden offsets start(second)-start(first), with unknown overlaps excluded."""
    overlap = (1 - second.duration_ticks, first.duration_ticks - 1)
    if first.robot_id == second.robot_id:
        return (overlap,)
    key = tuple(sorted((first.id, second.id)))
    pair = problem.pairs.get(key)
    if pair is None or pair.checked_clearance_m < problem.warning_distance_m:
        return (overlap,)
    safe = (overlap,)
    for scenario in scenarios:
        entry = pair.by_scenario.get(scenario)
        if entry is None:
            return (overlap,)
        (lo, hi), cuts = entry
        if first.id != key[0]:
            lo, hi = -hi, -lo
            cuts = tuple((-cut_hi, -cut_lo) for cut_lo, cut_hi in cuts)
        safe = _subtract(tuple((max(a, lo), min(b, hi)) for a, b in safe
                               if max(a, lo) <= min(b, hi)), cuts)
    return _subtract((overlap,), safe)


def solve(problem: Problem, *, mode="robust", node_budget=100_000):
    """Exact finite-grid branch and bound if it finishes within its node budget."""
    if mode not in ("nominal", "robust"):
        raise ProblemError("mode must be nominal or robust")
    _int(node_budget, "node_budget", 1)
    started = perf_counter()
    scenarios = (problem.nominal,) if mode == "nominal" else problem.robust
    eligible = {sid: [] for sid in problem.required_seams}
    rejected = {}
    for candidate in problem.candidates:
        reasons = _unary_reasons(candidate, problem, scenarios)
        if reasons:
            rejected[candidate.id] = reasons
        else:
            eligible[candidate.seam_id].append(candidate)
    for group in eligible.values():
        group.sort(key=lambda c: (c.duration_ticks, c.robot_id, c.id))
    missing = [sid for sid, group in eligible.items() if not group]
    minimums = {sid: group[0].duration_ticks for sid, group in eligible.items() if group}
    robots = {c.robot_id for group in eligible.values() for c in group}
    bound = None if missing else max(max(minimums.values()),
                                    (sum(minimums.values()) + len(robots) - 1) // len(robots))
    nodes = 0
    exhausted = False
    best = None
    limit = problem.horizon_ticks + 1  # strict incumbent
    relative_cache = {}

    def relative(first, second):
        key = first.id, second.id
        if key not in relative_cache:
            relative_cache[key] = _relative_cuts(problem, first, second, scenarios)
        return relative_cache[key]

    def domains(c, placed):
        latest = limit - 1 - c.duration_ticks
        if latest < 0:
            return ()
        cuts = [(start + lo, start + hi) for other, start in placed
                for lo, hi in relative(other, c)]
        return _subtract(((0, latest),), cuts)

    def search(remaining, placed, max_finish):
        nonlocal nodes, exhausted, best, limit
        if max_finish >= limit or limit == bound:
            return
        if nodes == node_budget:
            exhausted = True
            return
        nodes += 1
        if not remaining:
            best, limit = tuple(placed), max_finish
            return
        chosen = None
        choices = ()
        size = None
        for sid in remaining:
            options = [(c, domains(c, placed)) for c in eligible[sid]]
            total = sum(hi - lo + 1 for _, spans in options for lo, hi in spans)
            if total == 0:
                return
            if size is None or (total, sid) < (size, chosen):
                chosen, choices, size = sid, options, total
        rest = tuple(sid for sid in remaining if sid != chosen)
        choices.sort(key=lambda x: (x[1][0][0] + x[0].duration_ticks if x[1] else math.inf, x[0].id))
        for c, spans in choices:
            for lo, hi in spans:
                for start in range(lo, hi + 1):
                    finish = start + c.duration_ticks
                    if finish >= limit:
                        break
                    search(rest, placed + [(c, start)], max(max_finish, finish))
                    if exhausted or limit == bound:
                        return

    if not missing and bound <= problem.horizon_ticks:
        search(tuple(sorted(problem.required_seams)), [], 0)
    assignments = None
    used_methods = set()
    pair_evidence = {}
    if best is not None:
        assignments = []
        ordered = sorted(best, key=lambda item: (item[1], item[0].robot_id, item[0].id))
        for idx, (c, start) in enumerate(ordered):
            used_methods.add(c.certificate_method)
            assignments.append({
                "seam_id": c.seam_id, "robot_id": c.robot_id, "candidate_id": c.id,
                "start_tick": start, "end_tick": start + c.duration_ticks,
                "start_s": start * problem.tick_s, "end_s": (start + c.duration_ticks) * problem.tick_s,
                "approach_s": c.approach_s, "process_s": c.process_s, "exit_s": c.exit_s,
                "minimum_reported_clearance_m": min(c.clearance[s] for s in scenarios),
                "evidence_ref": c.evidence_ref,
            })
            for other, other_start in ordered[:idx]:
                delta = start - other_start
                if any(lo <= delta <= hi for lo, hi in relative(other, c)):
                    raise RuntimeError("internal schedule verification failure")
                if start < other_start + other.duration_ticks and other_start < start + c.duration_ticks:
                    key = tuple(sorted((c.id, other.id)))
                    cert = problem.pairs[key]
                    used_methods.add(cert.method)
                    pair_evidence["|".join(key)] = cert.evidence_ref
    status = ("FEASIBLE_BUDGET" if exhausted else "OPTIMAL_ON_GRID") if best is not None else (
        "NO_PLAN_BUDGET" if exhausted else "INFEASIBLE_IN_CATALOGUE")
    reason = ("budget_limit" if exhausted else "minimum_makespan_certified") if best is not None else (
        "no_eligible_certified_mode" if missing else "budget_limit" if exhausted else
        "duration_lower_bound_exceeds_horizon" if bound > problem.horizon_ticks else
        "no_schedule_satisfies_known_constraints")
    return {
        "schema_version": 1, "scene_id": problem.scene_id, "mode": mode,
        "scenario_ids": list(scenarios), "warning_distance_m": problem.warning_distance_m,
        "status": status, "reason_code": reason, "has_complete_schedule": best is not None,
        "required_seams": list(problem.required_seams),
        "seams_without_unary_candidate": missing,
        "unscheduled_seams": [] if best is not None else list(problem.required_seams),
        "rejected_candidates": rejected, "assignments": assignments,
        "makespan_ticks": limit if best is not None else None,
        "makespan_s": limit * problem.tick_s if best is not None else None,
        "makespan_lower_bound_ticks": limit if status == "OPTIMAL_ON_GRID" else bound,
        "initial_lower_bound_ticks": bound,
        "nodes_visited": nodes, "node_budget": node_budget, "budget_exhausted": exhausted,
        "search_elapsed_s": perf_counter() - started,
        "geometry_evidence_methods": sorted(used_methods), "pair_evidence_refs": pair_evidence,
        "parking_contract": "each complete mode begins and ends at its robot's fixed verified park; every unary certificate checks the other robots parked",
        "scope": "supplied trajectory catalogue, start-time grid, horizon, and finite scenarios",
        "physical_execution_authorized": False,
        "collision_probability_estimated": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--mode", choices=("nominal", "robust", "both"), default="both")
    parser.add_argument("--node-budget", type=int, default=100_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        problem = parse_problem(json.loads(args.problem.read_text(encoding="utf-8-sig")))
        modes = ("nominal", "robust") if args.mode == "both" else (args.mode,)
        output = {mode: solve(problem, mode=mode, node_budget=args.node_budget) for mode in modes}
        data = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(data, encoding="utf-8")
        else:
            sys.stdout.write(data)
    except (ProblemError, OSError, ValueError) as exc:
        print(f"risk scheduler input error: {exc}", file=sys.stderr)
        return 2
    return 0 if all(item["has_complete_schedule"] for item in output.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
