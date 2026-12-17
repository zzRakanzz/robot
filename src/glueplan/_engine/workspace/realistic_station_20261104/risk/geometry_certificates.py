"""Generate geometry certificates from a station-specific distance oracle.

The oracle owns FK, geometry, tool pose, source identities and perturbation data.
This module aligns complete motion timelines and tracks covered integer start
offsets. Its evidence is either point samples or caller-provided interval
bounds; it does not establish physical safety.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

if __package__:
    from .scheduler import ProblemError, _id, _int, _interval, _list, _number, _object, _union, parse_problem
else:
    from scheduler import ProblemError, _id, _int, _interval, _list, _number, _object, _union, parse_problem


class GeometryUnavailable(RuntimeError):
    """The oracle lacks evidence for this exact query."""


@dataclass(frozen=True)
class UnarySample:
    clearance_m: float
    process_pose_ok: bool


@dataclass(frozen=True)
class StationOracle:
    """All time values are local seconds measured from each mode's start.

    A mode must use its verified fixed park during its rounded tail. The
    caller must bind each callback to the same scene and trajectory versions.
    Unary distances cover full arm, self, tooling, static scene and all
    other parked arms. Pair distances cover complete bodies of both arms.
    """

    fixed_park_checked: Callable[[str], bool]
    unary: Callable[[str, str, float], UnarySample] | None = None
    pair: Callable[[str, str, str, float, float], float] | None = None
    # These must lower-bound an entire closed interval. A unary interval's
    # pose flag refers to the complete process subinterval, not its endpoints.
    unary_interval: Callable[[str, str, float, float], UnarySample] | None = None
    pair_interval: Callable[[str, str, str, float, float, float, float], float] | None = None


class _BudgetExhausted(RuntimeError):
    pass


def lipschitz_clearance_lower_bound(d_start_m, d_end_m, duration_s, relative_speed_bound_m_s):
    """Safe endpoint margin given a *certified* full-geometry relative speed.

    Every interior time is at most half an interval from an endpoint.
    The speed bound must hold for all surfaces relevant to the distance and
    for all modeled perturbations; a nozzle speed cap is generally insufficient.
    """
    a = _number(d_start_m, "start clearance")
    b = _number(d_end_m, "end clearance")
    dt = _number(duration_s, "duration_s", 0)
    speed = _number(relative_speed_bound_m_s, "relative_speed_bound_m_s", 0)
    return _number(min(a, b) - speed * dt / 2, "interval clearance bound")


def build_geometry_problem(
    raw_problem,
    oracle: StationOracle,
    *,
    requested_pair_offsets: dict,
    evidence_ref: str,
    samples_per_tick: int = 1,
    max_queries: int = 100_000,
    method: str = "sampled_geometry",
):
    """Return (problem, report), without trusting certificates already in input.

    requested_pair_offsets maps a tuple (candidate_a, candidate_b) to an
    inclusive [lo, hi] range in integer ticks. Only evaluated offsets are
    emitted, including a completed prefix when the query budget is exhausted.
    GeometryUnavailable always leaves evidence missing, never marks it safe.
    """
    _id(evidence_ref, "evidence_ref")
    _int(samples_per_tick, "samples_per_tick", 1)
    _int(max_queries, "max_queries", 1)
    if not isinstance(requested_pair_offsets, dict):
        raise ProblemError("requested_pair_offsets must be a mapping")
    if method not in ("sampled_geometry", "bounded_continuous_geometry"):
        raise ProblemError("unsupported geometry method")
    interval_mode = method == "bounded_continuous_geometry"
    unary_fn = oracle.unary_interval if interval_mode else oracle.unary
    pair_fn = oracle.pair_interval if interval_mode else oracle.pair
    if not callable(oracle.fixed_park_checked) or not callable(unary_fn):
        raise ProblemError("missing park or unary oracle for requested geometry method")
    if requested_pair_offsets and not callable(pair_fn):
        raise ProblemError("missing pair oracle for requested geometry method")
    out = deepcopy(_object(raw_problem, "problem"))
    # These may describe an older station. Replace rather than extend.
    out["pair_certificates"] = []
    for row in _list(out.get("candidates"), "candidates"):
        _object(row, "candidate").pop("certificate", None)
    problem = parse_problem(out)
    candidates = {c.id: c for c in problem.candidates}
    covered_pairs = []
    seen = set()
    for key, value in requested_pair_offsets.items():
        if not isinstance(key, tuple) or len(key) != 2 or any(k not in candidates for k in key):
            raise ProblemError("pair request must identify two known candidates")
        a, b = key
        if candidates[a].robot_id == candidates[b].robot_id or tuple(sorted(key)) in seen:
            raise ProblemError("pair request must identify distinct robots and be unique")
        seen.add(tuple(sorted(key)))
        lo, hi = _interval(value, f"pair request {a}/{b}")
        covered_pairs.append((a, b, lo, hi))
    covered_pairs.sort()
    used = 0
    budget_exhausted = False
    failures = []

    def query(fn, *args):
        nonlocal used, budget_exhausted
        if used >= max_queries:
            budget_exhausted = True
            raise _BudgetExhausted
        used += 1
        return fn(*args)

    rows = {row["id"]: row for row in out["candidates"]}
    dt = problem.tick_s / samples_per_tick
    eligible = {}
    # Query nominal evidence before perturbations for each mode or pair.
    scenario_order = (problem.nominal,) + tuple(s for s in problem.robust if s != problem.nominal)
    try:
        for c in sorted(problem.candidates, key=lambda mode: mode.id):
            try:
                park_ok = query(oracle.fixed_park_checked, c.id) is True
            except GeometryUnavailable:
                park_ok = False
            if not park_ok:
                failures.append({"candidate_id": c.id, "reason": "fixed_park_not_certified"})
                continue
            rows[c.id]["certificate"] = {
                "method": method,
                "evidence_ref": f"{evidence_ref}#candidate={c.id}",
                "returns_to_fixed_park_and_checks_other_parks": True,
                "full_process_pose_checked": True,
                "by_scenario": {},
            }
            for scenario in scenario_order:
                minimum = float("inf")
                pose_ok = True
                try:
                    for i in range(c.duration_ticks * samples_per_tick + (not interval_mode)):
                        sample = (query(unary_fn, c.id, scenario, i * dt, (i + 1) * dt)
                                  if interval_mode else query(unary_fn, c.id, scenario, i * dt))
                        if not isinstance(sample, UnarySample):
                            raise ProblemError("unary geometry oracle did not return UnarySample")
                        minimum = min(minimum, _number(sample.clearance_m, "unary clearance"))
                        pose_ok &= sample.process_pose_ok is True
                except GeometryUnavailable:
                    failures.append({"candidate_id": c.id, "scenario": scenario,
                                     "reason": "unary_geometry_missing"})
                    continue
                if not pose_ok:
                    failures.append({"candidate_id": c.id, "scenario": scenario,
                                     "reason": "process_pose_violation"})
                    continue
                rows[c.id]["certificate"]["by_scenario"][scenario] = minimum
                eligible[c.id, scenario] = minimum >= problem.warning_distance_m
        for a, b, lo, hi in covered_pairs:
            da, db = candidates[a].duration_ticks, candidates[b].duration_ticks
            lo, hi = max(lo, 1 - db), min(hi, da - 1)
            if hi < lo:
                continue
            row = {
                "a": a, "b": b, "method": method,
                "evidence_ref": f"{evidence_ref}#pair={a},{b}",
                "checked_clearance_m": problem.warning_distance_m, "by_scenario": {},
            }
            out["pair_certificates"].append(row)
            for scenario in scenario_order:
                if not (eligible.get((a, scenario)) and eligible.get((b, scenario))):
                    continue
                forbidden = []
                for offset in range(lo, hi + 1):
                    shift = offset * samples_per_tick
                    begin = max(0, shift)
                    end = min(da * samples_per_tick, shift + db * samples_per_tick)
                    safe = True
                    try:
                        for i in range(begin, end + (not interval_mode)):
                            dist = (query(pair_fn, a, b, scenario, i * dt, (i + 1) * dt,
                                          (i - shift) * dt, (i + 1 - shift) * dt)
                                    if interval_mode else
                                    query(pair_fn, a, b, scenario, i * dt, (i - shift) * dt))
                            if _number(dist, "pair clearance") < problem.warning_distance_m:
                                safe = False
                                break  # a single witnessed violation rules out this offset
                    except GeometryUnavailable:
                        failures.append({"a": a, "b": b, "scenario": scenario, "offset": offset,
                                         "reason": "pair_geometry_missing"})
                        safe = False
                    if not safe:
                        forbidden.append((offset, offset))
                    # Publish only a completed prefix, including any checked failures.
                    row["by_scenario"][scenario] = {
                        "offset_bounds": [lo, offset],
                        "forbidden": [list(span) for span in _union(forbidden)],
                    }
    except _BudgetExhausted:
        pass
    parse_problem(out)
    return out, {
        "geometry_queries": used, "query_budget": max_queries, "budget_exhausted": budget_exhausted,
        "method": method, "samples_per_tick": samples_per_tick, "sampling_period_s": dt,
        "coverage": "supplied interval lower bounds" if interval_mode else "queried points in time only",
        "scenario_scope": "declared coherent scenarios; no real-world calibration is inferred",
        "missing_evidence_and_pose_failures": failures, "scene_id": problem.scene_id,
        "supports_continuous_time_safety_claim": False,
    }


def build_sampled_problem(raw_problem, oracle: StationOracle, **options):
    return build_geometry_problem(raw_problem, oracle, method="sampled_geometry", **options)
