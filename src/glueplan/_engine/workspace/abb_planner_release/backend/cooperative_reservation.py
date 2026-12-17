"""Prioritised time reservations for fixed, independently checked arm routes.

This module does not solve IK, invent geometry evidence, alter process paths,
or certify continuous time. It schedules whole closed-park jobs; a caller-owned
distance oracle checks both complete moving arms at their actual local times.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, isfinite
from time import perf_counter


METHOD_ID = "side_priority_time_reservation"


def _number(value, name, lower=0.):
    if type(value) not in (int, float) or not isfinite(value) or value < lower:
        raise ValueError(f"{name} must be finite and >= {lower}")
    return float(value)


@dataclass(frozen=True)
class Job:
    candidate_id: str
    seam_id: str
    robot_id: str
    duration_s: float
    knots_s: tuple
    route_sha256: str
    evidence_ref: str
    earliest_s: float


def prepare_jobs(entries, *, warning_m=.01, scenarios=("nominal",)):
    """Validate explicit upstream contracts; this is not a proof authority.

    Entry = {candidate_id, route: native motion mode, unary_certificate:
      {evidence_ref, full_route_checked, returns_to_fixed_park,
       parked_peers_checked, self_clearance_m, clearance_by_scenario_m}}.
    Each seam occurs once: route/mode/owner selection belongs upstream.
    """
    jobs, ids, seams = [], set(), set()
    for entry in entries:
        route, cert = entry["route"], entry["unary_certificate"]
        cid, sid, rid = entry["candidate_id"], route["segment_id"], route["robot_id"]
        if not all(isinstance(v, str) and v for v in (cid, sid, rid)) or cid in ids or sid in seams:
            raise ValueError("One unique identified route per seam is required")
        if (not cert.get("evidence_ref") or not cert.get("full_route_checked")
                or not cert.get("returns_to_fixed_park") or not cert.get("parked_peers_checked")):
            raise ValueError("Missing upstream full-route and fixed-park contract")
        if _number(cert.get("self_clearance_m"), "self clearance") < .001:
            raise ValueError("Upstream self clearance is below 1 mm")
        if any(_number(cert.get("clearance_by_scenario_m", {}).get(s), "scenario clearance") < warning_m
               for s in scenarios):
            raise ValueError("Missing or unsafe upstream scenario")
        cursor, knots, previous, initial = 0., [], None, None
        for phase in ("approach", "dispense", "exit"):
            block = route["phases"][phase]
            times, configs = block["t_s"], block["q"]
            if len(times) < 2 or len(times) != len(configs) or times[0] != 0.:
                raise ValueError("Three nonempty phases with local time zero are required")
            values = [_number(t, "phase time") for t in times]
            if any(a >= b for a, b in zip(values, values[1:])):
                raise ValueError("Phase times must strictly increase")
            if any(len(q) != 7 or any(type(x) not in (int, float) or not isfinite(x) for x in q) for q in configs):
                raise ValueError("Each state must contain E1 and six finite angles")
            if previous is not None and any(abs(a-b) > 1e-8 for a, b in zip(previous, configs[0])):
                raise ValueError("Phase joint states must be continuous")
            initial = configs[0] if initial is None else initial
            previous = configs[-1]
            knots.extend(cursor + t for t in values)
            cursor += values[-1]
        if any(abs(a-b) > 1e-8 for a, b in zip(initial, previous)):
            raise ValueError("The route does not return to its initial fixed park")
        digest = sha256(json.dumps(route, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        jobs.append(Job(cid, sid, rid, cursor, tuple(sorted(set(knots))), digest,
                        cert["evidence_ref"], _number(entry.get("earliest_s", 0.), "earliest time")))
        ids.add(cid); seams.add(sid)
    return jobs


def _samples(a, start_a, b, start_b, step):
    lo, hi = max(start_a, start_b), min(start_a + a.duration_s, start_b + b.duration_s)
    if lo > hi + 1e-10:
        return []
    count = int(ceil(max(0., hi-lo) / step))
    return sorted({round(lo, 12), round(hi, 12),
        *(round(lo + k*step, 12) for k in range(1, count) if lo + k*step < hi),
        *(round(start_a+t, 12) for t in a.knots_s if lo <= start_a+t <= hi),
        *(round(start_b+t, 12) for t in b.knots_s if lo <= start_b+t <= hi)})


def _reading(value):
    if isinstance(value, dict):
        distance = value.get("distance_m", value.get("minimum_clearance_m"))
        contact = value.get("intersecting", value.get("contact_at_sample", False))
    else:
        distance, contact = value, False
    if type(distance) not in (int, float) or not isfinite(distance) or distance < 0 or type(contact) is not bool:
        return None
    return float(distance), contact


def _pair(a, start_a, b, start_b, callback, *, step, warning, cache=None):
    if a.robot_id == b.robot_id:
        safe = min(start_a+a.duration_s, start_b+b.duration_s) <= max(start_a, start_b) + 1e-10
        return {"safe": safe, "samples": 0, "minimum_clearance_m": None,
                "reason": None if safe else "SAME_ROBOT_OVERLAP", "a": a.candidate_id, "b": b.candidate_id}
    times = _samples(a, start_a, b, start_b, step)
    result = dict(safe=True, samples=0, minimum_clearance_m=None, reason=None,
                  a=a.candidate_id, b=b.candidate_id,
                  start_a_s=start_a, start_b_s=start_b,
                  checked_offset_s=round(start_b-start_a, 12), actual_callback_queries=0,
                  relies_on_checked_fixed_parks_outside_overlap=True)
    for time in times:
        ta, tb = max(0., min(a.duration_s, time-start_a)), max(0., min(b.duration_s, time-start_b))
        key = (a.route_sha256, round(ta, 12), b.route_sha256, round(tb, 12))
        if cache is None or key not in cache:
            value = _reading(callback(a.candidate_id, ta, b.candidate_id, tb))
            result["actual_callback_queries"] += 1
            if cache is not None:
                cache[key] = value
        else:
            value = cache[key]
        result["samples"] += 1
        if value is None:
            result.update(safe=False, reason="DISTANCE_UNKNOWN", failed_time_s=time)
            return result
        distance, contact = value
        result["minimum_clearance_m"] = (distance if result["minimum_clearance_m"] is None
                                          else min(result["minimum_clearance_m"], distance))
        if contact or distance < warning:
            result.update(safe=False, reason="CONTACT" if contact else "BELOW_WARNING",
                          failed_time_s=time, failed_distance_m=distance)
            return result
    return result


def audit_reservations(jobs, assignments, distance_callback, *, sample_step_s=.05, warning_m=.01):
    """Fresh all-pair audit, bypassing the search cache and side partition."""
    by_id = {j.candidate_id: j for j in jobs}
    if len(assignments) != len(jobs) or {r["candidate_id"] for r in assignments} != set(by_id):
        return {"valid": False, "reason": "INCOMPLETE_ROUTES", "pairs": []}
    pairs = [_pair(by_id[a["candidate_id"]], a["start_s"], by_id[b["candidate_id"]], b["start_s"],
                   distance_callback, step=sample_step_s, warning=warning_m)
             for a, b in combinations(assignments, 2)]
    return {"valid": all(p["safe"] for p in pairs), "pairs": pairs,
            "fresh_callback_queries": sum(p.get("actual_callback_queries", 0) for p in pairs),
            "scope": "all_robot_pairs_at_actual_final_times_including_cross_side"}


def plan_reservations(entries, distance_callback, *, robot_sides, robot_priority=None,
                      required_seam_ids=None, tick_s=.1, sample_step_s=.05, warning_m=.01,
                      scenarios=("nominal",), max_start_ticks=None):
    """Plan each side independently, then merge against actual timed obstacles.

    The lower-priority whole job may wait at its checked fixed park. It is not
    split mid-process, rescaled, spatially replanned or declared optimal.
    Callback signature: (candidate_a, local_s_a, candidate_b, local_s_b) ->
    finite distance_m, or {distance_m, intersecting}; unknown fails closed.
    """
    tick_s = _number(tick_s, "tick_s", 1e-9)
    sample_step_s = _number(sample_step_s, "sample_step_s", 1e-9)
    warning_m = _number(warning_m, "warning_m", 1e-9)
    jobs = prepare_jobs(entries, warning_m=warning_m, scenarios=scenarios)
    robots = list(dict.fromkeys(j.robot_id for j in jobs))
    priority = robots if robot_priority is None else list(robot_priority)
    if len(priority) != len(set(priority)) or not set(robots) <= set(priority) or not set(robots) <= set(robot_sides):
        raise ValueError("Declare each active robot's unique priority and side")
    side_order = list(dict.fromkeys(robot_sides[r] for r in priority if r in robots))
    required = list(j.seam_id for j in jobs) if required_seam_ids is None else list(required_seam_ids)
    if len(required) != len(set(required)) or not {j.seam_id for j in jobs} <= set(required):
        raise ValueError("Required seam IDs must include each input route exactly once")
    horizon = (sum(ceil(j.duration_s/tick_s) for j in jobs) + len(jobs) if max_start_ticks is None else max_start_ticks)
    if type(horizon) is not int or horizon < 0:
        raise ValueError("max_start_ticks must be a nonnegative integer")
    cache, stats = {}, {"start_time_trials": 0, "pair_trials": 0, "distance_queries": 0}
    checks, rejected, first, final = [], [], {}, []

    def place(job, minimum, reservations, stage):
        for tick in range(max(0, ceil((minimum-1e-10)/tick_s)), horizon+1):
            stats["start_time_trials"] += 1
            start, safe = tick*tick_s, True
            for other, other_start in reservations:
                check = _pair(other, other_start, job, start, distance_callback,
                              step=sample_step_s, warning=warning_m, cache=cache)
                stats["pair_trials"] += 1
                stats["distance_queries"] += check.get("actual_callback_queries", 0)
                if not check["safe"]:
                    safe = False
                    if len(rejected) < 50:
                        rejected.append({**check, "stage": stage})
                    break
            if safe:
                return start
        return None

    for side in side_order:
        reservations = []
        for robot in priority:
            if robot not in robots or robot_sides[robot] != side:
                continue
            ready = 0.
            for job in (j for j in jobs if j.robot_id == robot):
                start = place(job, max(ready, job.earliest_s), reservations, "within_side")
                if start is None:
                    break
                first[job.candidate_id] = start
                reservations.append((job, start))
                ready = ceil((start+job.duration_s-1e-10)/tick_s)*tick_s

    reservations = []
    for side in side_order:
        for robot in priority:
            if robot not in robots or robot_sides[robot] != side:
                continue
            ready = 0.
            for job in (j for j in jobs if j.robot_id == robot):
                if job.candidate_id not in first:
                    break
                start = place(job, max(ready, first[job.candidate_id]), reservations, "cross_side_merge")
                if start is None:
                    break
                reservations.append((job, start))
                end = start+job.duration_s
                ready = ceil((end-1e-10)/tick_s)*tick_s
                final.append(dict(seam_id=job.seam_id, robot_id=job.robot_id, candidate_id=job.candidate_id,
                    start_s=start, end_s=end, reserved_end_s=ready,
                    independent_side_start_s=first[job.candidate_id],
                    wait_at_fixed_park_s=start-job.earliest_s, route_sha256=job.route_sha256,
                    unary_evidence_ref=job.evidence_ref))
    audit = audit_reservations(jobs, final, distance_callback, sample_step_s=sample_step_s, warning_m=warning_m)
    missing = [sid for sid in required if sid not in {r["seam_id"] for r in final}]
    complete = not missing and audit["valid"]
    return dict(algorithm_id=METHOD_ID, status="COMPLETE_SAMPLED" if complete else "PARTIAL_OR_UNVERIFIED",
        scope="fixed_complete_routes_priority_time_reservations_not_spatial_replanning",
        has_complete_schedule=complete, assignments=final, missing_required_seams=missing,
        makespan_s=max((r["reserved_end_s"] for r in final), default=0.) if audit["valid"] else None,
        tick_s=tick_s, sample_step_s=sample_step_s, warning_m=warning_m,
        robot_priority=priority, robot_sides=robot_sides, statistics=stats,
        rejected_start_examples=rejected, audit=audit,
        continuous_time_guarantee=False, optimality_claim=False,
        physical_execution_authorized=False, full_route_geometry_reused_from_explicit_unary_evidence=True)


def solve_reservations(scene_id, selected, routes, pairs, mode, robot_sides, *,
                       check_pair=None, progress=lambda _: None, tick_s=.1,
                       robot_priority=None, max_new_pair_checks=32):
    """Native worker adapter, returning ``(scheduled, raw_risk_problem)``.

    ``routes`` uses {id: (candidate, mode, origin)} with owners bound upstream.
    ``check_pair(a_id, b_id, offset_ticks)`` may return a genuine native pair
    certificate for that checked offset, or None. The adapter never converts
    absent evidence into a distance. All scene/frame/hash binding belongs to
    the authority supplying ``routes`` and ``pairs`` (the current Station).

    This first implementation selects shortest complete modes and moves whole
    jobs in time; it does not alter q(t), jointly optimise ownership, or reroute
    air motions. Unknown overlap is forbidden. Nonoverlap relies on the signed
    return-to-park + parked-peer contract, including before/after-job waiting.
    """
    from evidence import SCENARIOS, WARNING_M, eligible
    from risk_integration import current_problem
    from scenario_risk import audit_schedule

    began = perf_counter()
    if mode not in ("nominal", "robust"):
        raise ValueError("Reservation safety supports nominal or declared robust scenarios")
    required_scenarios = SCENARIOS if mode == "robust" else SCENARIOS[:1]
    if abs(_number(tick_s, "tick_s", 1e-9)-.1) > 1e-12:
        raise ValueError("Native certificate offsets currently require the existing 0.1 s grid")
    if type(max_new_pair_checks) is not int or max_new_pair_checks < 0:
        raise ValueError("max_new_pair_checks must be a nonnegative integer")
    selected = list(selected)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select unique identified seams")
    grouped = {sid: [] for sid in selected}
    for key, entry in routes.items():
        c, route, _ = entry
        if c["seam_id"] in grouped and eligible(c, mode):
            if key != c["id"] or (route["segment_id"], route["robot_id"]) != (c["seam_id"], c["robot_id"]):
                raise ValueError("Candidate and native mode identity differ")
            grouped[c["seam_id"]].append((key, entry))
    chosen = {}
    for sid in selected:
        if grouped[sid]:
            key, entry = min(grouped[sid], key=lambda row: (
                sum(row[1][0][n] for n in ("approach_s", "process_s", "exit_s")), row[0]))
            chosen[key] = entry
    checked = [sid for sid in selected if grouped[sid]]
    missing = [sid for sid in selected if not grouped[sid]]
    robots = list(dict.fromkeys(chosen[k][0]["robot_id"] for k in chosen))
    priority = sorted(robots) if robot_priority is None else list(robot_priority)
    if len(priority) != len(set(priority)) or not set(robots) <= set(priority) or not set(robots) <= set(robot_sides):
        raise ValueError("Every active robot needs a priority and an explicit station side")
    sides = list(dict.fromkeys(robot_sides[r] for r in priority if r in robots))
    durations = {key: ceil(sum(c[n] for n in ("approach_s", "process_s", "exit_s"))/tick_s)
                 for key, (c, _, _) in chosen.items()}
    horizon = sum(durations.values()) + len(selected) + 1
    certificates = list(pairs)
    generated, checks = [], []
    stats = dict(start_time_trials=0, pair_checks=0, certificate_cache_hits=0,
                 actual_pair_callback_calls=0, unknown_overlap_rejections=0,
                 checked_conflict_rejections=0, callback_wall_s=0.)

    def lookup(a, b, offset, *, with_certificate=False):
        for certificate in reversed(certificates):
            if (certificate.get("a"), certificate.get("b")) == (a, b):
                signed = offset
            elif (certificate.get("a"), certificate.get("b")) == (b, a):
                signed = -offset
            else:
                continue
            if certificate.get("checked_clearance_m", -1.) < WARNING_M or not certificate.get("evidence_ref"):
                continue
            statuses = []
            for scenario in required_scenarios:
                item = certificate.get("by_scenario", {}).get(scenario)
                if not isinstance(item, dict) or "offset_bounds" not in item:
                    break
                lo, hi = item["offset_bounds"]
                if not lo <= signed <= hi:
                    break
                statuses.append(not any(start <= signed <= end for start, end in item.get("forbidden", [])))
            if len(statuses) == len(required_scenarios):
                return (all(statuses), certificate) if with_certificate else all(statuses)
        return None

    def compatible(a, sa, b, sb):
        stats["pair_checks"] += 1
        if sa+durations[a] <= sb or sb+durations[b] <= sa:
            return True, None
        if chosen[a][0]["robot_id"] == chosen[b][0]["robot_id"]:
            return False, "SAME_ROBOT_OVERLAP"
        offset = sb-sa
        known = lookup(a, b, offset)
        if known is not None:
            stats["certificate_cache_hits"] += 1
        elif check_pair is not None and stats["actual_pair_callback_calls"] < max_new_pair_checks:
            callback_began = perf_counter()
            certificate = check_pair(a, b, offset)
            stats["callback_wall_s"] += perf_counter()-callback_began
            stats["actual_pair_callback_calls"] += 1
            if certificate is not None:
                if not isinstance(certificate, dict) or {certificate.get("a"), certificate.get("b")} != {a, b}:
                    raise ValueError("The physical callback returned a certificate for different routes")
                certificates.append(certificate)
                known = lookup(a, b, offset)
                if known is None:
                    certificates.pop()
                    raise ValueError("The callback receipt does not cover the requested offset in every scenario")
                generated.append(certificate)
        if known is None:
            stats["unknown_overlap_rejections"] += 1
            return False, "UNKNOWN_OFFSET_EVIDENCE"
        if not known:
            stats["checked_conflict_rejections"] += 1
        return known, None if known else "CHECKED_DYNAMIC_CONFLICT"

    rejected_examples = []

    def earliest(key, lower, reservations, stage):
        start = lower
        while start <= horizon:
            stats["start_time_trials"] += 1
            retry = None
            for other, other_start in reservations:
                safe, reason = compatible(other, other_start, key, start)
                if not safe:
                    # Missing overlap evidence may safely use a nonoverlap only
                    # because both upstream routes check all fixed peer parks.
                    retry = max(start+1, other_start+durations[other]) if reason == "UNKNOWN_OFFSET_EVIDENCE" else start+1
                    if len(rejected_examples) < 50:
                        rejected_examples.append(dict(a=other, b=key, offset_ticks=start-other_start,
                                                      reason=reason, stage=stage))
                    break
            if retry is None:
                return start
            start = retry
        return None

    independent = {}
    for side in sides:
        reservations = []
        for robot in priority:
            if robot not in robots or robot_sides[robot] != side:
                continue
            ready = 0
            for key, (c, _, _) in chosen.items():
                if c["robot_id"] != robot:
                    continue
                progress(dict(stage="coop_same_side_reservation", robot_id=robot, seam_id=c["seam_id"],
                              completed=len(independent), total=len(chosen),
                              message="按机械臂优先级预约同侧完整作业的时间窗口"))
                start = earliest(key, ready, reservations, "within_side")
                if start is None:
                    break
                independent[key] = start
                reservations.append((key, start))
                ready = start+durations[key]
    reservations = []
    for side in sides:
        for robot in priority:
            if robot not in robots or robot_sides[robot] != side:
                continue
            ready = 0
            for key, (c, _, _) in chosen.items():
                if c["robot_id"] != robot or key not in independent:
                    continue
                progress(dict(stage="coop_cross_side_check", robot_id=robot, seam_id=c["seam_id"],
                              completed=len(reservations), total=len(chosen),
                              message="依据实际时间进度核对两侧机械臂的共同运动间距"))
                start = earliest(key, max(ready, independent[key]), reservations, "cross_side_merge")
                if start is None:
                    break
                reservations.append((key, start))
                ready = start+durations[key]
    rows = []
    for key, start in reservations:
        c = chosen[key][0]
        rows.append(dict(seam_id=c["seam_id"], robot_id=c["robot_id"], candidate_id=key,
            start_tick=start, end_tick=start+durations[key], start_s=start*tick_s,
            end_s=(start+durations[key])*tick_s,
            approach_s=c["approach_s"], process_s=c["process_s"], exit_s=c["exit_s"],
            minimum_reported_clearance_m=min(c["certificate"]["by_scenario"].values()),
            clearance_by_scenario_m=dict(c["certificate"]["by_scenario"]),
            evidence_ref=c["certificate"]["evidence_ref"],
            independent_side_start_s=independent[key]*tick_s))
    # The existing risk schema admits one certificate per unordered route
    # pair. Keep the exact receipt covering this FINAL offset. Do not stretch
    # bounds across unqueried offsets or turn unknown gaps into risk events.
    final_certificates = []
    for a, b in combinations(rows, 2):
        if a["end_tick"] <= b["start_tick"] or b["end_tick"] <= a["start_tick"]:
            continue
        found = lookup(a["candidate_id"], b["candidate_id"], b["start_tick"]-a["start_tick"], with_certificate=True)
        if found is not None:
            final_certificates.append(found[1])
    raw = current_problem(scene_id, checked or selected, chosen, final_certificates, "robust")
    raw["horizon_ticks"] = max(raw["horizon_ticks"], horizon)
    raw["batch_required_seams"] = selected
    progress(dict(stage="coop_final_audit", completed=0, total=1,
                  message="独立复核最终时间表的全部机器人组合和所选定位偏差情景"))
    audit_began = perf_counter()
    audit = audit_schedule(raw, rows, scenario_mode=mode)
    audit_wall = perf_counter()-audit_began
    if not audit["valid"]:
        # The worker labels every returned assignment as certified. Never
        # return a failed or unchecked schedule as usable execution rows.
        rows = []
    scheduled_ids = {row["seam_id"] for row in rows}
    missing = [sid for sid in selected if sid not in scheduled_ids]
    complete = not missing and audit["valid"]
    return dict(schema_version=1, algorithm_id=METHOD_ID,
        algorithm_name="分侧优先级时间预约协同规划", scene_id=scene_id,
        solver="priority_time_reservation/FCL",
        status=("INDEPENDENT_AUDIT_FAILED" if not audit["valid"] else
                "COMPLETE_SAMPLED" if complete else "PARTIAL" if rows else "PENDING_ROUTE_EVIDENCE"),
        reason_code=("INDEPENDENT_AUDIT_FAILED" if not audit["valid"] else
                     "COMPLETE_FIXED_ROUTE_RESERVATIONS" if complete else "PENDING_ROUTE_OR_SCHEDULE_EVIDENCE"),
        has_complete_schedule=complete, assignments=rows, audit=audit,
        makespan_ticks=max((r["end_tick"] for r in rows), default=0) if audit["valid"] else None,
        makespan_s=max((r["end_s"] for r in rows), default=0.) if audit["valid"] else None,
        missing_required_seams=missing, verified_seam_ids=[r["seam_id"] for r in rows] if audit["valid"] else [],
        batch_requested_count=len(selected), used_pair_certificates=raw["pair_certificates"],
        fresh_pair_certificates=[p for p in final_certificates if p in generated],
        actual_pair_check_receipts=generated, statistics=stats, rejected_start_examples=rejected_examples,
        planning_wall_s=perf_counter()-began, solver_wall_s=perf_counter()-began,
        final_audit_wall_s=audit_wall,
        required_seams=selected, tick_s=tick_s, warning_distance_m=WARNING_M,
        mode=mode, scenario_ids=list(required_scenarios), robot_priority=priority, robot_sides=dict(robot_sides),
        risk_budget=0., empirical_violation_mass=audit.get("empirical_violation_mass"),
        risk_verified=complete,
        scope="fixed_complete_routes_priority_time_reservations_not_spatial_replanning",
        partial_schedule_scope="certified_subset_not_full_batch" if missing else None,
        optimality_claim=False, continuous_time_guarantee=False, physical_execution_authorized=False), raw
