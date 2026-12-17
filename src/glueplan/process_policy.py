"""Final-station process choices and narrowly scoped evidence reuse.

No CAD engine or neural weights are imported here. A learned policy supplies
relative outlet scores; this module generates admissible proposals and checks
bookkeeping. Physical acceptance stays with the SDK geometry/trajectory backend.
"""
from __future__ import annotations

from hashlib import sha256
from math import isfinite, sqrt
import json
from typing import Iterable, Mapping


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError("Finite numeric " + name + " required")
    return float(value)


def quaternion_matrix(wxyz):
    """ABB quaternion is scalar first; normalize its printed rounding only."""
    if len(wxyz) != 4:
        raise ValueError("ABB quaternion must have four scalar-first values")
    q = [_number(v, "quaternion") for v in wxyz]
    norm = sqrt(sum(v * v for v in q))
    if abs(norm - 1.) > 1e-4:
        raise ValueError("A unit ABB quaternion is required")
    w, x, y, z = (v / norm for v in q)
    return [[1 - 2 * (y*y + z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]


def tcp_at_standoff(tool, standoff_m, *, minimum_m=.020, maximum_m=.050):
    """Controller-flange transform at the selected process extension.

    Tool data names its 50 mm process endpoint, not the physical orifice. The
    sign below must be explicitly registered for an actual CAD/controller bridge;
    an absent sign is not guessed from a vehicle surface normal.
    """
    distance = _number(standoff_m, "standoff_m")
    minimum_m = _number(minimum_m, "minimum_m")
    maximum_m = _number(maximum_m, "maximum_m")
    if not .020 <= minimum_m <= maximum_m <= .050:
        raise ValueError("Requested bounds cannot relax the formal 20 to 50 mm interval")
    if not minimum_m <= distance <= maximum_m:
        raise ValueError("Standoff outside registered process bounds")
    sign = tool.get("virtual_extension_axis_sign")
    if type(sign) not in (int, float) or sign not in (-1, 1):
        raise ValueError("Register extension-axis sign before deriving another TCP")
    nominal = _number(tool["nominal_standoff_m"], "nominal_standoff_m")
    if nominal != .050:
        raise ValueError("This declaration names a 50 mm nominal process TCP")
    rotation = quaternion_matrix(tool["flange_from_tcp50_quaternion_wxyz"])
    p = [_number(v, "TCP position") for v in tool["flange_from_tcp50_translation_m"]]
    if len(p) != 3:
        raise ValueError("TCP translation must be three metres values")
    point = [p[i] + (distance - nominal) * sign * rotation[i][2] for i in range(3)]
    return [rotation[i] + [point[i]] for i in range(3)] + [[0., 0., 0., 1.]]


# Include the query sample set, not just the path endpoints: denser checks can
# discover contacts missed by an earlier sparse validation.
EVIDENCE_DEPENDENCIES = {
    "body_self": ("body_geometry", "robot_geometry", "tool_physical_geometry",
                  "rigid_frames", "joint_model", "physical_tool_mount",
                  "q_samples", "body_shifts", "body_self_thresholds"),
    "process_tracking": ("source_curve", "joint_model", "rigid_frames", "q_samples",
                         "process_tcp", "tracking_policy"),
    "axis_limits": ("q_samples", "axis_limits"),
    "speed_limits": ("q_samples", "time_samples", "joint_model", "process_tcp",
                     "speed_limits"),
    "pair_clock": ("robot_geometry", "tool_physical_geometry", "physical_tool_mount",
                   "joint_model", "rigid_frames", "q_samples", "all_robot_q_samples", "time_samples",
                   "pair_thresholds", "pair_sampling_policy"),
    "task_coverage": ("source_curve", "source_task_scope", "accepted_segment_intervals"),
}


def assess_reuse(old_binding: Mapping, new_binding: Mapping) -> dict:
    """Reuse only exact query-equivalent evidence; changed fields are explicit.

    A binding holds hashes of canonical inputs or exact canonical values.
    Absence of a dependency is never treated as equality. This function does
    not create acceptance receipts and does not re-label a previous profile.
    """
    report = {}
    for kind, required in EVIDENCE_DEPENDENCIES.items():
        missing = [key for key in required if key not in old_binding or key not in new_binding]
        changed = [key for key in required if key not in missing and old_binding[key] != new_binding[key]]
        report[kind] = dict(reusable=not missing and not changed, missing=missing, changed=changed,
                            action="reuse_matching_receipt" if not missing and not changed else "check_affected_dependency")
    return report


def robotic_scope(task, *, requested_station_class="ISS"):
    """Explicit provenance/category only. Pictures and CAD colours are no labels."""
    category = task.get("station_class")
    if category == "manual":
        return dict(assignable=False, reason="manual_process_excluded")
    if category not in ("ISS", "UBS"):
        return dict(assignable=False, reason="station_class_requires_classification")
    return dict(assignable=category == requested_station_class,
                reason="selected_station_class" if category == requested_station_class else "different_station_class")


def propose_recovery_actions(*, outlet_symbols: Iterable[str], current_outlet: str,
                             bottleneck: str, learned_outlet_scores: Mapping[str, float] | None = None,
                             failure_progress: Iterable[float] = (),
                             normal_turn_peaks: Iterable[float] = (),
                             standoff_m=.050, minimum_standoff_m=.020,
                             distance_levels_m=(.050, .040, .030, .020)) -> list[dict]:
    """Candidate portfolio with no task identifier, robot answer or manual q/E1.

    A fixed neural model can rank the registered outlet candidates. Scores are
    preferences, not labels of unreachable outlets. Splitting keeps source arc
    progress and permits interleaving; it never truncates the requested task.
    """
    outlets = list(dict.fromkeys(outlet_symbols))
    if not outlets or current_outlet not in outlets or any(not isinstance(v, str) or not v for v in outlets):
        raise ValueError("Registered outlets and current selection are required")
    scores = dict(learned_outlet_scores or {})
    if set(scores) - set(outlets):
        raise ValueError("Learned scores refer to an unregistered outlet")
    for value in scores.values():
        _number(value, "learned preference")
    distance = _number(standoff_m, "standoff_m")
    lower = _number(minimum_standoff_m, "minimum_standoff_m")
    if not .020 <= lower <= distance <= .050:
        raise ValueError("Invalid registered process extension")
    ranked = sorted(outlets, key=lambda value: (-scores.get(value, float("-inf")), outlets.index(value)))
    actions = []

    def add(kind, outlet, selected_distance, interval=(0., 1.), **extra):
        actions.append(dict(kind=kind, outlet_symbol=outlet, standoff_m=selected_distance,
                            source_interval=list(interval), gun_off_before_mode_change=True,
                            physical_acceptance=False, **extra))

    # Keep the original option so earlier accepted routes are not discarded by
    # the existence of a new recovery operator.
    add("retain_current_mode", current_outlet, distance)
    for outlet in ranked:
        if outlet != current_outlet:
            add("select_registered_outlet", outlet, distance,
                learned_preference=scores.get(outlet), score_semantics="ordering_only")
    if bottleneck in ("tool_body_contact", "window_contact", "tracking_orientation", "wrist_limit"):
        levels = sorted({_number(v, "distance level") for v in distance_levels_m
                         if lower <= _number(v, "distance level") < distance}, reverse=True)
        for level in levels:
            for outlet in ranked:
                add("reduce_process_extension", outlet, level,
                    requires_new_tcp_tracking=True, requires_new_path_geometry=True)
    if bottleneck in ("tracking_orientation", "wrist_limit", "continuous_follow_blocked", "tool_body_contact"):
        cuts = sorted(set(_number(v, "source progress") for v in [*failure_progress, *normal_turn_peaks]))
        if any(not 0. < value < 1. for value in cuts):
            raise ValueError("Split points must be strictly inside the source interval")
        for cut in cuts:
            actions.append(dict(kind="split_parent_interval", source_intervals=[[0., cut], [cut, 1.]],
                                same_source_geometry=True, source_point_order_preserved=True,
                                allow_interleaving=True, gun_off_at_split=True,
                                physical_acceptance=False, new_entry_exit_required=True,
                                candidate_outlet_order=ranked))
    return actions


def validate_parent_coverage(segments, parent_source_hashes: Mapping[str, str], *, tolerance=1e-9):
    """Accepted half-open intervals must cover each parent exactly once.

    The final endpoint belongs to the last interval. A shared boundary is not
    duplicate material deposition. A1, B, A2 is allowed, while A2 before A1 is
    rejected under the currently registered source-order policy.
    """
    tolerance = _number(tolerance, "coverage tolerance")
    if not 0. <= tolerance <= 1e-8:
        raise ValueError("Coverage tolerance must stay numerical only")
    by_parent = {parent: [] for parent in parent_source_hashes}
    for row in segments:
        parent = row["parent_id"]
        if parent not in by_parent or row.get("source_curve_sha256") != parent_source_hashes[parent]:
            raise ValueError("Segment is not bound to a requested original curve")
        if row.get("accepted") is not True:
            raise ValueError("An unaccepted segment cannot complete a parent task")
        if row.get("direction", 1) != 1:
            raise ValueError("Current process policy preserves source direction")
        a, b = (_number(v, "source interval") for v in row["source_interval"])
        start, end = (_number(row[k], k) for k in ("start_s", "end_s"))
        if not 0. <= a < b <= 1. or not 0. <= start < end:
            raise ValueError("Invalid segment interval or execution time")
        by_parent[parent].append((a, b, start, end))
    for parent, rows in by_parent.items():
        rows.sort()
        if not rows or abs(rows[0][0]) > tolerance or abs(rows[-1][1] - 1.) > tolerance:
            raise ValueError("Incomplete source interval: " + parent)
        for left, right in zip(rows, rows[1:]):
            if abs(left[1] - right[0]) > tolerance:
                raise ValueError("Gap or duplicate processing: " + parent)
            if left[3] > right[2] + tolerance:
                raise ValueError("Source order or simultaneous parent processing violated: " + parent)
    return dict(complete=True, parent_count=len(by_parent), segment_count=len(segments),
                coverage_semantics="half_open_except_final_endpoint")


def validate_gun_transitions(events):
    """Check execution-order IO events per robot; no invented clock differences."""
    state = {}
    order = {}
    for row in events:
        robot = row["robot_id"]
        timestamp = _number(row["time_s"], "event time_s")
        sequence = row["sequence"]
        if timestamp < 0. or type(sequence) is not int or sequence < 0:
            raise ValueError("Nonnegative event time and integer sequence required")
        key = timestamp, sequence
        if robot in order and key <= order[robot]:
            raise ValueError("Events must be strictly ordered by actual time and sequence")
        order[robot] = key
        gun_on = state.get(robot, False)
        code = row["event_code"]
        if code == "DISPENSE_ON":
            if gun_on:
                raise ValueError("Duplicate gun-on transition")
            state[robot] = True
        elif code == "DISPENSE_OFF":
            if not gun_on:
                raise ValueError("Duplicate gun-off transition")
            state[robot] = False
        elif code in ("PORT_SELECT", "TCP_DISTANCE_SELECT", "AIR_MOVE_START") and gun_on:
            raise ValueError("Gun must be off before outlet/TCP/air-motion transition")
    if any(state.values()):
        raise ValueError("Execution terminates with a gun on")
    return dict(valid=True, robots_with_events=len(order), final_guns_off=True)
