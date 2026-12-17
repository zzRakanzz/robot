"""Fixed source-station research profile and given-clock rail-motion metrics.

This module reads JSON evidence only.  Initial E1 comes from the first source
Cartesian instruction; its six angles are an explicitly registered station
planning reference, not an observed controller home or an optimized backend
park.  Explicit intervals describe registered individual research workspaces
and remain fixed for the batch.  They do not establish the length or topology
of a shared physical track.

``evaluate_commands`` measures piecewise-linear seven-axis commands on the
caller's clock.  It neither performs geometry checks nor estimates execution
time from distance / nominal rail speed.  A nonzero velocity tolerance, when
requested, is registered in the profile and has units m/s, not metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence


ROBOTS = ("R11", "R12", "R21", "R22")
RAIL_TOPOLOGY = "unconfirmed_individual_workspaces"
SCHEMA = "source_station_profile/v2"


class SourceStationProfileError(ValueError):
    """Source evidence or a command violates this fixed profile."""


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise SourceStationProfileError(f"{label}: expected a real number")
    result = float(value)
    if not math.isfinite(result):
        raise SourceStationProfileError(f"{label}: expected a finite number")
    return result


def _vector(value: object, size: int, label: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, Mapping)):
        raise SourceStationProfileError(f"{label}: expected {size} numbers")
    try:
        row = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise SourceStationProfileError(f"{label}: expected {size} numbers") from exc
    if len(row) != size:
        raise SourceStationProfileError(f"{label}: expected {size} numbers")
    return tuple(_number(x, f"{label}[{i}]") for i, x in enumerate(row))


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    answer = {}
    for key, value in pairs:
        if key in answer:
            raise SourceStationProfileError(f"duplicate JSON key: {key}")
        answer[key] = value
    return answer


def _read_json(path: Path) -> tuple[dict, str]:
    content = path.read_bytes()
    try:
        value = json.loads(content.decode("utf-8-sig"),
                           object_pairs_hook=_unique_object,
                           parse_constant=lambda x: (_ for _ in ()).throw(
                               SourceStationProfileError(f"nonfinite JSON: {x}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SourceStationProfileError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SourceStationProfileError(f"JSON object required: {path}")
    return value, _digest(content)


def _check_audit_hash(audit: dict, relative_suffix: str, actual: str) -> None:
    matches = [v for k, v in audit["input_sha256"].items()
               if k.replace("\\", "/").endswith(relative_suffix)]
    if matches != [actual]:
        raise SourceStationProfileError(f"extent audit input binding mismatch: {relative_suffix}")


def _rigid_matrix(value: object, label: str) -> tuple[tuple[float, ...], ...]:
    try:
        matrix = tuple(_vector(row, 4, label) for row in value)  # type: ignore[union-attr]
    except TypeError as exc:
        raise SourceStationProfileError(f"{label}: rigid 4x4 matrix required") from exc
    if len(matrix) != 4 or matrix[3] != (0.0, 0.0, 0.0, 1.0):
        raise SourceStationProfileError(f"{label}: homogeneous bottom row required")
    for i in range(3):
        for j in range(3):
            if not math.isclose(math.fsum(matrix[k][i]*matrix[k][j] for k in range(3)),
                                float(i == j), rel_tol=0.0, abs_tol=1e-12):
                raise SourceStationProfileError(f"{label}: proper rigid rotation required")
    a, b, c = (row[:3] for row in matrix[:3])
    det = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
           + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if not math.isclose(det, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise SourceStationProfileError(f"{label}: reflection is not a proper rigid frame")
    return matrix


def _source_relation(translation, quaternion):
    w, x, y, z = quaternion
    norm = math.sqrt(math.fsum(v*v for v in quaternion))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise SourceStationProfileError("source relation quaternion is not unit")
    w, x, y, z = (v/norm for v in (w, x, y, z))
    rot = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
           (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
           (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    return _rigid_matrix(tuple((*row, t) for row, t in zip(rot, translation)) +
                         ((0.0, 0.0, 0.0, 1.0),), "source base_zero_from_workpiece")


def _rigid_inverse(matrix):
    return tuple(tuple(matrix[j][i] for j in range(3)) +
                 (-math.fsum(matrix[j][i]*matrix[j][3] for j in range(3)),)
                 for i in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


@dataclass(frozen=True, init=False, slots=True)
class SourceStationProfile:
    """Immutable canonical snapshot; accessors return copies or tuples.

    Construct using :meth:`from_files` or :meth:`from_workspace`.  No task ID or
    task-dependent rail translation is accepted by either constructor.
    """

    _payload: bytes
    profile_id: str

    @classmethod
    def from_profile_file(cls, path):
        """Load a signed context, without replaying historical RAPID import audits."""
        value, _ = _read_json(Path(path))
        payload = dict(value); declared = payload.pop('profile_id', None)
        if declared != _digest(_canonical(payload)):
            raise SourceStationProfileError('station source context digest mismatch')
        if payload.get('schema') == 'registered_station_source/v1':
            matrix = _rigid_matrix(payload['world_from_workpiece_m'], 'world_from_workpiece_m')
            identity = tuple(tuple(float(i == j) for j in range(4)) for i in range(4))
            if matrix != identity:
                raise SourceStationProfileError('CAD and task coordinates must be registered in the current world frame')
            bounds = payload['vehicle_bounds_m']
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise SourceStationProfileError('registered vehicle bounds require lower and upper XYZ')
            lo, hi = (_vector(row, 3, 'vehicle bounds') for row in bounds)
            if any(a > b for a, b in zip(lo, hi)) or lo[0] >= hi[0]:
                raise SourceStationProfileError('registered vehicle bounds are empty or reversed')
            evidence = payload['source_evidence_sha256']
            if not isinstance(evidence, dict) or not evidence or any(
                    not isinstance(k, str) or not k or not isinstance(v, str) or len(v) != 64
                    or any(c not in '0123456789abcdef' for c in v) for k, v in evidence.items()):
                raise SourceStationProfileError('registered source context requires explicit input digests')
            if _number(payload['rail_velocity_epsilon_m_s'], 'rail velocity epsilon') < 0:
                raise SourceStationProfileError('rail velocity epsilon must be nonnegative')
        elif payload.get('schema') != SCHEMA:
            raise SourceStationProfileError('registered station source context or canonical source profile v2 required')
        obj = object.__new__(cls)
        object.__setattr__(obj, '_payload', _canonical(payload))
        object.__setattr__(obj, 'profile_id', declared)
        return obj

    @classmethod
    def from_workspace(cls, workspace: str | Path, *, paper_root: str | Path | None = None,
                       rail_velocity_epsilon_m_s: float = 0.0) -> "SourceStationProfile":
        root = Path(workspace)
        paper = Path(paper_root) if paper_root is not None else (
            root / "publication_workbench/20261121/conference_paper")
        human = paper / "exports/human_engineer_baseline_v001"
        return cls.from_files(
            source_station=root / "realistic_station_20261104/source/source_station.json",
            station_reference_park=root / "realistic_station_20261104/station/park_config.json",
            research_configuration=root / ("outputs/最终整合版_20261120/desktop/package-resources/"
                "workspace/abb_planner_release/backend/source_zero_data/configuration.json"),
            human_motion_commands=human / "source_motion_commands.json",
            human_import_receipt=human / "import_receipt.json",
            extent_audit=paper / ("reports/source_initial_rail_direction_20261125_v002/"
                                  "source_initial_rail_direction_audit.json"),
            rail_velocity_epsilon_m_s=rail_velocity_epsilon_m_s)

    @classmethod
    def from_files(cls, *, source_station: str | Path, station_reference_park: str | Path,
                   research_configuration: str | Path, human_motion_commands: str | Path,
                   human_import_receipt: str | Path, extent_audit: str | Path,
                   rail_velocity_epsilon_m_s: float = 0.0) -> "SourceStationProfile":
        epsilon = _number(rail_velocity_epsilon_m_s, "rail_velocity_epsilon_m_s")
        if epsilon < 0:
            raise SourceStationProfileError("rail velocity tolerance must be nonnegative")
        paths = {
            "source_station": Path(source_station),
            "station_reference_park": Path(station_reference_park),
            "research_configuration": Path(research_configuration),
            "human_motion_commands": Path(human_motion_commands),
            "human_import_receipt": Path(human_import_receipt),
            "extent_audit": Path(extent_audit),
        }
        loaded = {k: _read_json(v) for k, v in paths.items()}
        docs = {k: v[0] for k, v in loaded.items()}
        hashes = {k: v[1] for k, v in loaded.items()}
        source, park, config, commands, imported, audit = (
            docs[k] for k in paths)
        if imported.get("data_import_passed") is not True:
            raise SourceStationProfileError("human source import has not passed")
        if imported.get("source_station_sha256") != hashes["source_station"]:
            raise SourceStationProfileError("human import / source station SHA mismatch")
        if config.get("source_sha256") != hashes["source_station"]:
            raise SourceStationProfileError("research interval / source station SHA mismatch")
        if audit.get("schema") != "source_station_initial_rail_direction_audit/v2":
            raise SourceStationProfileError("corrected v2 extent audit is required")
        _check_audit_hash(audit, "realistic_station_20261104/source/source_station.json",
                          hashes["source_station"])
        _check_audit_hash(audit, "realistic_station_20261104/station/park_config.json",
                          hashes["station_reference_park"])
        _check_audit_hash(audit, "source_zero_data/configuration.json",
                          hashes["research_configuration"])

        # Recompute only small, already audited JSON bounds.  No OBJ is opened.
        assets = audit["source_geometry_text_scan"]
        if set(assets) != {"body", "doors", "chassis"}:
            raise SourceStationProfileError("all three raw vehicle extent records are required")
        lower, upper, raw_assets = [], [], {}
        for name, item in assets.items():
            lo = _vector(item["bbox_mm"][0], 3, f"{name} bbox lower")
            hi = _vector(item["bbox_mm"][1], 3, f"{name} bbox upper")
            if any(a > b for a, b in zip(lo, hi)):
                raise SourceStationProfileError("invalid vehicle bounds")
            lower.append(Decimal(str(item["bbox_mm"][0][0])) / 1000)
            upper.append(Decimal(str(item["bbox_mm"][1][0])) / 1000)
            sha = item["sha256"]
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise SourceStationProfileError("invalid raw asset SHA")
            raw_assets[name] = {"sha256": sha, "bbox_mm": [list(lo), list(hi)]}
        xmin, xmax = min(lower), max(upper)
        length = xmax - xmin
        if length != Decimal(str(audit["vehicle_all_three_source_X_length_m"])):
            raise SourceStationProfileError("raw vehicle X-length audit mismatch")

        source_robots = source["robots"]
        if (not isinstance(source_robots, list) or len(source_robots) != 4 or
                {r["robot_id"] for r in source_robots} != set(ROBOTS) or set(park) != set(ROBOTS)):
            raise SourceStationProfileError("exactly four source robots and reference parks are required")
        if set(config["rail_bounds_m"]) != set(ROBOTS):
            raise SourceStationProfileError("exactly four fixed rail intervals are required")
        first_commands = {}
        for row in commands["commands"]:
            rid = row.get("source_robot_id")
            if (rid in ROBOTS and rid not in first_commands and
                    row.get("source_target_resolved") is True and row.get("target_pose")):
                first_commands[rid] = row
        if set(first_commands) != set(ROBOTS):
            raise SourceStationProfileError("a resolved first Cartesian source command is required per robot")

        robot_records = {}
        if _vector(source["world_origin_shift_m"], 3, "source origin") != (0.0, 0.0, 0.0):
            raise SourceStationProfileError("nonidentity workpiece/world mapping requires a separately registered frame profile")
        for item in source_robots:
            rid = item["robot_id"]
            bounds = _vector(config["rail_bounds_m"][rid], 2, f"{rid} rail interval")
            if bounds[0] >= bounds[1]:
                raise SourceStationProfileError(f"{rid}: positive registered rail interval required")
            travel = Decimal(str(bounds[1])) - Decimal(str(bounds[0]))
            target = item["first_cartesian_rapid_target"]
            first = first_commands[rid]
            e1 = _number(target["e1_m"], f"{rid} source E1")
            target_fields = ("target_name", "definition_line", "xyz_mm", "xyz_m",
                             "orientation_wxyz", "configuration", "e1_mm", "e1_m",
                             "source_external_axes")
            if any(k not in first["target_pose"] or first["target_pose"][k] != target[k]
                   for k in target_fields):
                raise SourceStationProfileError(f"{rid}: imported first Cartesian target disagrees with source")
            if first["target_name"] != target["target_name"]:
                raise SourceStationProfileError(f"{rid}: source target name mismatch")
            q = _vector(park[rid]["q"], 7, f"{rid} station reference q7")
            if q[0] != e1 or _number(park[rid]["source_preview_e1_m"], "park E1") != e1:
                raise SourceStationProfileError(f"{rid}: station reference E1 does not match source")
            if not bounds[0] <= e1 <= bounds[1]:
                raise SourceStationProfileError(f"{rid}: source initial E1 outside fixed interval")
            joint_deg = _vector(park[rid]["joint_deg"], 6, "reference joint degrees")
            if any(not math.isclose(a, math.radians(b), rel_tol=0.0, abs_tol=1e-14)
                   for a, b in zip(q[1:], joint_deg)):
                raise SourceStationProfileError(f"{rid}: reference angle units disagree")
            if "not observed controller home" not in park[rid].get("scope", ""):
                raise SourceStationProfileError("station joint-reference scope must be explicit")
            if item.get("home_q_rad") is not None or item.get("controller_rail_limits_m") is not None:
                raise SourceStationProfileError("this profile requires the current unknown-home source scope")
            base = _vector(item["base_zero_xyz_m"], 3, "theoretical zero")
            quat = _vector(item["base_zero_quat_wxyz"], 4, "theoretical zero quaternion")
            raw_yaw = _number(item["base_zero_yaw_deg"], "source relation yaw")
            # Original TXT is ^B T_W.  The corrected, SHA-bound config stores
            # ^W T_B.  Cross-check all 16 entries against the rigid inverse;
            # never label raw positive-Z translation as a world base position.
            base_from_workpiece = _source_relation(base, quat)
            world_from_base = _rigid_matrix(config["pose_manifest"][rid]["base_zero"],
                                           f"{rid} corrected world_from_base_zero")
            inverse = _rigid_inverse(base_from_workpiece)
            if any(not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
                   for ra, rb in zip(inverse, world_from_base) for a, b in zip(ra, rb)):
                raise SourceStationProfileError("corrected world/base frame does not equal the source rigid inverse")
            # Positive E1 is base-local +X, transformed once into world -X.
            # Do not combine a world direction and a separate negative sign.
            e1_world = tuple(world_from_base[i][0] for i in range(3))
            config_sign = _number(config["pose_manifest"][rid]["rail_sign"], "corrected rail sign")
            if e1_world[1:] != (0.0, 0.0) or config_sign != e1_world[0] or abs(config_sign) != 1:
                raise SourceStationProfileError("corrected E1 world displacement / config sign mismatch")
            world_quat = (quat[0], -quat[1], -quat[2], -quat[3])
            if next((v for v in world_quat if v != 0.0), 1.0) < 0:
                world_quat = tuple(-v for v in world_quat)
            initial_base = tuple(tuple(world_from_base[i][j] + (e1*e1_world[i] if j == 3 else 0.0)
                                       for j in range(4)) for i in range(3)) + ((0.0, 0.0, 0.0, 1.0),)
            tool, wobj = first.get("tool_symbol"), first.get("wobj_symbol")
            if not isinstance(tool, str) or not tool or not isinstance(wobj, str) or not wobj:
                raise SourceStationProfileError("source first tool / workobject symbols are required")
            robot_records[rid] = {
                "theoretical_zero_xyz_m": [row[3] for row in world_from_base[:3]],
                "theoretical_zero_quat_wxyz": list(world_quat),
                "base_zero_yaw_deg": math.degrees(math.atan2(world_from_base[1][0], world_from_base[0][0])),
                "world_from_base_zero_m": [list(row) for row in world_from_base],
                "base_zero_from_workpiece_m": [list(row) for row in base_from_workpiece],
                "raw_source_relation_translation_m": list(base),
                "raw_source_relation_quat_wxyz": list(quat),
                "raw_source_relation_yaw_deg": raw_yaw,
                "frame_convention": "raw TXT ^B T_W; runtime ^W T_B = rigid_inverse(^B T_W); p_W = ^W T_B p_B",
                "frame_evidence": "research_configuration.pose_manifest.base_zero crosschecked against inverse raw source relation",
                "e1_world_displacement_per_m": list(e1_world),
                "initial_world_from_base_m": [list(row) for row in initial_base],
                "fixed_rail_interval_m": list(bounds),
                "individual_research_travel_length_m": float(travel),
                "source_first_cartesian_target": target,
                "source_initial_tool_symbol": tool, "source_initial_workobject_symbol": wobj,
                "source_first_command_line": first["line"],
                "initial_q7": [e1, *q[1:]],
                "initial_E1_origin": "first_resolved_source_Cartesian_RAPID_instruction",
                "initial_six_joint_origin": "source_station_planning_reference_not_observed_controller_home",
                "station_reference_joint_deg": list(joint_deg),
                "observed_controller_home_q7": None, "controller_rail_limits_m": None,
                "legacy_optimized_backend_park_used": False,
            }

        sign = audit["rail_sign"]
        if sign["active_sign"] not in (-1, 1) or isinstance(sign["active_sign"], bool):
            raise SourceStationProfileError("invalid source rail sign")
        axis = _vector(sign["axis_world_xyz"], 3, "rail axis")
        if not math.isclose(math.fsum(x*x for x in axis), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise SourceStationProfileError("rail axis must be a unit vector")
        payload = {
            "schema": SCHEMA, "robots": robot_records,
            "rail_topology": RAIL_TOPOLOGY, "shared_physical_rail_length_m": None,
            "shared_physical_rail_length_compliance": None,
            "shared_physical_rail_constraint_resolved": False,
            "rail_intervals_may_translate_with_tasks": False,
            "raw_vehicle_X_union_m": [float(xmin), float(xmax)],
            "raw_vehicle_X_length_m": float(length), "raw_vehicle_assets": raw_assets,
            "individual_interval_length_le_raw_vehicle_X_length": all(
                Decimal(str(row["fixed_rail_interval_m"][1])) -
                Decimal(str(row["fixed_rail_interval_m"][0])) <= length
                for row in robot_records.values()),
            "frame_convention": "source TXT is ^B T_W; world_from_base_zero_m is its checked rigid inverse ^W T_B",
            "rail_coordinate_convention": "world translation = zero-world translation + E1_m * e1_world_displacement_per_m; no additional sign",
            "e1_axis_in_base_zero": [1.0, 0.0, 0.0],
            "rail_physical_controller_calibration": "not_observed; uses source_contract-compatible registered coordinate convention",
            "rail_velocity_epsilon_m_s": epsilon,
            "command_interpolation": "piecewise_linear_all_seven_axes_on_caller_given_clock",
            "metric_time_origin": "given_instruction_clock_not_observed_physical_execution",
            "source_cartesian_orientation_mapping_to_arm_tool": "unresolved_requires_tooldata_and_wobjdata_mapping",
            "geometry_qualified": False,
            "requires_new_initial_body_self_three_offsets_and_all_six_pair_validation": True,
            "source_world_frame": source["world_frame"],
            "source_world_origin_shift_m": list(_vector(source["world_origin_shift_m"], 3, "source origin")),
            "source_evidence_sha256": hashes,
            "module_sha256": _digest(Path(__file__).read_bytes()),
        }
        canonical = _canonical(payload)
        obj = object.__new__(cls)
        object.__setattr__(obj, "_payload", canonical)
        object.__setattr__(obj, "profile_id", _digest(canonical))
        return obj

    def to_dict(self) -> dict:
        result = json.loads(self._payload)
        result["profile_id"] = self.profile_id
        return result

    def _robot(self, robot_id: str) -> dict:
        if robot_id not in ROBOTS:
            raise SourceStationProfileError(f"unknown robot: {robot_id}")
        return json.loads(self._payload)["robots"][robot_id]

    def initial_q7(self, robot_id: str) -> tuple[float, ...]:
        return tuple(self._robot(robot_id)["initial_q7"])

    def rail_interval(self, robot_id: str) -> tuple[float, float]:
        return tuple(self._robot(robot_id)["fixed_rail_interval_m"])  # type: ignore[return-value]

    def assert_fixed_rail_interval(self, robot_id: str, interval_m: Sequence[float]) -> None:
        if _vector(interval_m, 2, "requested rail interval") != self.rail_interval(robot_id):
            raise SourceStationProfileError("task-based translation or resizing of the fixed rail interval is forbidden")

    def evaluate_commands(self, robot_id: str, q7: Iterable[Sequence[float]], time_s: Iterable[float], *,
                          require_initial: bool = True,
                          required_terminal_q7: Sequence[float] | None = None) -> dict:
        """Return total rail variation and rail-moving interval duration.

        Equal timestamps are retained only for identical q7 (event rows).  A
        change of any axis at zero elapsed time is rejected.  Every supplied
        node is validated and retained; no task-dependent recentering occurs.
        ``require_initial=False`` explicitly measures a segment, not a complete
        fixed-initial command sequence.  Terminal requirements are caller-given
        and never silently force a return after every task.
        """
        if not isinstance(require_initial, bool):
            raise SourceStationProfileError("require_initial must be bool")
        robot = self._robot(robot_id)
        rows = tuple(_vector(row, 7, f"q7[{i}]") for i, row in enumerate(q7))
        times = tuple(_number(t, f"time_s[{i}]") for i, t in enumerate(time_s))
        if not rows or len(rows) != len(times):
            raise SourceStationProfileError("nonempty matching q7 / time arrays are required")
        if times[0] < 0:
            raise SourceStationProfileError("instruction time must be nonnegative")
        bounds = tuple(robot["fixed_rail_interval_m"])
        for row in rows:
            if not bounds[0] <= row[0] <= bounds[1]:
                raise SourceStationProfileError("command E1 outside fixed rail interval")
        if require_initial and rows[0] != tuple(robot["initial_q7"]):
            raise SourceStationProfileError("first q7 must equal the full registered source-reference initial q7")
        terminal = None if required_terminal_q7 is None else _vector(required_terminal_q7, 7, "terminal q7")
        if terminal is not None and rows[-1] != terminal:
            raise SourceStationProfileError("terminal q7 does not satisfy the explicit endpoint requirement")
        epsilon = json.loads(self._payload)["rail_velocity_epsilon_m_s"]
        segments, distance_terms, moving_terms = [], [], []
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            dt = times[i + 1] - times[i]
            if dt < 0 or (dt == 0 and a != b):
                raise SourceStationProfileError("time must increase for every changed seven-axis command")
            de = b[0] - a[0]
            speed = abs(de) / dt if dt else 0.0
            if not math.isfinite(speed):
                raise SourceStationProfileError("nonfinite rail segment speed")
            moving = speed > epsilon
            distance_terms.append(abs(de))
            if moving:
                moving_terms.append(dt)
            segments.append({"from_node": i, "to_node": i + 1,
                "start_s": times[i], "end_s": times[i + 1], "duration_s": dt,
                "delta_E1_m": de, "absolute_rail_speed_m_s": speed,
                "rail_moving": moving,
                "joint_motion": any(x != y for x, y in zip(a[1:], b[1:]))})
        return {
            "schema": "source_station_rail_motion_metrics/v1", "profile_id": self.profile_id,
            "robot_id": robot_id, "node_count": len(rows),
            "q7": [list(q) for q in rows], "time_s": list(times), "segments": segments,
            "total_rail_distance_m": math.fsum(distance_terms),
            "rail_moving_time_s": math.fsum(moving_terms),
            "given_instruction_elapsed_s": times[-1] - times[0],
            "rail_velocity_epsilon_m_s": epsilon,
            "registered_initial_required_and_matched": require_initial,
            "explicit_terminal_required_and_matched": terminal is not None,
            "fixed_rail_interval_m": list(bounds),
            "time_is_distance_divided_by_nominal_rail_speed": False,
            "physical_execution_observed": False, "geometry_verified": False,
        }


def load_source_station_profile(workspace: str | Path, **kwargs) -> SourceStationProfile:
    """Convenience alias for :meth:`SourceStationProfile.from_workspace`."""
    return SourceStationProfile.from_workspace(workspace, **kwargs)
