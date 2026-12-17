"""Extract human strategy preferences from registered input, never pose answers.

Standard library only. This reads data/text; it imports no planner and performs
no FK, IK, collision query, training, or application modification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


SCHEMA = "strategy_demonstration/v1"
FEATURE_VERSION = "vehicle_normalized_curve_physical_nozzles/v1"
TARGET = re.compile(r"\s*CONST\s+robtarget\s+(\w+)\s*:=\s*(\[.*\])\s*;\s*$", re.I)
PROC = re.compile(r"\s*PROC\s+(\w+)\s*\(\s*\)\s*$", re.I)
DISP = re.compile(r"DispL\s*(?:\\(ON|OFF)\s*,\s*)?(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)(?:\\WObj\s*:=\s*(\w+))?\s*;\s*$", re.I)
MOVE = re.compile(r"Move([LJ])\s+(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)(?:\\WObj\s*:=\s*(\w+))?\s*;\s*$", re.I)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def stable(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(value, n=3):
    return (isinstance(value, list) and len(value) == n
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value))


def inside(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Registered source escapes workspace: " + str(relative))
    return path


def uncomment(line):
    quoted = False
    for i, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        if char == "!" and not quoted:
            return line[:i].strip()
    return line.strip()


def parse_motion(path):
    """Keep XYZ/semantic tokens only; discard robtarget quaternion/conf/E1."""
    targets, procedures = {}, {}
    current = None
    for line_no, raw in enumerate(path.read_text("utf-8-sig").splitlines(), 1):
        line = uncomment(raw)
        if match := TARGET.fullmatch(line):
            name, literal = match.groups()
            xyz = json.loads(literal)[0]
            if not vector(xyz) or name.lower() in targets:
                raise ValueError("Malformed/duplicate XYZ target: " + str(path))
            targets[name.lower()] = ([float(x) * .001 for x in xyz], line_no)
        elif match := PROC.fullmatch(line):
            if current is not None or match[1].lower() in procedures:
                raise ValueError("Ambiguous RAPID procedure")
            current = match[1].lower()
            procedures[current] = []
        elif re.fullmatch("ENDPROC", line, re.I):
            if current is None:
                raise ValueError("Stray ENDPROC")
            current = None
        elif current is not None and line:
            procedures[current].append((line_no, line))
    if current is not None:
        raise ValueError("Unterminated RAPID procedure")
    called = {line[:-1].lower() for lines in procedures.values() for _, line in lines
              if line.endswith(";") and line[:-1].lower() in procedures}
    roots = set(procedures) - called
    if len(roots) != 1:
        raise ValueError("An unambiguous expanded RAPID entry procedure is required")

    def expand(name, stack=()):
        if name in stack:
            raise ValueError("Recursive RAPID procedure")
        for line_no, line in procedures[name]:
            callee = line[:-1].lower() if line.endswith(";") else ""
            if callee in procedures:
                yield from expand(callee, stack + (name,))
            else:
                yield name, line_no, line

    result = []
    for procedure, line_no, line in expand(next(iter(roots))):
        if match := DISP.fullmatch(line):
            switch, target, speed, bead, zone, tool, wobj = match.groups()
            operation = "DispL"
        elif match := MOVE.fullmatch(line):
            kind, target, speed, zone, tool, wobj = match.groups()
            operation, switch = "Move" + kind.upper(), None
        else:
            if re.match(r"(?:Move[LJ]|DispL)\b", line, re.I):
                raise ValueError("Unsupported motion syntax: " + str(path) + ":" + str(line_no))
            continue
        xyz, definition_line = targets[target.lower()]
        result.append(dict(line=line_no, procedure=procedure, operation=operation,
                           switch=(switch or "").upper() or None, target_name=target,
                           definition_line=definition_line, xyz_m=xyz,
                           tool_symbol=tool, wobj_symbol=wobj))
    return result


def resample(points, count):
    lengths = [0.]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))
    if lengths[-1] <= 1e-12:
        raise ValueError("A complete nondegenerate process polyline is required")
    result, index = [], 0
    for i in range(count):
        distance = lengths[-1] * i / (count - 1)
        while index < len(points) - 2 and lengths[index + 1] < distance:
            index += 1
        while index < len(points) - 2 and lengths[index + 1] == lengths[index]:
            index += 1
        span = lengths[index + 1] - lengths[index]
        alpha = (distance - lengths[index]) / span if span else 0.
        result.append([a + alpha * (b - a) for a, b in zip(points[index], points[index + 1])])
    return result, lengths[-1]


def shape_signature(points, quantum):
    """Rigid/reflection invariant; reverse processing order belongs to same family."""
    def signature(values):
        return [round(math.dist(values[i], values[j]) / quantum)
                for i in range(len(values)) for j in range(i + 1, len(values))]
    return min(signature(points), signature(list(reversed(points))))


def extract(args):
    resources = Path(args.resources).resolve(strict=True)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be absent or empty; do not overwrite datasets")
    inputs = {}

    def read(path):
        raw = path.read_bytes()
        inputs[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return json.loads(raw)

    runtime_path = resources / "runtime_asset_references.json"
    runtime = read(runtime_path)
    workspace = inside(resources, runtime["workspace_root"])
    source_path = workspace / "realistic_station_20261104/source/source_station.json"
    scene_path = workspace / "realistic_station_20261104/station/scene_manifest.json"
    mount_path = workspace / "realistic_station_20261104/cad/tool_mount.json"
    source, scene, mount = read(source_path), read(scene_path), read(mount_path)
    bounds = [value["bbox_m"] for value in scene["vehicle"].values()
              if isinstance(value, dict) and "bbox_m" in value]
    bbox = [[min(b[0][i] for b in bounds) for i in range(3)],
            [max(b[1][i] for b in bounds) for i in range(3)]]
    if not bounds or not all(vector(v) for v in bbox):
        raise ValueError("Registered vehicle bbox is required")
    center = [(a + b) / 2 for a, b in zip(*bbox)]
    scale = max((b - a) / 2 for a, b in zip(*bbox))
    if scale <= 0:
        raise ValueError("Degenerate vehicle bbox")
    physical_vehicle = {k: {f: v[f] for f in ("source_npz_sha256", "bbox_m") if f in v}
                        for k, v in scene["vehicle"].items() if isinstance(v, dict)}
    scene_group = stable(physical_vehicle)  # No layout/profile/Q0 or task identifier.
    symbols = sorted(mount["variants"])
    candidates = []
    for name in symbols:
        variant = mount["variants"][name]
        tip, axis = variant["physical_tip_tool_m"], variant["spray_axis_tool_xyz"]
        if not vector(tip) or not vector(axis) or math.hypot(*axis) <= 0:
            raise ValueError("Physical nozzle tip/axis is required")
        candidates.append(dict(tip_m=list(map(float, tip)),
                               axis_unit=[float(v) / math.hypot(*axis) for v in axis]))
    programs = {}
    for robot in source["robots"]:
        reference = robot["rapid_module"]
        path = inside(workspace, reference["path"])
        if file_sha(path) != reference["sha256"]:
            raise ValueError("RAPID SHA mismatch: " + str(path))
        inputs[str(path)] = dict(bytes=path.stat().st_size, sha256=reference["sha256"])
        programs[robot["robot_id"]] = (path, reference, parse_motion(path))
    counts, rows, local_order = Counter(), [], defaultdict(list)
    direction_masks = {"approach": [], "retreat": []}
    for segment in source["segments"]:
        rid = segment["source_robot_id"]
        path, reference, motion = programs[rid]
        if reference["sha256"] != segment["source_sha256"] or path.name != segment["source_file"]:
            raise ValueError("Segment/program source binding mismatch")
        starts = [i for i, m in enumerate(motion) if m["line"] == segment["line_start"] and m["switch"] == "ON"]
        ends = [i for i, m in enumerate(motion) if m["line"] == segment["line_end"] and m["switch"] == "OFF"]
        if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
            raise ValueError("Whole ON/OFF interval cannot be uniquely identified")
        first, last = starts[0], ends[0]
        actual = motion[first:last + 1]
        if len(actual) != len(segment["nodes"]):
            raise ValueError("Whole interval node count differs from registered segment")
        for node, parsed in zip(segment["nodes"], actual):
            if (node["line"] != parsed["line"] or node["target_name"].lower() != parsed["target_name"].lower()
                    or math.dist(node["xyz_m"], parsed["xyz_m"]) > 1e-12):
                raise ValueError("Registered whole interval differs from RAPID XYZ/order")
            if not node.get("tool_symbol"):
                counts["source_node_tool_metadata_missing_recovered_from_RAPID"] += 1
            elif node["tool_symbol"] != parsed["tool_symbol"]:
                raise ValueError("Explicit tool metadata conflicts with RAPID")
        chosen = sorted({m["tool_symbol"] for m in actual})
        valid = len(chosen) == 1 and chosen[0] in symbols
        status = "consistent" if valid else "multi_tool" if len(chosen) > 1 else "missing_or_unregistered"
        counts["segment_tool_" + status] += 1
        if valid:
            counts["demonstrated_tool:" + chosen[0]] += 1
        points, length = resample([n["xyz_m"] for n in actual], args.polyline_samples)
        family = stable(dict(vehicle_geometry=scene_group,
                             metric_shape=shape_signature(points, args.shape_quantum_m)))
        availability = {}
        for side, index, end in (("approach", first - 1, actual[0]), ("retreat", last + 1, actual[-1])):
            adjacent = motion[index] if 0 <= index < len(motion) else None
            available = bool(valid and adjacent and adjacent["operation"] == "MoveL"
                             and adjacent["tool_symbol"] == chosen[0]
                             and adjacent["wobj_symbol"] == end["wobj_symbol"]
                             and math.dist(adjacent["xyz_m"], end["xyz_m"]) > 1e-12)
            availability[side] = dict(explicit_same_tool_off_glue_MoveL_available=available,
                adjacent_motion_line=adjacent["line"] if adjacent else None,
                adjacent_motion_operation=adjacent["operation"] if adjacent else None,
                interval_endpoint_line=end["line"])
            counts[side + "_explicit_neighbor_available"] += int(available)
            if not available:
                direction_masks[side].append(segment["segment_id"])
        row = dict(schema=SCHEMA,
            sample_id=stable([inputs[str(source_path)]["sha256"], reference["sha256"], segment["line_start"], segment["line_end"]]),
            feature_version=FEATURE_VERSION, group_id=family, split=None,
            features=dict(curve_points_normalized=[[(v - c) / scale for v, c in zip(p, center)] for p in points],
                          vehicle_bbox_m=bbox, candidates=candidates),
            preference=dict(chosen_indices=[symbols.index(chosen[0])] if valid else [], label_mask=valid,
                semantics="human_demonstrated_preference_not_feasibility",
                unchosen_candidate_collision_label=None),
            direction_labels={side: dict(label=None, label_mask=False,
                reason="direction_head_not_enabled; original tooldata/wobjdata calibration not supplied")
                for side in ("approach", "retreat")},
            audit=dict(task_id=segment["segment_id"], demonstrator_robot_id=rid,
                candidate_tool_symbols=symbols, demonstrated_tool_symbols=chosen,
                tool_label_status=status, direction_source_availability=availability,
                process_length_m=length, source_vertex_count=len(actual),
                procedure=actual[0]["procedure"], scene_geometry_group_id=scene_group),
            provenance=dict(source_station=dict(file=str(source_path), sha256=inputs[str(source_path)]["sha256"]),
                rapid=dict(file=str(path), sha256=reference["sha256"],
                           line_start=segment["line_start"], line_end=segment["line_end"],
                           node_lines=[m["line"] for m in actual],
                           tool_label_lines=[m["line"] for m in actual]),
                tool_mount=dict(file=str(mount_path), sha256=inputs[str(mount_path)]["sha256"])))
        rows.append(row)
        local_order[reference["sha256"]].append((first, row))
    if len(rows) != source["counts"]["source_segment_count"] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Source task count or sample identity mismatch")
    groups = {r["group_id"] for r in rows}
    adjacent = {g: set() for g in groups}
    for ordered in local_order.values():
        ordered.sort(key=lambda x: x[0])
        for (_, a), (_, b) in zip(ordered, ordered[1:]):
            if a["group_id"] != b["group_id"]:
                adjacent[a["group_id"]].add(b["group_id"])
                adjacent[b["group_id"]].add(a["group_id"])
    bucket = lambda g: int(stable([args.split_seed, g])[:8], 16) % 10
    holdout_tasks = set(args.holdout_task_id)
    if holdout_tasks - {r['audit']['task_id'] for r in rows}:
        raise ValueError('Requested held-out task is absent from the actual source')
    fixed_holdout_groups = {r['group_id'] for r in rows if r['audit']['task_id'] in holdout_tasks}
    evaluation = {g for g in groups if bucket(g) in (0, 1)} | fixed_holdout_groups
    purge_eval = set().union(*(adjacent[g] for g in evaluation)) - evaluation if evaluation else set()
    validation = {g for g in groups - evaluation - purge_eval if bucket(g) in (2, 3)}
    purge_val = (set().union(*(adjacent[g] for g in validation)) - evaluation - validation) if validation else set()
    purged = purge_eval | purge_val
    for row in rows:
        group = row["group_id"]
        row["split"] = ("evaluation" if group in evaluation else "validation" if group in validation
                        else "purged_neighbor" if group in purged else "train")
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "strategy_demonstrations.jsonl"
    with data_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    split_counts = {split: dict(rows=sum(r["split"] == split for r in rows),
        groups=len({r["group_id"] for r in rows if r["split"] == split}),
        demonstrated_tools=dict(Counter(r["audit"]["demonstrated_tool_symbols"][0] for r in rows
            if r["split"] == split and r["preference"]["label_mask"])))
        for split in ("train", "validation", "evaluation", "purged_neighbor")}
    report = dict(schema="strategy_demonstration_dataset/v1", feature_version=FEATURE_VERSION,
        resources=str(resources), runtime_identity={k: runtime.get(k) for k in ("station_id", "name", "revision", "vehicle_id")},
        counts=dict(counts), samples=len(rows), shape_families=len(groups), split_counts=split_counts,
        direction_missing_explicit_neighbor=direction_masks,
        normalization=dict(polyline_samples=args.polyline_samples, center_source="union registered vehicle bbox center",
            scale_source="maximum vehicle bbox half extent; uniform XYZ scale; no clipping",
            center_m=center, scale_m=scale, nozzle_frame="registered tool CAD coordinates; not human tool orientation",
            nozzle_fields="physical tip in metres and unit spray axis, no virtual target or pose answer"),
        grouping=dict(shape_quantum_m=args.shape_quantum_m,
            method="metric pairwise distances of arclength-resampled complete polyline; min forward/reverse signature; rigid/reflection invariant",
            scene_geometry_identity="vehicle component source NPZ hashes and bbox, independent of layout/profile/Q0",
            split_seed=args.split_seed,
            split_rule="Explicit holdout task families are evaluation only, plus SHA256([seed,group_id]) mod10:0,1 evaluation;2,3 validation if not evaluation-neighbor; remaining train; whole family stays together",
            fixed_holdout_task_ids=sorted(holdout_tasks),
            fixed_holdout_family_ids=sorted(fixed_holdout_groups),
            fixed_holdout_family_members=[r['audit']['task_id'] for r in rows if r['group_id'] in fixed_holdout_groups],
            fixed_holdout_preference_tools=dict(Counter(r['audit']['demonstrated_tool_symbols'][0] for r in rows
                if r['group_id'] in fixed_holdout_groups and r['preference']['label_mask'])),
            neighbor_purge="same RAPID module +/-1 complete ON/OFF interval; purge neighbor families without recursive adjacent-chain union",
            actual_family_members={g:[r["audit"]["task_id"] for r in rows if r["group_id"] == g]
                for g in sorted(groups) if sum(r["group_id"] == g for r in rows) > 1}),
        training_interface=dict(feature_path="features", label_path="preference.chosen_indices",
            mask_path="preference.label_mask", split_path="split", group_path="group_id",
            usable_head="nozzle preference only; no direction or physical-validity target",
            excluded_splits=["purged_neighbor"], audit_fields_are_model_features=False,
            unchosen_nozzles_are_invalid=False, pending_or_dead_end_is_unreachable_label=False),
        limitations=["One vehicle/station geometry only: grouped task holdout is not cross-vehicle validation.",
            "Human choice is a demonstration preference, not a whole-state/edge/route collision certificate.",
            "Source demonstrator robot can differ from allowed execution robot; no direct robot-assignment target is produced.",
            "Original tooldata/wobjdata calibration is absent; direction labels remain masked despite auditable adjacent MoveL availability.",
            "Adjacent means source execution neighbors; no CAD panel correspondence or new geometry was inferred."],
        inputs=inputs, extractor=dict(file=str(Path(__file__).resolve()), sha256=file_sha(Path(__file__).resolve())),
        output=dict(file=str(data_path), bytes=data_path.stat().st_size, sha256=file_sha(data_path)),
        planner_imports=0, geometry_calls=0, training_runs=0, application_files_written=False,
        forbidden_policy_feature_fields=["task_id", "robot_id", "tool_symbol", "orientation_wxyz", "configuration", "e1_m", "q7", "MoveL target pose"])
    (output / "dataset_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
    print(json.dumps({k:report[k] for k in ("samples", "counts", "shape_families", "split_counts", "output")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", required=True, help="Actual packaged 1.3.1 resources directory")
    parser.add_argument("--output-dir", required=True, help="New or empty independent dataset directory")
    parser.add_argument("--polyline-samples", type=int, default=16)
    parser.add_argument("--shape-quantum-m", type=float, default=.0001)
    parser.add_argument("--split-seed", default="human-strategy-20261204-v1")
    parser.add_argument("--holdout-task-id", action="append", default=[],
                        help="Audit-only fixed evaluation task; its full mirror/reverse family is excluded from train/validation")
    arguments = parser.parse_args()
    if arguments.polyline_samples < 2 or arguments.shape_quantum_m <= 0:
        parser.error("At least two samples and a positive grouping quantum are required")
    extract(arguments)
