"""Serialize one admitted ABB plan for on-demand CAD playback in the desktop."""

from base64 import b64encode
from gzip import compress
from math import isfinite


PHASES = ("approach", "dispense", "exit")


def model_data(station, names):
    from kinematics import load_arm
    from source_contract import configure_arm

    def tool_data(arm):
        return {"outlet_local_m": arm.physical_tip.tolist(),
                "tcp_local_m": (arm.physical_tip + .05 * arm.spray_axis).tolist()}

    first = next(iter(station.robots))
    reference = configure_arm(load_arm(first), first)
    model = {"pivots_m": reference.pivots.tolist(), "axes_xyz": reference.axes.tolist(),
             "tool_mount": reference.mount.T.ravel().tolist(),
             "default_tool": tool_data(reference),
             "tools": {name: tool_data(configure_arm(load_arm(first, name), first)) for name in sorted(n for n in names if n is not None)}}
    robots = {}
    for rid, robot in station.robots.items():
        arm = configure_arm(load_arm(rid), rid)
        point, direction, outlet = arm.process_point(station.parks[rid]['q'])
        robots[rid] = {"park_q": station.parks[rid]["q"], "preview_e1_m": robot["preview_e1_m"],
                       "e1_local_axis_xyz": (arm.base_zero[:3, :3].T @ [arm.rail_sign, 0, 0]).tolist(),
                       "park_tool": tool_data(arm), "park_world_tcp_m": point.tolist(),
                       "park_world_outlet_m": outlet.tolist(), "park_world_spray_axis": direction.tolist()}
    return model, robots


def encode_playback(manifest, packed):
    from kinematics import np

    binary = np.asarray(packed, dtype="<f8").tobytes()
    return {"schema_version": 1, **manifest, "encoding": "gzip-f64le-base64",
            "sample_count": len(packed),
            "samples_base64": b64encode(compress(binary, compresslevel=3, mtime=0)).decode("ascii")}


def build_playback(station, content):
    """Build a compact timeline from a saved complete plan and station model."""
    from kinematics import np

    summary = content["summary"]
    rows = summary["assignments"]
    if (summary.get("action") != "plan" or not summary.get("replay_ready")
            or summary.get("status") != "COMPLETE" or summary["scene_id"] != station.scene_id
            or not rows or any(row["status"] != "certified" for row in rows)):
        raise ValueError("当前规划尚未满足完整回放条件。")
    duration = summary["makespan_s"]
    if not isfinite(duration) or duration <= 0:
        raise ValueError("本次规划的回放时长无效。")
    route_rows = {row["seam_id"]: row for row in rows}
    paths = content["full_trajectories"]
    if len(route_rows) != len(rows) or {path["seam_id"] for path in paths} != set(route_rows) or len(paths) != len(rows):
        raise ValueError("回放轨迹未完整覆盖本次胶路。")

    model, robots = model_data(station, {path["tool_symbol"] for path in paths})

    packed = []
    trajectories = []
    reserved_until = {}
    for path in sorted(paths, key=lambda path: (route_rows[path["seam_id"]]["start_s"], path["robot_id"])):
        row = route_rows[path["seam_id"]]
        rid = path["robot_id"]
        start = row["start_s"]
        reserved_end = row["end_s"]
        if (rid not in robots or rid != row["robot_id"] or path["candidate_id"] != row["candidate_id"]
                or not all(isfinite(t) for t in (start, reserved_end))
                or start < 0 or reserved_end > duration + 1e-7 or start < reserved_until.get(rid, 0.) - 1e-7):
            raise ValueError(f"回放机器、候选或时序与规划不一致。{row['seam_id']}")
        reserved_until[rid] = reserved_end
        if tuple(p["name"] for p in path["phases"]) != PHASES:
            raise ValueError(f"回放轨迹缺少必要阶段。{row['seam_id']}")
        clock = start
        previous_q = robots[rid]["park_q"]
        phases = []
        for phase in path["phases"]:
            points = phase["samples"]
            values = np.asarray([[point["phase_time_s"], *point["q"]] for point in points], dtype="<f8")
            if (values.ndim != 2 or values.shape[1] != 8 or len(values) < 1 or not np.isfinite(values).all()
                    or abs(values[0, 0]) > 1e-9 or (np.diff(values[:, 0]) <= 0).any()
                    or not np.allclose(values[0, 1:], previous_q, rtol=0, atol=1e-8)):
                raise ValueError(f"回放阶段关键帧或衔接无效。{row['seam_id']}")
            end = clock + float(values[-1, 0])
            phases.append({"name": phase["name"], "start_s": clock, "end_s": end,
                           "sample_offset": len(packed), "sample_count": len(values)})
            packed.extend(values)
            clock = end
            previous_q = values[-1, 1:]
        if clock > reserved_end + 1e-7 or not np.allclose(previous_q, robots[rid]["park_q"], rtol=0, atol=1e-8):
            raise ValueError(f"回放未在调度边界内回到停驻位。{row['seam_id']}")
        trajectories.append({"seam_id": row["seam_id"], "robot_id": rid, "candidate_id": row["candidate_id"],
                             "start_s": start, "end_s": clock, "tool_symbol": path["tool_symbol"], "phases": phases})
    return encode_playback({
        "id": summary["run_id"], "scene_id": summary["scene_id"], "start_s": 0.,
        "duration_s": duration, "active_robot_ids": [rid for rid in robots if rid in reserved_until],
        "hold_previous": True, "robots": robots, "kinematics": model, "trajectories": trajectories,
    }, packed)


def build_recovery_playback(station, context, recovered):
    """Display the rechecked suffix at the original elapsed-clock position."""
    from kinematics import np

    current = context.timeline()
    start = recovered["start_s"]
    end = recovered["planned_end_s"]
    if (recovered.get("status") != "RECOVERED" or recovered.get("rollback") is not False
            or recovered["scene_id"] != station.scene_id or recovered["run_id"] != current["run_id"]
            or not all(isfinite(value) for value in (start, end)) or start < 0 or end < start
            or set(recovered["clips"]) != set(station.robots)
            or set(recovered["stop_q"]) != set(station.robots)):
        raise ValueError("恢复轨迹与当前回放不一致。")
    stopped = context.state(start)
    names = ({clip["tool_symbol"] for clips in recovered["clips"].values() for clip in clips}
             | {state[1] for state in stopped.values() if state[1] is not None})
    model, robots = model_data(station, names)
    packed = []
    trajectories = []
    for rid, clips in recovered["clips"].items():
        q = np.asarray(recovered["stop_q"][rid], dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or not np.allclose(q, stopped[rid][0], rtol=0, atol=1e-8):
            raise ValueError(f"恢复轨迹停驻构型无效。{rid}")
        robots[rid]["station_park_q"] = robots[rid]["park_q"]
        robots[rid]["park_q"] = q.tolist()
        tool = stopped[rid][1]
        if tool is not None:
            robots[rid]["park_tool"] = model["tools"][tool]
            robots[rid]["park_tool_symbol"] = tool
        clock = start
        for clip in clips:
            times = np.asarray(clip["t_s"], dtype=float)
            states = np.asarray(clip["q"], dtype=float)
            if (clip["robot_id"] != rid or clip["phase"] not in PHASES or times.ndim != 1 or not len(times)
                    or states.shape != (len(times), 7) or not np.isfinite(times).all()
                    or not np.isfinite(states).all() or times[0] < clock - 1e-7 or times[-1] > end + 1e-7
                    or (np.diff(times) <= 0).any() or not np.allclose(states[0], q, rtol=0, atol=1e-8)):
                raise ValueError(f"恢复轨迹存在无效或不连续的片段。{rid}")
            phase = {"name": clip["phase"], "start_s": float(times[0]), "end_s": float(times[-1]),
                     "sample_offset": len(packed), "sample_count": len(times)}
            packed.extend(np.column_stack((times - times[0], states)))
            trajectories.append({**{key: clip[key] for key in ("robot_id", "seam_id", "candidate_id", "tool_symbol")},
                                 "start_s": phase["start_s"], "end_s": phase["end_s"], "phases": [phase]})
            q = states[-1]
            clock = phase["end_s"]
    return encode_playback({
        "id": recovered["run_id"], "scene_id": recovered["scene_id"],
        "start_s": start, "duration_s": end, "hold_previous": True,
        "vehicle_shift_m": recovered["vehicle_shift_m"], "completed_seam_ids": recovered["finished_seam_ids"],
        "active_robot_ids": [rid for rid, clips in recovered["clips"].items() if clips],
        "robots": robots, "kinematics": model, "trajectories": trajectories,
    }, packed)
