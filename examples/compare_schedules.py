"""Compare two verified station exports using standard Python only."""
import argparse
import json
from collections import Counter
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path


def summarize(result):
    if not (result["accepted"] and result["joint_verified"] and result["has_complete_schedule"]):
        raise ValueError("Expected an accepted joint schedule")
    clock = result["verified_playback"]
    roster = sorted(clock["execution_robot_ids"])
    end = clock["makespan_s"]
    if not roster or len(set(roster)) != len(roster) or not isfinite(end) or end <= 0:
        raise ValueError("Invalid execution roster or duration")
    tasks, changes = {}, []
    counts = Counter()
    for row in clock["assignments"]:
        arm, task = row["robot_id"], row["seam_id"]
        lo, hi = row["process_start_s"], row["process_end_s"]
        if arm not in roster or task in tasks or not 0 <= lo < hi <= end:
            raise ValueError(f"Invalid execution interval for {task}")
        tasks[task] = row
        counts[arm] += 1
        changes.extend([(lo, 1, arm, task), (hi, -1, arm, task)])
    if set(tasks) != set(clock["task_ids"]) or len(tasks) != clock["covered_count"]:
        raise ValueError("Inconsistent task set")
    # Apply simultaneous stops before starts. Never count a zero-length overlap.
    previous, active, windows = 0., {}, []
    durations = [0.] * (len(roster) + 1)
    for t, events in groupby(sorted(changes), key=lambda e: e[0]):
        durations[len(active)] += t - previous
        if len(active) == len(roster) and t > previous:
            windows.append(dict(start_s=previous, end_s=t, tasks=dict(active)))
        for _, sign, robot, task in events:
            if sign == -1:
                if active.pop(robot, None) != task:
                    raise ValueError(f"Unmatched stop on {robot}")
            elif robot in active:
                raise ValueError(f"Overlapping tasks on {robot}")
            else:
                active[robot] = task
        previous = t
    durations[0] += end - previous
    if not isclose(durations[-1], clock["motion_overlap"]["glue_on"]["all_robot_s"], abs_tol=1e-7):
        raise ValueError("Processing intervals disagree with the shared clock")
    return dict(run_id=result["run_id"], clock_sha256=clock["clock_sha256"],
                covered=len(tasks), makespan_s=end, rail_m=clock["total_rail_distance_m"],
                tasks_per_robot={r: counts[r] for r in roster},
                seconds_by_dispensing_count=durations, all_dispensing_s=durations[-1],
                simultaneous_windows=windows), tasks


def compare(before, after):
    a, first = summarize(before)
    b, second = summarize(after)
    if (any(before[k] != after[k] for k in ("scenario_id", "constraint", "physical_components"))
            or first.keys() != second.keys() or a["tasks_per_robot"].keys() != b["tasks_per_robot"].keys()):
        raise ValueError("Compare identical stations, constraints, robot rosters and executed task sets")
    shifted = []
    for task in sorted(first):
        old, new = first[task], second[task]
        dt = new["process_start_s"] - old["process_start_s"]
        if (max(abs(dt),abs(new["process_end_s"]-old["process_end_s"])) > 1e-7
                or any(old[k] != new[k] for k in ("order", "robot_id", "mode_id"))):
            shifted.append(dict(task=task, before_robot=old["robot_id"], after_robot=new["robot_id"],
                                start_shift_s=dt, end_shift_s=new["process_end_s"] - old["process_end_s"],
                                old_order=old["order"], new_order=new["order"],
                                mode_changed=old["mode_id"] != new["mode_id"]))
    return dict(before=a, after=b, seconds_saved=a["makespan_s"] - b["makespan_s"],
                simultaneous_gain_s=b["all_dispensing_s"] - a["all_dispensing_s"],
                rail_saved_m=a["rail_m"] - b["rail_m"], changes=shifted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Original export directory")
    parser.add_argument("after", type=Path, help="New export directory")
    parser.add_argument("output", type=Path, help="New comparison JSON file")
    args = parser.parse_args()
    data = compare(*(json.loads((folder / "result.json").read_text("utf-8-sig"))
                     for folder in (args.before, args.after)))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"{data['seconds_saved']:.3f} s saved, {len(data['changes'])} tasks changed")

