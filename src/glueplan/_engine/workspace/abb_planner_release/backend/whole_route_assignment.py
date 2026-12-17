"""Budgeted exact reference for small graphs of checked whole processing modes.

This is not a production-scale 164-task solver.  Input adapters must supply
complete, current single-arm body/self geometry reports for every admitted
segment.  The strict transport envelope below binds that report to every
original q7/time/tool/glue node; it does not generate a geometry certificate.
Four-arm moving-pair safety is deliberately left to a subsequent joint verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
from typing import Callable, Iterable, Mapping, Sequence

from source_station_profile import ROBOTS, SourceStationProfile


SOLVER_SCOPE = "bounded_small_graph_exact_reference"
SUPPORTED_PROFILE_SCHEMA = "source_station_profile/v2"
DEFAULT_MAX_TASKS = 12
HARD_MAX_TASKS = 16


class AssignmentInputError(ValueError):
    pass


class SmallGraphLimitError(AssignmentInputError):
    pass


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _sha(value) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _finite(value, name) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise AssignmentInputError(f"{name}: finite real required")
    return float(value)


def _q7(row) -> tuple[float, ...]:
    if isinstance(row, (str, bytes, Mapping)):
        raise AssignmentInputError("q7 must have seven real entries")
    try:
        answer = tuple(_finite(x, "q7") for x in row)
    except TypeError as exc:
        raise AssignmentInputError("q7 must have seven real entries") from exc
    if len(answer) != 7:
        raise AssignmentInputError("q7 must have seven real entries")
    return answer


def _name(value, label) -> str:
    if not isinstance(value, str) or not value:
        raise AssignmentInputError(f"nonempty {label} required")
    return value


def _hash_name(value, label) -> str:
    if (not isinstance(value, str) or len(value) != 64 or
            any(x not in "0123456789abcdef" for x in value)):
        raise AssignmentInputError(f"invalid {label} SHA256")
    return value


def start_node(robot_id: str) -> str:
    return f"@start:{robot_id}"


def terminal_node(robot_id: str) -> str:
    return f"@terminal:{robot_id}"


@dataclass(frozen=True, slots=True)
class CommandSegment:
    """Original command clock and states, without geometry assertions."""
    q7: tuple[tuple[float, ...], ...]
    time_s: tuple[float, ...]
    tool_symbols: tuple[str, ...]
    glue_on: tuple[bool, ...]
    phase: str

    def __post_init__(self):
        object.__setattr__(self, "q7", tuple(_q7(x) for x in self.q7))
        object.__setattr__(self, "time_s", tuple(_finite(x, "time") for x in self.time_s))
        object.__setattr__(self, "tool_symbols", tuple(_name(x, "tool") for x in self.tool_symbols))
        object.__setattr__(self, "glue_on", tuple(self.glue_on))
        n = len(self.q7)
        if not n or any(len(x) != n for x in (self.time_s, self.tool_symbols, self.glue_on)):
            raise AssignmentInputError("matching nonempty q7/time/tool/glue arrays required")
        if self.time_s[0] != 0:
            raise AssignmentInputError("every original segment clock must start at zero")
        if self.phase not in ("process", "approach", "transfer", "exit", "hold"):
            raise AssignmentInputError("unsupported segment phase")
        if any(type(x) is not bool for x in self.glue_on):
            raise AssignmentInputError("glue states must be strict bool")
        if any(x != (self.phase == "process") for x in self.glue_on):
            raise AssignmentInputError("only whole processing segments may have glue on")
        for i in range(n - 1):
            dt = self.time_s[i + 1] - self.time_s[i]
            if dt < 0 or (dt == 0 and (self.q7[i] != self.q7[i + 1] or
                                     self.tool_symbols[i] != self.tool_symbols[i + 1])):
                raise AssignmentInputError("command changes require increasing time")
        if self.phase == "process" and self.duration_s <= 0:
            raise AssignmentInputError("whole processing mode requires positive duration")
        if self.phase == "hold" and (any(q != self.q7[0] for q in self.q7) or
                                      any(t != self.tool_symbols[0] for t in self.tool_symbols)):
            raise AssignmentInputError("static hold cannot move or change tool")

    @property
    def duration_s(self) -> float:
        return self.time_s[-1]

    def to_dict(self) -> dict:
        return {"q7": [list(q) for q in self.q7], "time_s": list(self.time_s),
                "tool_symbols": list(self.tool_symbols), "glue_on": list(self.glue_on), "phase": self.phase}

    @property
    def command_sha256(self) -> str:
        return _sha(self.to_dict())


@dataclass(frozen=True, slots=True, init=False)
class CheckedSegment:
    """Immutable transport of caller-supplied complete single-arm evidence.

    ``from_verified_receipt`` is an adapter boundary, not a verifier.  Its raw
    report must originate in the current complete-segment verifier, not in a
    historical library, a process-only subset, or an accepted summary flag.
    Analytic tests explicitly identify their geometry as analytic fixtures.
    """
    commands: CommandSegment
    _receipt: bytes

    @classmethod
    def from_verified_receipt(cls, commands: CommandSegment, receipt: Mapping) -> "CheckedSegment":
        if type(commands) is not CommandSegment:
            raise AssignmentInputError("CommandSegment required")
        r = json.loads(_json(dict(receipt)))
        if r.get("schema") != "whole_route_segment_geometry/v1" or r.get("status") != "passed":
            raise AssignmentInputError("current complete geometry receipt required")
        if r.get("single_arm_body_self_verified") is not True or r.get("body_offset_cases") != 3:
            raise AssignmentInputError("body/self and all three body-offset cases required")
        if r.get("scene_time_invariant") is not True:
            raise AssignmentInputError("static single-arm scene scope required")
        for key in ("profile_id", "scene_scope_sha256", "source_verifier_sha256"):
            _hash_name(r.get(key), key)
        if r.get("robot_id") not in ROBOTS:
            raise AssignmentInputError("geometry receipt robot required")
        _name(r.get("owner_id"), "geometry owner")
        if r.get("command_sha256") != commands.command_sha256:
            raise AssignmentInputError("geometry receipt / original command clock mismatch")
        if (r.get("checked_node_indices") != list(range(len(commands.q7))) or
                any(type(i) is not int for i in r["checked_node_indices"])):
            raise AssignmentInputError("complete original node coverage required")
        if (r.get("checked_interval_indices") != list(range(len(commands.q7) - 1)) or
                any(type(i) is not int for i in r["checked_interval_indices"])):
            raise AssignmentInputError("complete original interval coverage required")
        if not isinstance(r.get("raw_report"), dict) or not r["raw_report"]:
            raise AssignmentInputError("original verification report must be retained")
        obj = object.__new__(cls)
        object.__setattr__(obj, "commands", commands)
        object.__setattr__(obj, "_receipt", _json(r))
        return obj

    def receipt(self) -> dict:
        return json.loads(self._receipt)

    @property
    def receipt_sha256(self) -> str:
        return hashlib.sha256(self._receipt).hexdigest()


@dataclass(frozen=True, slots=True)
class ProcessingMode:
    mode_id: str
    task_id: str
    robot_id: str
    segment: CheckedSegment


@dataclass(frozen=True, slots=True)
class AirConnection:
    connection_id: str
    robot_id: str
    source: str
    target: str
    status: str
    segment: CheckedSegment | None = None
    static_hold: bool = False


@dataclass(frozen=True, slots=True)
class RobotTerminal:
    robot_id: str
    q7: tuple[float, ...]
    tool_symbol: str
    static_hold: CheckedSegment

    def __post_init__(self):
        object.__setattr__(self, "q7", _q7(self.q7))
        _name(self.tool_symbol, "terminal tool")


@dataclass(frozen=True, slots=True)
class _Path:
    mask: int
    last: str
    modes: tuple[str, ...]
    connections: tuple[str, ...]
    segments: tuple[tuple[str, CheckedSegment], ...]
    duration: float
    rail_time: float


class _BudgetStop(Exception):
    pass


def solve_whole_route_assignment(
    profile: SourceStationProfile, task_ids: Iterable[str], terminals: Sequence[RobotTerminal],
    modes: Sequence[ProcessingMode], connections: Sequence[AirConnection], *,
    wall_seconds: float = 10.0, started: float | None = None,
    clock: Callable[[], float] = time.perf_counter, maximum_states: int = 100_000,
    maximum_tasks: int = DEFAULT_MAX_TASKS,
    allowed_source_verifier_sha256: Iterable[str] = (),
) -> dict:
    """Lexicographic exact reference; budgeted results retain a feasible incumbent.

    Coverage counts distinct supplied tasks; all four chains must always exist.
    A budget-limited incumbent is not an optimality certificate or a jointly
    verified plan.  Task sets above ``maximum_tasks`` are explicitly rejected.
    """
    began = _finite(clock() if started is None else started, "started")
    budget = _finite(wall_seconds, "wall_seconds")
    if budget <= 0:
        raise AssignmentInputError("positive wall_seconds required")
    if type(maximum_states) is not int or maximum_states <= 0:
        raise AssignmentInputError("positive maximum_states required")
    if type(maximum_tasks) is not int or not 1 <= maximum_tasks <= HARD_MAX_TASKS:
        raise SmallGraphLimitError(f"maximum_tasks must be in 1..{HARD_MAX_TASKS}")
    if type(profile) is not SourceStationProfile:
        raise AssignmentInputError("current immutable SourceStationProfile required")
    pd = profile.to_dict()
    pid = pd.pop("profile_id")
    if pd.get("schema") != SUPPORTED_PROFILE_SCHEMA:
        raise AssignmentInputError("current corrected source_station_profile/v2 required")
    if pid != profile.profile_id or _sha(pd) != pid:
        raise AssignmentInputError("profile canonical identity mismatch")
    tasks = tuple(sorted(_name(x, "task ID") for x in task_ids))
    if len(set(tasks)) != len(tasks):
        raise AssignmentInputError("duplicate task ID")
    if len(tasks) > maximum_tasks:
        raise SmallGraphLimitError(f"{len(tasks)} tasks exceed small-graph limit {maximum_tasks}")
    mode_list, edge_list, terminal_list = tuple(modes), tuple(connections), tuple(terminals)
    if len(mode_list) > 256 or len(edge_list) > 4096:
        raise SmallGraphLimitError("small-graph mode / connection limit exceeded")
    bits = {task: 1 << i for i, task in enumerate(tasks)}
    allowed_verifiers = frozenset(_hash_name(x, "allowed verifier") for x in allowed_source_verifier_sha256)
    if not allowed_verifiers:
        raise AssignmentInputError("caller must explicitly register the allowed complete-segment verifier SHA")
    stats = {"expanded_labels": 0, "station_combinations": 0, "pareto_pruned": 0,
             "complete_robot_paths": 0, "checkpoints": 0}
    steps = 0
    deadline = began + budget
    if not math.isfinite(deadline):
        raise AssignmentInputError("finite deadline required")

    last_clock = began
    def read_clock():
        nonlocal last_clock
        now = _finite(clock(), "clock")
        if now < last_clock:
            raise AssignmentInputError("clock must be monotonic and not precede started")
        last_clock = now
        return now

    def check(count=False):
        nonlocal steps
        stats["checkpoints"] += 1
        if count:
            steps += 1
        now = read_clock()
        if now >= deadline:
            raise _BudgetStop("wall_deadline")
        if steps > maximum_states:
            raise _BudgetStop("maximum_states")

    geometry_scopes = set()
    metrics = {}

    def bind(segment, owner, robot, phase):
        if type(segment) is not CheckedSegment or segment.commands.phase != phase:
            raise AssignmentInputError(f"{owner}: checked {phase} segment required")
        r = segment.receipt()
        if r["profile_id"] != pid or r["owner_id"] != owner or r["robot_id"] != robot:
            raise AssignmentInputError(f"{owner}: stale profile, owner, or robot geometry binding")
        if r["source_verifier_sha256"] not in allowed_verifiers:
            raise AssignmentInputError(f"{owner}: unregistered source geometry verifier")
        geometry_scopes.add(r["scene_scope_sha256"])
        metric = profile.evaluate_commands(robot, segment.commands.q7, segment.commands.time_s,
                                            require_initial=False)
        metrics[id(segment)] = metric["rail_moving_time_s"]
        return segment

    by_mode = {}
    for m in mode_list:
        if type(m) is not ProcessingMode or m.robot_id not in ROBOTS or m.task_id not in bits:
            raise AssignmentInputError("mode robot / requested task mismatch")
        _name(m.mode_id, "mode ID")
        if m.mode_id.startswith("@") or m.mode_id in by_mode:
            raise AssignmentInputError("duplicate or reserved mode ID")
        bind(m.segment, m.mode_id, m.robot_id, "process")
        by_mode[m.mode_id] = m
    if (len(terminal_list) != 4 or any(type(x) is not RobotTerminal for x in terminal_list) or
            {x.robot_id for x in terminal_list} != set(ROBOTS)):
        raise AssignmentInputError("exactly four fixed terminal definitions required")
    by_terminal = {x.robot_id: x for x in terminal_list}
    for terminal in terminal_list:
        hold = bind(terminal.static_hold, f"@terminal_hold:{terminal.robot_id}", terminal.robot_id, "hold")
        if any(q != terminal.q7 for q in hold.commands.q7) or any(
                t != terminal.tool_symbol for t in hold.commands.tool_symbols):
            raise AssignmentInputError("terminal static evidence does not match fixed endpoint")

    def endpoints(node, robot, outgoing):
        if node == start_node(robot) and outgoing:
            r = pd["robots"][robot]
            return tuple(r["initial_q7"]), r["source_initial_tool_symbol"]
        if node == terminal_node(robot) and not outgoing:
            t = by_terminal[robot]
            return t.q7, t.tool_symbol
        m = by_mode.get(node)
        if m is None or m.robot_id != robot:
            raise AssignmentInputError("connection must refer to same-robot start/mode/terminal nodes")
        c = m.segment.commands
        return (c.q7[-1], c.tool_symbols[-1]) if outgoing else (c.q7[0], c.tool_symbols[0])

    by_edge, outgoing, excluded = {}, {}, []
    for e in edge_list:
        if type(e) is not AirConnection or e.robot_id not in ROBOTS:
            raise AssignmentInputError("AirConnection with one of four robots required")
        _name(e.connection_id, "connection ID")
        if (e.connection_id in by_edge or e.connection_id in by_mode or e.connection_id.startswith("@") or
                e.status not in ("verified", "unverified", "unresolved", "failed")):
            raise AssignmentInputError("duplicate connection ID or unknown connection status")
        if type(e.static_hold) is not bool:
            raise AssignmentInputError("static_hold must be bool")
        left, right = endpoints(e.source, e.robot_id, True), endpoints(e.target, e.robot_id, False)
        by_edge[e.connection_id] = e
        if e.status != "verified":
            if e.segment is not None:
                raise AssignmentInputError("nonverified connection must not carry an admitted checked segment")
            excluded.append({"connection_id": e.connection_id, "status": e.status})
            continue
        phase = ("hold" if e.static_hold else "approach" if e.source == start_node(e.robot_id)
                 else "exit" if e.target == terminal_node(e.robot_id) else "transfer")
        s = bind(e.segment, e.connection_id, e.robot_id, phase)
        c = s.commands
        if (c.q7[0], c.tool_symbols[0]) != left or (c.q7[-1], c.tool_symbols[-1]) != right:
            raise AssignmentInputError(f"{e.connection_id}: state / tool endpoint mismatch")
        if e.source == start_node(e.robot_id) and e.target == terminal_node(e.robot_id):
            if not e.static_hold or left != right:
                raise AssignmentInputError("zero-task robot requires an explicitly checked static hold edge")
        elif e.static_hold:
            raise AssignmentInputError("static_hold marker is reserved for the zero-task edge")
        outgoing.setdefault((e.robot_id, e.source), []).append(e)
    if len(geometry_scopes) != 1:
        raise AssignmentInputError("all segment receipts must bind one fixed scene geometry scope")
    scene_scope = next(iter(geometry_scopes))
    for edges in outgoing.values():
        edges.sort(key=lambda e: (e.target, e.connection_id))
    problem_id = _sha({
        "profile_id": pid, "task_ids": tasks, "scene_scope_sha256": scene_scope,
        "allowed_source_verifier_sha256": sorted(allowed_verifiers),
        "modes": sorted((m.mode_id, m.task_id, m.robot_id, m.segment.receipt_sha256) for m in mode_list),
        "connections": sorted((e.connection_id, e.robot_id, e.source, e.target, e.status,
                               e.segment.receipt_sha256 if e.segment else None, e.static_hold) for e in edge_list),
        "terminals": sorted((t.robot_id, t.q7, t.tool_symbol, t.static_hold.receipt_sha256) for t in terminal_list),
    })

    def append_path(path, edge, mode=None):
        additions = [(edge.connection_id, edge.segment)]
        if mode is not None:
            additions.append((mode.mode_id, mode.segment))
        duration = path.duration
        for _, s in additions:
            duration += s.commands.duration_s
        tx = math.fsum([path.rail_time, *(metrics[id(s)] for _, s in additions)])
        if not math.isfinite(duration) or not math.isfinite(tx):
            raise AssignmentInputError("nonfinite path cost")
        return _Path(path.mask | (bits[mode.task_id] if mode else 0),
                     mode.mode_id if mode else edge.target,
                     path.modes + ((mode.mode_id,) if mode else ()),
                     path.connections + (edge.connection_id,), path.segments + tuple(additions), duration, tx)

    options = {r: [] for r in ROBOTS}
    best = None
    best_score = None

    def consider(paths):
        nonlocal best, best_score
        mask = 0
        for p in paths:
            if mask & p.mask:
                return
            mask |= p.mask
        score = (-mask.bit_count(), max(p.duration for p in paths), math.fsum(p.rail_time for p in paths),
                 tuple((p.modes, p.connections) for p in paths))
        if best_score is None or score < best_score:
            best, best_score = tuple(paths), score

    # Checked zero-task chains form a valid initial station incumbent if all four exist.
    for robot in ROBOTS:
        empty = _Path(0, start_node(robot), (), (), (), 0.0, 0.0)
        for edge in outgoing.get((robot, start_node(robot)), ()):
            if edge.target == terminal_node(robot):
                options[robot].append(append_path(empty, edge))
    if all(options.values()):
        consider(tuple(min(options[r], key=lambda p: (p.duration, p.rail_time, p.connections)) for r in ROBOTS))

    def completed(robot, path):
        stats["complete_robot_paths"] += 1
        group = options[robot]
        # Dominance is valid for the same covered task set and fixed terminal.
        if any(p.mask == path.mask and p.duration <= path.duration and p.rail_time <= path.rail_time for p in group):
            return
        group[:] = [p for p in group if not (p.mask == path.mask and path.duration <= p.duration and path.rail_time <= p.rail_time)]
        group.append(path)
        # Keep newly found valid station incumbents before the exhaustive combination pass.
        choices = []
        for i, r in enumerate(ROBOTS):
            if r == robot:
                choices.append((path,))
            else:
                holds = tuple(p for p in options[r] if p.mask == 0)
                choices.append(tuple(dict.fromkeys((best[i], *holds))) if best else holds)
        if all(choices):
            for paths in itertools.product(*choices):
                check(True)
                consider(paths)

    limited, termination = False, "exhaustive_small_graph_search"
    try:
        check()
        for robot in ROBOTS:
            empty = _Path(0, start_node(robot), (), (), (), 0.0, 0.0)
            layers = {0: [empty]}
            frontier = {(0, empty.last): [empty]}
            for depth in range(len(tasks) + 1):
                for path in tuple(layers.get(depth, ())):
                    check(True)
                    if path not in frontier.get((path.mask, path.last), ()):
                        continue
                    stats["expanded_labels"] += 1
                    for edge in outgoing.get((robot, path.last), ()):
                        check(True)
                        if edge.target == terminal_node(robot):
                            if path.mask:
                                completed(robot, append_path(path, edge))
                            continue
                        mode = by_mode[edge.target]
                        if path.mask & bits[mode.task_id]:
                            continue  # excludes cycles and assigning two modes of one task
                        candidate = append_path(path, edge, mode)
                        key = (candidate.mask, candidate.last)
                        labels = frontier.setdefault(key, [])
                        if any(p.duration <= candidate.duration and p.rail_time <= candidate.rail_time for p in labels):
                            stats["pareto_pruned"] += 1
                            continue
                        labels[:] = [p for p in labels if not (candidate.duration <= p.duration and candidate.rail_time <= p.rail_time)]
                        labels.append(candidate)
                        layers.setdefault(depth + 1, []).append(candidate)
        def combine(i, mask, selected):
            check(True)
            if i == 4:
                stats["station_combinations"] += 1
                consider(selected)
                return
            for path in options[ROBOTS[i]]:
                if not (mask & path.mask):
                    combine(i + 1, mask | path.mask, (*selected, path))
        combine(0, 0, ())
        check()
    except _BudgetStop as exc:
        limited, termination = True, str(exc)
    stats["state_budget_steps"] = steps

    def path_record(robot, path, station_cmax):
        phases, records, offset = [], [], 0.0
        for owner, checked in path.segments:
            c = checked.commands
            rows = [{"time_s": offset + t, "q7": list(q), "tool_symbol": tool, "glue_on": glue,
                     "phase": c.phase, "owner_id": owner, "original_node_index": i}
                    for i, (t, q, tool, glue) in enumerate(zip(c.time_s, c.q7, c.tool_symbols, c.glue_on))]
            phases.append({"owner_id": owner, "phase": c.phase, "station_start_s": offset,
                           "station_end_s": offset + c.duration_s, "original_commands": c.to_dict(),
                           "command_sha256": c.command_sha256,
                           "geometry_receipt_sha256": checked.receipt_sha256,
                           "geometry_receipt": checked.receipt()})
            records.extend(rows)  # retain both independent boundary rows, including glue switches
            offset += c.duration_s
        terminal = by_terminal[robot]
        return {"robot_id": robot, "task_ids": [by_mode[x].task_id for x in path.modes],
                "mode_ids": list(path.modes), "connection_ids": list(path.connections),
                "completion_time_s": path.duration, "rail_moving_time_s": path.rail_time,
                "phases": phases, "original_clock_nodes": records,
                "terminal_hold_until_s": station_cmax, "terminal_hold_from_s": path.duration,
                "terminal_hold_q7": list(terminal.q7), "terminal_hold_tool_symbol": terminal.tool_symbol,
                "terminal_hold_geometry_receipt": terminal.static_hold.receipt(),
                "static_hold_clock_extension": "same checked constant state in the static single-arm scene"}

    incumbent = None
    if best is not None:
        selected = sorted(task for task in tasks if any(p.mask & bits[task] for p in best))
        cmax = max(p.duration for p in best)
        incumbent = {"profile_id": pid, "problem_id": problem_id, "covered_task_ids": selected,
                     "unresolved_task_ids": [t for t in tasks if t not in selected],
                     "objectives": {"covered_task_count": len(selected), "Cmax_s": cmax,
                                    "rail_moving_time_s": math.fsum(p.rail_time for p in best)},
                     "robot_chains": {r: path_record(r, p, cmax) for r, p in zip(ROBOTS, best)},
                     "complete_single_arm_chains": True, "joint_verified": False,
                     "joint_verification_required": {"robots": list(ROBOTS), "pair_count": 6,
                         "include_all_original_nodes_and_glue_boundaries": True,
                         "include_terminal_holds_until_Cmax": True,
                         "minimum_pair_clearance_m": 0.007,
                         "resolution_limits": {"time_s": 0.025, "joint_rad": 0.01, "rail_m": 0.004}},
                     "geometry_scope": {"scene_scope_sha256": scene_scope,
                         "single_arm_body_self_three_body_offsets_only": True,
                         "four_robot_common_time_safety": "unverified"}}
        incumbent["assignment_id"] = _sha(incumbent)
    elapsed = read_clock() - began
    if elapsed >= budget:
        limited, termination = True, "wall_deadline"
    report = {"schema": "whole_route_assignment_result/v1", "solver_scope": SOLVER_SCOPE,
              "profile_id": pid, "problem_id": problem_id,
              "status": "budget_exhausted" if limited else "optimal" if best else "no_complete_station_chain",
              "termination_reason": termination,
              "optimality_proven": not limited and best is not None,
              "joint_verified": False, "physical_execution_authorized": False,
              "objective_order": ["maximize_covered_task_count", "minimize_Cmax_at_fixed_coverage",
                                  "minimize_rail_moving_time_at_fixed_coverage_and_Cmax"],
              "requested_task_ids": list(tasks), "unresolved_connection_ids": excluded,
              "unresolved_task_ids": incumbent["unresolved_task_ids"] if incumbent else list(tasks),
              "all_requested_tasks_covered": incumbent is not None and not incumbent["unresolved_task_ids"],
              "incumbent": incumbent, "elapsed_s": elapsed, "wall_seconds": budget,
              "maximum_tasks": maximum_tasks, "hard_maximum_tasks": HARD_MAX_TASKS,
              "maximum_states": maximum_states, "stats": stats,
              "allowed_source_verifier_sha256": sorted(allowed_verifiers),
              "input_geometry_contract": "caller_complete_segment_reports_bound_but_not_replayed_by_this_solver",
              "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report["result_sha256"] = _sha(report)
    # Include output/receipt construction in the same wall clock.  A late
    # optimal result is retained as an incumbent, never labelled in-budget.
    report["elapsed_s"] = read_clock() - began
    if report["elapsed_s"] >= budget:
        report["status"] = "budget_exhausted"
        report["optimality_proven"] = False
        report["termination_reason"] = "wall_deadline"
    report["result_sha256"] = _sha({k: v for k, v in report.items() if k != "result_sha256"})
    return report


def make_joint_verification_request(result: Mapping, profile: SourceStationProfile) -> dict:
    """Export an identity-checked request to a subsequent common-time verifier.

    No callback result or summary dictionary is promoted to JointTimeProof or
    VerifiedPlan here.  The consumer must reconstruct all four chains, extend
    checked terminal holds, check all six moving pairs, and then issue its own
    existing typed proof.  Failed/unknown checks return to allocation as new
    connection/mode/timing constraints rather than changing this sealed input.
    """
    r = json.loads(_json(dict(result)))
    supplied = r.pop("result_sha256", None)
    if supplied != _sha(r) or r.get("schema") != "whole_route_assignment_result/v1":
        raise AssignmentInputError("assignment result identity mismatch")
    if (type(profile) is not SourceStationProfile or r.get("profile_id") != profile.profile_id or
            profile.to_dict().get("schema") != SUPPORTED_PROFILE_SCHEMA):
        raise AssignmentInputError("joint request source profile mismatch")
    inc = r.get("incumbent")
    if not isinstance(inc, dict):
        raise AssignmentInputError("no complete four-chain incumbent to verify")
    assignment = dict(inc)
    aid = assignment.pop("assignment_id", None)
    if aid != _sha(assignment) or inc.get("complete_single_arm_chains") is not True:
        raise AssignmentInputError("incumbent identity mismatch")
    if set(inc.get("robot_chains", {})) != set(ROBOTS):
        raise AssignmentInputError("all four explicit robot chains required")
    request = {"schema": "whole_route_common_time_verification_request/v1",
               "profile_id": profile.profile_id, "problem_id": r["problem_id"],
               "assignment_id": aid, "assignment": inc,
               "geometry_scope": inc["geometry_scope"],
               "coverage_complete": r["all_requested_tasks_covered"],
               "assignment_was_within_search_budget": r["status"] != "budget_exhausted",
               "joint_verified": False,
               "verification_requirements": inc["joint_verification_required"]}
    request["request_sha256"] = _sha(request)
    return request
