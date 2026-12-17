"""Sampled ABB replay clearance and exact-stop suffix replanning."""

from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, permutations
from math import ceil, isfinite


WARNING_M = .010
SELF_M = .001
SAMPLE_S = .05
PHASES = ('approach', 'dispense', 'exit')
ORIGIN = (0., 0., 0.)


@dataclass(frozen=True)
class Clip:
    robot_id: str
    seam_id: str
    candidate_id: str
    tool_symbol: str
    phase: str
    t_s: tuple
    q: tuple
    access: str = 'direct'

    @property
    def start(self):
        return self.t_s[0]

    @property
    def end(self):
        return self.t_s[-1]

    def state(self, seconds):
        from kinematics import np

        return tuple(float(np.interp(seconds, self.t_s, values)) for values in zip(*self.q))

    def suffix(self, seconds):
        if seconds <= self.start:
            return self
        if seconds >= self.end:
            return None
        indices = [i for i, t in enumerate(self.t_s) if t > seconds]
        return replace(self, t_s=(seconds, *(self.t_s[i] for i in indices)),
                       q=(self.state(seconds), *(self.q[i] for i in indices)))

    def at(self, seconds):
        return replace(self, t_s=tuple(seconds + (t - self.start) for t in self.t_s))


def shift_vector(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or not all(type(x) in (int, float) and isfinite(x) and abs(x) <= .15 for x in value)):
        raise ValueError('车身偏移量必须为三个绝对值不超过 0.15 m 的有限数值。')
    return tuple(map(float, value))


def sample_times(start, stop, *, step=SAMPLE_S, extra=()):
    if not isfinite(start) or not isfinite(stop) or start > stop:
        raise ValueError('回放时间范围无效。')
    count = int(ceil((stop - start) / step))
    if count > 5000:
        raise ValueError('请分段检查超过 250 秒的回放。')
    return sorted({start, stop, *(start + step * i for i in range(1, count) if start + step * i < stop),
                   *(t for t in extra if start <= t <= stop)})


class RuntimeReplay:
    """Monitor the verified time plan using source CAD, independent of display meshes."""

    def __init__(self, station, summary, full_trajectories, *, geometry=None):
        if (summary.get('action') != 'plan' or not summary.get('replay_ready')
                or summary.get('scene_id') != station.scene_id):
            raise ValueError('当前工站需要完整的已核验规划才能回放。')
        self.run_id = summary['run_id']
        self.scene_id = station.scene_id
        self.mode = summary['mode']
        self.park = {rid: tuple(record['q']) for rid, record in station.parks.items()}
        self.config = station.config
        self.geometry = geometry
        self.vehicle_shift_m = ORIGIN
        self.start, self.end = 0., float(summary['makespan_s'])
        self.initial = dict(self.park)
        self.initial_tools = dict.fromkeys(self.park)
        self.previously_finished = set()
        self.clips = {rid: [] for rid in self.park}
        assignments = {row['seam_id']: row for row in summary['assignments']}
        if len(full_trajectories) != len(assignments) or set(assignments) != {t['seam_id'] for t in full_trajectories}:
            raise ValueError('回放缺少完整轨迹。')
        for trajectory in full_trajectories:
            sid, rid = trajectory['seam_id'], trajectory['robot_id']
            row = assignments[sid]
            cid = trajectory['candidate_id']
            if row['status'] != 'certified' or (row['robot_id'], row['candidate_id']) != (rid, cid):
                raise ValueError(f'{sid} 的归属和轨迹证据不一致。')
            cursor = float(row['start_s'])
            if tuple(phase['name'] for phase in trajectory['phases']) != PHASES:
                raise ValueError(f'{sid} 缺少进场、涂胶或退出阶段。')
            for phase in trajectory['phases']:
                samples = phase['samples']
                times = tuple(cursor + float(s['phase_time_s']) for s in samples)
                q = tuple(tuple(map(float, s['q'])) for s in samples)
                if (not times or times[0] != cursor or any(not isfinite(t) for t in times)
                        or any(a >= b for a, b in zip(times, times[1:]))
                        or any(len(s) != 7 or not all(isfinite(x) for x in s) for s in q)):
                    raise ValueError(f'{sid} 包含无效轨迹采样。')
                self.clips[rid].append(Clip(rid, sid, cid, trajectory['tool_symbol'], phase['name'], times, q,
                                            trajectory.get('access', 'direct')))
                cursor = times[-1]
            if cursor > row['end_s'] + 1e-8 or row['end_s'] > self.end + 1e-8:
                raise ValueError(f'{sid} 的轨迹时间超出调度范围。')
        for rid, track in self.clips.items():
            track.sort(key=lambda c: (c.start, PHASES.index(c.phase)))
            previous, last_q = self.start, self.park[rid]
            for clip in track:
                if clip.start < previous - 1e-8 or any(abs(a - b) > 1e-7 for a, b in zip(clip.q[0], last_q)):
                    raise ValueError(f'{rid} 的轨迹时间或关节状态不连续。')
                previous, last_q = clip.end, clip.q[-1]
            if any(abs(a - b) > 1e-7 for a, b in zip(last_q, self.park[rid])):
                raise ValueError(f'{rid} 的规划未返回固定停驻位。')

    def timeline(self):
        return {'run_id': self.run_id, 'scene_id': self.scene_id, 'start_s': self.start, 'planned_end_s': self.end,
                'stop_q': {r: list(q) for r, q in self.initial.items()}, 'vehicle_shift_m': list(self.vehicle_shift_m),
                'finished_seam_ids': sorted(self.previously_finished),
                'clips': {r: [vars(c) for c in cs] for r, cs in self.clips.items()}}

    def with_recovery(self, result):
        """Create the monitor context for a checked suffix at the exact stopped state."""
        if (result.get('status') != 'RECOVERED' or result.get('run_id') != self.run_id
                or result.get('scene_id') != self.scene_id):
            raise ValueError('续行轨迹缺少本批恢复证据。')
        seconds = result['start_s']
        initial = {r: tuple(q) for r, q in result['stop_q'].items()}
        stopped = self.state(seconds)
        if (initial != {r: s[0] for r, s in stopped.items()}
                or sorted(result['finished_seam_ids']) != self.finished(seconds)):
            raise ValueError('续行轨迹与原停驻快照或已完成工序不一致。')
        resume = copy(self)
        resume.start = seconds
        resume.end = result['planned_end_s']
        resume.initial = initial
        resume.initial_tools = {r: s[1] for r, s in stopped.items()}
        resume.previously_finished = set(result['finished_seam_ids'])
        resume.vehicle_shift_m = shift_vector(result['vehicle_shift_m'])
        resume.clips = {r: [Clip(**{**c, 't_s': tuple(c['t_s']), 'q': tuple(tuple(q) for q in c['q'])})
                            for c in cs] for r, cs in result['clips'].items()}
        return resume

    @lru_cache(maxsize=24)
    def arm(self, robot, tool, shift=ORIGIN):
        from kinematics import load_arm, np
        from source_contract import configure_arm

        arm = configure_arm(load_arm(robot, tool), robot)
        if shift == ORIGIN:
            return arm
        base = arm.base_zero.copy()
        base[:3, 3] -= np.asarray(shift)
        return replace(arm, base_zero=base)

    def source_geometry(self):
        if self.geometry is None:
            from lazy_geometry import LazyStationGeometry

            self.geometry = LazyStationGeometry.load()
        return self.geometry

    @lru_cache(maxsize=2048)
    def pose(self, robot, tool, q, shift=ORIGIN):
        return self.source_geometry().pose(self.arm(robot, tool, shift), q)

    @lru_cache(maxsize=4096)
    def vehicle_clearance(self, robot, tool, q, shift):
        return self.source_geometry().clearance(self.pose(robot, tool, q, shift), parked=(), self_check=False)

    @lru_cache(maxsize=4096)
    def own_clearance(self, robot, tool, q):
        return self.source_geometry().self_clearance(self.pose(robot, tool, q), cap_m=.002)

    @lru_cache(maxsize=4096)
    def robot_clearance(self, a, ta, qa, b, tb, qb):
        return self.source_geometry().pair_clearance(self.pose(a, ta, qa), self.pose(b, tb, qb))

    def state(self, seconds, track=None, initial=None, initial_tools=None):
        tracks = self.clips if track is None else track
        start = self.initial if initial is None else initial
        tools = self.initial_tools if initial_tools is None else initial_tools
        state = {}
        for rid, clips in tracks.items():
            q, tool, phase, seam = start[rid], tools[rid], 'park' if start[rid] == self.park[rid] else 'hold', None
            for clip in clips:
                if seconds < clip.start:
                    break
                if seconds < clip.end:
                    q, tool, phase, seam = clip.state(seconds), clip.tool_symbol, clip.phase, clip.seam_id
                    break
                q, tool, phase = clip.q[-1], clip.tool_symbol, 'park' if clip.q[-1] == self.park[rid] else 'hold'
            state[rid] = (q, tool, phase, seam)
        return state

    def clearance(self, states, shift):
        checks = []
        for rid, (q, tool, _, _) in states.items():
            car = self.vehicle_clearance(rid, tool, q, shift)
            own = self.own_clearance(rid, tool, q)
            checks.extend((('vehicle', (rid,), car, WARNING_M), ('self', (rid,), own, SELF_M)))
        for a, b in combinations(states, 2):
            qa, ta, *_ = states[a]
            qb, tb, *_ = states[b]
            checks.append(('robot_pair', (a, b), self.robot_clearance(a, ta, qa, b, tb, qb), WARNING_M))
        violated = [row for row in checks if row[2].distance_m < row[3]]
        record = min(violated or [row for row in checks if row[0] != 'self'],
                     key=lambda row: (not row[2].intersecting, row[2].distance_m - row[3]))
        kind, robots, result, threshold = record
        return {'kind': kind, 'robot_ids': list(robots), 'pair': list(result.pair) if result.pair else None,
                'minimum_clearance_m': result.distance_m, 'warning_threshold_m': threshold,
                'contact_at_sample': result.intersecting, 'distance_is_lower_bound': result.capped,
                'violation': result.distance_m < threshold}

    def finished(self, seconds):
        return sorted(self.previously_finished | {c.seam_id for cs in self.clips.values() for c in cs
                                                   if c.phase == 'dispense' and c.end <= seconds})

    def check(self, from_s, to_s, *, vehicle_shift_m=None, shift_start_s=None, progress=lambda _: None):
        shift = self.vehicle_shift_m if vehicle_shift_m is None else shift_vector(vehicle_shift_m)
        if (not all(type(t) in (int, float) and isfinite(t) for t in (from_s, to_s))
                or not self.start <= from_s <= to_s <= self.end + 1e-9
                or (shift_start_s is not None and (type(shift_start_s) not in (int, float) or not isfinite(shift_start_s)))):
            raise ValueError('回放检查必须位于本批有效时间范围内。')
        boundaries = [t for clips in self.clips.values() for c in clips for t in c.t_s]
        if shift_start_s is not None:
            boundaries.append(shift_start_s)
        times = sample_times(from_s, min(to_s, self.end), extra=boundaries)
        last_safe = from_s
        weakest = None
        for i, t in enumerate(times):
            if i % 40 == 0:
                progress({'stage': 'runtime_clearance', 'completed': i, 'total': len(times), 'time_s': t,
                          'message': '正在检查车身和机械臂的实际几何距离'})
            actual_shift = shift if shift_start_s is None or t >= shift_start_s else self.vehicle_shift_m
            state = self.state(t)
            observation = self.clearance(state, actual_shift)
            if weakest is None or (observation['minimum_clearance_m'] - observation['warning_threshold_m'] <
                                  weakest['minimum_clearance_m'] - weakest['warning_threshold_m']):
                weakest = observation
            if observation['violation']:
                stop = self.state(last_safe)
                warning = {**observation, 'run_id': self.run_id, 'scene_id': self.scene_id, 'time_s': t,
                           'last_safe_s': last_safe, 'stop_q': {r: list(s[0]) for r, s in stop.items()},
                           'warning_q': {r: list(s[0]) for r, s in state.items()},
                           'stopped_below_warning': i == 0, 'vehicle_shift_m': list(actual_shift),
                           'finished_seam_ids': self.finished(last_safe)}
                return {'status': 'WARNING', 'checked_to_s': last_safe, 'sample_step_s': SAMPLE_S,
                        'samples_checked': i + 1, 'vehicle_shift_m': list(actual_shift), 'warning': warning}
            last_safe = t
        return {'status': 'CLEAR', 'checked_to_s': last_safe, 'sample_step_s': SAMPLE_S,
                'samples_checked': len(times), 'vehicle_shift_m': list(actual_shift),
                'minimum_observation': weakest, 'warning': None}

    def _certified_process_shift(self, shift):
        return shift == ORIGIN or (self.mode == 'robust' and shift in ((0., -.001, 0.), (0., .001, 0.)))

    def _serial_suffix(self, suffix, order, seconds, initial, initial_tools, shift, *, reroute=False):
        from kinematics import np
        from planning import connect, edge_samples, stamp

        cursor = seconds
        proposed = {r: [] for r in initial}
        held = {r: (q, initial_tools[r], 'hold', None) for r, q in initial.items()}
        rerouted = 0
        for robot in order:
            for clip in suffix[robot]:
                if reroute:
                    def safe(q):
                        states = {**held, robot: (tuple(q), clip.tool_symbol, clip.phase, clip.seam_id)}
                        return not self.clearance(states, shift)['violation']

                    if not all(safe(q) for a, b in zip(clip.q, clip.q[1:]) for q in edge_samples(a, b)):
                        if clip.phase not in ('approach', 'exit') or clip.access != 'direct':
                            return None
                        arm = self.arm(robot, clip.tool_symbol)
                        bounds = np.vstack((arm.rail_bounds, arm.limits_rad))
                        first, last = np.asarray(clip.q[0]), np.asarray(clip.q[-1])
                        if np.any(first < bounds[:, 0] - 1e-8) or np.any(last < bounds[:, 0] - 1e-8):
                            return None
                        if np.any(first > bounds[:, 1] + 1e-8) or np.any(last > bounds[:, 1] + 1e-8):
                            return None
                        path = connect(first, last, safe, bounds, seed=41 + rerouted, attempts=75)
                        if path is None:
                            return None
                        times, configs = stamp(arm, path, self.config, dispensing=False)
                        clip = replace(clip, t_s=tuple(map(float, times)),
                                       q=tuple(tuple(map(float, q)) for q in configs))
                        rerouted += 1
                proposed[robot].append(clip.at(cursor))
                cursor = proposed[robot][-1].end
                held[robot] = (clip.q[-1], clip.tool_symbol, 'hold', None)
        return proposed, cursor, rerouted

    def _check_suffix(self, start, end, clips, initial, initial_tools, shift, progress):
        boundaries = [k for cs in clips.values() for c in cs for k in c.t_s]
        checked = 0
        lo = start
        while True:
            hi = min(end, lo + 60.)
            for t in sample_times(lo, hi, extra=boundaries):
                checked += 1
                if checked % 40 == 0:
                    progress({'stage': 'runtime_replan', 'time_s': t, 'samples_checked': checked,
                              'message': f'已复核 {checked} 个续行构型'})
                if self.clearance(self.state(t, clips, initial, initial_tools), shift)['violation']:
                    return False, checked
            if hi >= end:
                return True, checked
            lo = hi

    def recover(self, warning, *, vehicle_shift_m=None, progress=lambda _: None):
        """Search time-separated continuations without rewinding or repeating glue work."""
        if warning.get('run_id') != self.run_id or warning.get('scene_id') != self.scene_id:
            raise ValueError('警戒记录与当前回放批次不一致。')
        seconds = warning['last_safe_s']
        stop = self.state(seconds)
        if any(warning['stop_q'].get(r) != list(s[0]) for r, s in stop.items()):
            raise ValueError('警戒快照与已核验轨迹不一致。')
        shift = shift_vector(warning['vehicle_shift_m'] if vehicle_shift_m is None else vehicle_shift_m)
        finished = self.finished(seconds)
        result = {'run_id': self.run_id, 'scene_id': self.scene_id,
                  'finished_seam_ids': finished, 'stop_q': {r: list(s[0]) for r, s in stop.items()},
                  'start_s': seconds, 'vehicle_shift_m': list(shift), 'rollback': False}
        if self.clearance(stop, shift)['violation']:
            return {**result, 'status': 'BLOCKED', 'reason_code': 'STOP_STATE_BELOW_WARNING',
                    'message': '当前停驻构型仍在警戒区内。需要先清除障碍或复核现场。'}
        suffix = {r: [tail for c in clips if (tail := c.suffix(seconds)) is not None] for r, clips in self.clips.items()}
        if any(c.phase == 'dispense' for clips in suffix.values() for c in clips) and not self._certified_process_shift(shift):
            return {**result, 'status': 'BLOCKED', 'reason_code': 'PROCESS_FRAME_REQUIRES_RECERTIFICATION',
                    'message': '车身偏移超出原涂胶位姿核验证据，需恢复或重新标定车身坐标。'}
        original = {r: tuple(s[0]) for r, s in stop.items()}
        initial_tools = {r: s[1] for r, s in stop.items()}
        pending = tuple(r for r, cs in suffix.items() if cs)
        orders = list(permutations(pending))
        for reroute in (False, True):
            for order in (orders[:4] if reroute else orders):
                progress({'stage': 'runtime_replan', 'robot_ids': list(order), 'time_s': seconds,
                          'search_method': 'rrt_connect' if reroute else 'time_separation',
                          'message': '正在搜索并复核警戒后的续行方案'})
                candidate = self._serial_suffix(suffix, order, seconds, original, initial_tools, shift, reroute=reroute)
                if candidate is None:
                    continue
                proposed, cursor, rerouted = candidate
                clear, checked = self._check_suffix(seconds, cursor, proposed, original, initial_tools, shift, progress)
                if clear:
                    return {**result, 'status': 'RECOVERED',
                            'method': 'rrt_connect_gun_off_then_serialised_suffix' if rerouted else 'serialised_exact_stop_suffix',
                            'rerouted_air_clips': rerouted, 'planned_end_s': cursor, 'samples_checked': checked,
                            'sample_step_s': SAMPLE_S, 'clips': {r: [vars(c) for c in cs] for r, cs in proposed.items()},
                            'robot_order': list(order)}
        return {**result, 'status': 'BLOCKED', 'reason_code': 'NO_CHECKED_SUFFIX_ORDER',
                'message': '从停驻快照开始的各个错时顺序均未通过间隙检查。'}
