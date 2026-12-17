"""Bind dynamic playback and recovery to one saved ABB validation batch."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from uuid import uuid4


MAX_CHECK_INTERVAL_S = 4.0
CHECK_CURSOR_TOLERANCE_S = 1e-7


class ReplaySession:
    def __init__(self, station, read, save):
        self.station = station
        self.read = read
        self.save = save
        self.context = None
        self.events = []
        self.warning = None
        self.cache_hits = 0

    def _record(self, event, **details):
        self.events.append({'schema_version': 2, 'event_scope': 'geometry_verification',
                            'sequence': len(self.events) + 1, 'event': event,
                            'playback_id': self.playback_id, 'run_id': self.run_id, **details})
        path = self.station.results_dir / 'replay_runs' / self.run_id / (self.journal_id + '.json')
        self.save(path, {'allocation_run_id': self.allocation_id, 'events': self.events})

    def _payload(self, asset):
        return {**asset, 'playback_id': self.playback_id, 'run_id': self.run_id,
                'allocation_run_id': self.allocation_id,
                'vehicle_shift_m': list(self.context.vehicle_shift_m), 'start_s': self.context.start}

    def _reset_clearance_cache(self):
        timeline = self.context.timeline()
        timeline.pop('run_id', None)
        timeline['initial_tools'] = self.context.initial_tools
        signature = sha256(json.dumps(timeline, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())
        code_station = Path(__file__).resolve().parents[2]/'realistic_station_20261104'
        for path in (Path(__file__), Path(__file__).with_name('recovery.py'),
                     Path(__file__).with_name('lazy_geometry.py'), code_station / 'geometry.py',
                     code_station / 'kinematics.py'):
            if path.is_file():
                signature.update(path.read_bytes())
        self.clearance_signature = signature.hexdigest()
        self.cache_hits = 0

    def _check_interval(self, start, stop, shift, onset, progress):
        cacheable = (self.station is not None and hasattr(self, 'clearance_signature') and shift is None
                     and onset is None and self.context.vehicle_shift_m == (0., 0., 0.))
        cache = None
        if cacheable:
            key = sha256(json.dumps([start, stop], separators=(',', ':')).encode()).hexdigest()
            # Full hashes remain in the validated record. Short directory/file
            # components also work inside a deeply nested portable Windows path.
            cache = self.station.results_dir / 'checked_intervals' / self.clearance_signature[:20] / (key[:20] + '.json')
            if cache.is_file():
                try:
                    entry = self.read(cache)
                    result = entry['result']
                    digest = sha256(json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
                    if (entry['signature'] == self.clearance_signature and entry['interval'] == [start, stop]
                            and entry['sha256'] == digest and result['status'] == 'CLEAR' and result['warning'] is None
                            and result['checked_to_s'] == min(stop, self.context.end)
                            and result['vehicle_shift_m'] == [0., 0., 0.]):
                        self.cache_hits += 1
                        return {**result, 'check_source': 'saved_identical_geometry_interval'}
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        if getattr(self.context, 'geometry', None) is None and hasattr(self.station, 'ensure_planner'):
            self.context.geometry = self.station.ensure_planner().geometry
        result = self.context.check(start, stop, vehicle_shift_m=shift, shift_start_s=onset, progress=progress)
        if cache is not None and result['status'] == 'CLEAR':
            digest = sha256(json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
            self.save(cache, {'signature': self.clearance_signature, 'interval': [start, stop],
                              'sha256': digest, 'result': result})
        return {**result, 'check_source': 'fresh_geometry_samples'}

    def start(self, request):
        from dynamic_playback import build_playback
        from recovery import RuntimeReplay

        run_id = request.get('run_id')
        if not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None:
            raise ValueError('轨迹核验批次编号无效。')
        path = self.station.results_dir / 'runs' / (run_id + '.json')
        if not path.is_file():
            raise ValueError('找不到该轨迹核验批次。')
        content = self.read(path)
        summary = content['summary']
        if summary.get('run_id') != run_id or not summary.get('replay_ready') or not summary.get('allocation_run_id'):
            raise ValueError('本批胶路须全部核验并具备并行时序证据后才能播放。')
        _, allocated = self.station.allocation_for_plan(summary['allocation_run_id'],
            [r['seam_id'] for r in summary['assignments']], summary['mode'], summary['algorithm_id'],
            summary.get('window_only', False))
        if any(row['robot_id'] != allocated[row['seam_id']]['robot_id'] for row in summary['assignments']):
            raise ValueError('回放轨迹与原分配批次的机器人归属不一致。')
        asset = build_playback(self.station, content)
        geometry = self.context.geometry if self.context is not None else None
        if geometry is None and self.station.planner is not None:
            geometry = self.station.planner.geometry
        self.context = RuntimeReplay(self.station, summary, content['full_trajectories'], geometry=geometry)
        self.run_id, self.allocation_id = run_id, summary['allocation_run_id']
        self.playback_id = self.journal_id = uuid4().hex
        self.checked_to = self.context.start
        self.events = []
        self.warning = None
        self._reset_clearance_cache()
        self._record('PLAYBACK_READY', start_s=self.context.start, planned_end_s=self.context.end,
                     requested_seams=len(summary['assignments']))
        return self._payload(asset)

    def _assert_active(self, request):
        if self.context is None or request.get('playback_id') != self.playback_id:
            raise ValueError('该回放已结束或失效，请重新播放本次方案。')

    def monitor(self, request, progress):
        from recovery import shift_vector

        self._assert_active(request)
        if self.warning is not None:
            raise ValueError('存在未处理的净距警戒，请复核重规划或返回规划。')
        start, stop = request.get('from_s'), request.get('to_s')
        onset = request.get('shift_start_s')
        if (not all(type(t) in (int, float) and isfinite(t) for t in (start, stop))
                or start > stop or abs(start - self.checked_to) > CHECK_CURSOR_TOLERANCE_S
                or stop - self.checked_to > MAX_CHECK_INTERVAL_S + CHECK_CURSOR_TOLERANCE_S
                or (onset is not None and (type(onset) not in (int, float) or not start <= onset <= stop))):
            raise ValueError('净距核验区间必须连续且单次不超过 4 秒。')
        # Seeking only changes the display. A new offset cannot rewrite checked history.
        start = self.checked_to
        stop = max(start, stop)
        if onset is not None:
            onset = max(start, onset)
        shift = request.get('vehicle_shift_m')
        shift = None if shift is None else shift_vector(shift)
        result = self._check_interval(start, stop, shift, onset, progress)
        old_shift = self.context.vehicle_shift_m
        self.context.vehicle_shift_m = shift_vector(result['vehicle_shift_m'])
        self.checked_to = result['checked_to_s']
        if self.context.vehicle_shift_m != old_shift:
            self._record('MODELED_VEHICLE_OFFSET', time_s=onset if onset is not None else start,
                         vehicle_shift_m=list(self.context.vehicle_shift_m))
        if result['warning']:
            self.warning = {**result['warning'], 'warning_id': uuid4().hex}
            result['warning'] = self.warning
            self._record('CLEARANCE_WARNING', warning=self.warning)
        elif self.checked_to >= self.context.end - 1e-7 and not any(
                event['event'] == 'GEOMETRY_CHECK_COMPLETE' and event['playback_id'] == self.playback_id
                for event in self.events):
            self._record('GEOMETRY_CHECK_COMPLETE', time_s=self.context.end,
                         finished_seam_ids=self.context.finished(self.context.end), reused_intervals=self.cache_hits)
        return {**result, 'playback_id': self.playback_id, 'run_id': self.run_id}

    def replan(self, request, progress):
        from dynamic_playback import build_recovery_playback

        self._assert_active(request)
        if self.warning is None or request.get('warning_id') != self.warning['warning_id']:
            raise ValueError('请引用本次净距警戒记录。')
        warning_id = self.warning['warning_id']
        self._record('REPLAN_REQUESTED', warning_id=warning_id, requested_shift_m=request.get('vehicle_shift_m'))
        recovered = self.context.recover(self.warning, vehicle_shift_m=request.get('vehicle_shift_m'), progress=progress)
        result = {k: v for k, v in recovered.items() if k != 'clips'}
        if recovered['status'] != 'RECOVERED':
            self._record('REPLAN_BLOCKED', warning_id=warning_id, result=result)
            return result
        next_context = self.context.with_recovery(recovered)
        finished = next_context.end <= next_context.start + 1e-9
        asset = None if finished else build_recovery_playback(self.station, self.context, recovered)
        self._record('REPLAN_VERIFIED', warning_id=warning_id, result=result)
        receipt = self.station.results_dir / 'replay_runs' / self.run_id / (warning_id + '.recovery.json')
        self.save(receipt, recovered)
        self.context = next_context
        self._reset_clearance_cache()
        self.checked_to = next_context.start
        self.warning = None
        self.playback_id = uuid4().hex
        if finished:
            self._record('GEOMETRY_CHECK_COMPLETE', warning_id=warning_id, time_s=next_context.end,
                         finished_seam_ids=next_context.finished(next_context.end))
            return {**result, 'status': 'COMPLETED'}
        self._record('RECOVERY_READY', warning_id=warning_id, time_s=next_context.start,
                     planned_end_s=next_context.end, finished_seam_ids=next_context.finished(next_context.start))
        return {**result, 'playback': self._payload(asset)}
