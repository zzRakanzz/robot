"""Export checked recovery branches and the desktop intervals actually viewed."""

from math import dist, isfinite
import re


SPACING_M = .005
PATH_FIELDS = ['run_id', 'process_reference', 'playback_id', 'parent_playback_id', 'warning_id', 'robot_id', 'seam_id',
               'candidate_id', 'phase', 'replay_time_s', 'tool_symbol', 'e1_m',
               *(f'a{i}_rad' for i in range(1, 7)), *(f'process_tcp_{k}_m' for k in 'xyz'),
               *(f'physical_outlet_{k}_m' for k in 'xyz'), *(f'spray_axis_{k}' for k in 'xyz'),
               'planned_dispense_state', 'state_source', 'real_gun_io_observed']


def phase_events(clip):
    if clip.phase == 'dispense':
        return [('DISPENSE_ON', clip.start, True), ('DISPENSE_START', clip.start, True),
                ('DISPENSE_END', clip.end, True), ('DISPENSE_OFF', clip.end, False)]
    events = [('AIR_MOVE_START', clip.start, False), ('AIR_MOVE_END', clip.end, False)]
    if clip.phase == 'exit':
        events.append(('TASK_COMPLETE', clip.end, False))
    return events


def _row(context, robot, clip, time, common, *, q=None, tool=None, phase=None):
    if clip is not None:
        q, tool, phase = clip.state(time), clip.tool_symbol, clip.phase
    arm = context.arm(robot, tool)
    point, axis, outlet = arm.process_point(q)
    return {**common, 'robot_id': robot, 'seam_id': clip.seam_id if clip else None,
            'candidate_id': clip.candidate_id if clip else None, 'phase': phase,
            'replay_time_s': time, 'tool_symbol': tool, 'e1_m': q[0],
            **dict(zip((f'a{i}_rad' for i in range(1, 7)), q[1:])),
            **dict(zip((f'process_tcp_{k}_m' for k in 'xyz'), point.tolist())),
            **dict(zip((f'physical_outlet_{k}_m' for k in 'xyz'), outlet.tolist())),
            **dict(zip((f'spray_axis_{k}' for k in 'xyz'), axis.tolist())),
            'planned_dispense_state': phase == 'dispense', 'real_gun_io_observed': False}


def branch_contexts(station, content, directory, read):
    from recovery import RuntimeReplay

    contexts, metadata, journals, recoveries = {}, {}, [], []
    for path in sorted(directory.glob('*.json')):
        if re.fullmatch('[0-9a-f]{32}', path.stem) is None:
            continue
        journal = read(path)
        events = journal['events']
        for event in events:
            journals.append({**event, 'journal_id': path.stem, 'allocation_run_id': journal['allocation_run_id']})
            playback = event['playback_id']
            if event['event'] == 'PLAYBACK_READY':
                contexts[playback] = RuntimeReplay(station, content['summary'], content['full_trajectories'])
                metadata[playback] = {'run_id': content['summary']['run_id'],
                                      'process_reference': content['summary'].get('process_reference', 'pvc_surface'), 'playback_id': playback,
                                      'parent_playback_id': None, 'warning_id': None}
            elif event['event'] == 'RECOVERY_READY':
                warning_id = event['warning_id']
                source = next(e for e in events if e['event'] == 'REPLAN_VERIFIED' and e['warning_id'] == warning_id)
                parent = source['playback_id']
                receipt = read(directory / (warning_id + '.recovery.json'))
                contexts[playback] = contexts[parent].with_recovery(receipt)
                metadata[playback] = {'run_id': content['summary']['run_id'],
                                      'process_reference': content['summary'].get('process_reference', 'pvc_surface'), 'playback_id': playback,
                                      'parent_playback_id': parent, 'warning_id': warning_id}
                recoveries.append({**metadata[playback], 'checked_recovery': receipt})
    return contexts, metadata, journals, recoveries


def viewed_intervals(observations, contexts):
    active, intervals = {}, []
    for event in observations:
        playback, time = event['playback_id'], event['replay_time_s']
        if playback not in contexts or not isfinite(time):
            raise ValueError('桌面回放记录引用了缺少轨迹的分支。')
        context = contexts[playback]
        if not context.start - 1e-7 <= time <= context.end + 1e-7:
            raise ValueError('桌面回放时刻超出分支范围。')
        code = event['event']
        if code in ('PLAYBACK_START', 'PLAYBACK_RESUME'):
            if playback in active:
                raise ValueError('桌面回放有重叠的播放区间。')
            active[playback] = event
        elif code in ('PLAYBACK_PAUSE', 'PLAYBACK_STOP', 'PLAYBACK_END'):
            first = active.pop(playback, None)
            if first is not None:
                if time < first['replay_time_s'] - 1e-7:
                    raise ValueError('播放区间内的回放时间倒退。')
                intervals.append({'interval_id': len(intervals) + 1, 'playback_id': playback,
                                  'start_s': first['replay_time_s'], 'end_s': time,
                                  'start_observation_sequence': first['sequence'],
                                  'end_observation_sequence': event['sequence'],
                                  '_start_order': first.get('_observation_order', first['sequence']),
                                  'start_timestamp': first['timestamp'], 'end_timestamp': event['timestamp'],
                                  'end_reason': event.get('reason', code),
                                  'state_source': 'reconstructed_desktop_replay_interval'})
        elif code == 'PLAYBACK_SEEK' and playback in active:
            raise ValueError('拖动进度条时须先结束当前播放区间。')
    return intervals


def _point(row):
    return tuple(row[f'process_tcp_{axis}_m'] for axis in 'xyz')


def _sample_piece(context, robot, clip, start, end, common):
    """Adaptively trace FK, then reuse the project's 5 mm polyline-arc rule."""
    held = context.state((start + end) / 2)[robot]

    def sample(time):
        return _row(context, robot, clip, time, common, q=held[0], tool=held[1], phase=held[2])

    first, last = sample(start), sample(end)
    if clip is None or end <= start:
        return [(first, 0., 'interval_start'), (last, 0., 'interval_end')]
    dense = [first]

    def split(a, b, depth=0):
        mid = sample((a['replay_time_s'] + b['replay_time_s']) / 2)
        pa, pb, pm = _point(a), _point(b), _point(mid)
        chord_mid = tuple((x + y) / 2 for x, y in zip(pa, pb))
        rotation = max(abs(a[f'a{i}_rad'] - b[f'a{i}_rad']) for i in range(1, 7))
        if dist(pa, pb) > .0025 or dist(pm, chord_mid) > .00005 or rotation > .02:
            if depth >= 18:
                raise ValueError('回放轨迹弧长细分未收敛。')
            split(a, mid, depth + 1)
            split(mid, b, depth + 1)
        else:
            dense.append(b)

    times = [start, *(t for t in clip.t_s if start < t < end), end]
    for a, b in zip(times, times[1:]):
        split(sample(a), sample(b))
    output = [(first, 0., 'interval_start')]
    arc, station = 0., SPACING_M
    for a, b in zip(dense, dense[1:]):
        length = dist(_point(a), _point(b))
        while length > 0. and station <= arc + length + 1e-12:
            alpha = min(1., max(0., (station - arc) / length))
            time = a['replay_time_s'] + alpha * (b['replay_time_s'] - a['replay_time_s'])
            output.append((sample(time), station, 'replay_fk_polyline_arc_5mm'))
            station += SPACING_M
        arc += length
        previous = output[-1][0]
        turned = max(abs(previous[f'a{i}_rad'] - b[f'a{i}_rad']) for i in range(1, 7))
        if turned >= .02 or b['replay_time_s'] - previous['replay_time_s'] >= .25:
            output.append((b, arc, 'rotation_or_time_fallback'))
    output.append((last, arc, 'interval_end'))
    return output


def export_replay(station, content, read, encoded, csv_text):
    run_id = content['summary']['run_id']
    directory = station.results_dir / 'replay_runs' / run_id
    if not directory.is_dir():
        return {}
    contexts, metadata, journals, recoveries = branch_contexts(station, content, directory, read)
    files = {}
    if journals:
        # Versions before 1.0.7 used PLAYBACK_END for completed lookahead checks.
        for event in journals:
            if event['event'] == 'PLAYBACK_END' and event.get('schema_version', 1) < 2:
                event['original_event'] = 'PLAYBACK_END'
                event['event'] = 'GEOMETRY_CHECK_COMPLETE'
            event['state_source'] = 'offline_geometry_verification'
        files['playback_events.jsonl'] = ''.join(encoded(event) + '\n' for event in journals)
    if recoveries:
        files['recovery_trajectories.json'] = encoded({'schema_version': 1, 'branches': recoveries,
                                                     'scope': 'checked_recovery_plan'})
        rows, planned_events = [], []
        for branch in recoveries:
            context = contexts[branch['playback_id']]
            common = {**metadata[branch['playback_id']], 'state_source': 'checked_recovery_plan'}
            for robot, clips in context.clips.items():
                for clip in clips:
                    rows.extend(_row(context, robot, clip, time, common) for time in clip.t_s)
                    for code, time, gun in phase_events(clip):
                        planned_events.append({**_row(context, robot, clip, time, common), 'event_code': code,
                                               'planned_gun_on': gun})
        files['recovery_trajectory_keyframes.csv'] = csv_text(PATH_FIELDS, rows)
        for robot in station.robots:
            files[f'recovery_trajectory_{robot}.csv'] = csv_text(PATH_FIELDS, (r for r in rows if r['robot_id'] == robot))
        files['recovery_trajectory_events.csv'] = csv_text(
            ['event_code', *PATH_FIELDS, 'planned_gun_on'], planned_events)
    files['replay_export_manifest.json'] = encoded({
        'schema_version': 1, 'run_id': run_id,
        'original_plan': 'trajectory_keyframes.csv',
        'recovery_plan': 'recovery_trajectories.json' if recoveries else None,
        'recovered_branch_count': len(recoveries),
        'observed_interval_paths': None, 'real_robot_or_gun_telemetry': False,
        'geometry_event_source': 'playback_events.jsonl',
    })
    observations = []
    for path in sorted(directory.glob('*.desktop.jsonl')):
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                import json
                event = json.loads(line)
                if event.get('run_id') != run_id or event.get('state_source') != 'desktop_replay':
                    raise ValueError('桌面回放日志的批次或来源无效。')
                observations.append(event)
    if not observations:
        return files
    observations.sort(key=lambda event: (event['timestamp'], event['sequence']))
    files['desktop_replay_observations.jsonl'] = ''.join(encoded(event) + '\n' for event in observations)
    event_rows = []
    for observation_order, event in enumerate(observations, 1):
        event['_observation_order'] = observation_order
        playback, time = event['playback_id'], event['replay_time_s']
        context = contexts[playback]
        for robot, state in context.state(time).items():
            q, tool, phase, seam = state
            clip = next((c for c in context.clips[robot] if c.seam_id == seam and c.start <= time < c.end), None)
            common = {**metadata[playback], 'state_source': 'desktop_observation_reconstructed_FK'}
            row = _row(context, robot, clip, time, common, q=q, tool=tool, phase=phase)
            enabled = event['event'] in ('PLAYBACK_START', 'PLAYBACK_RESUME') and phase == 'dispense'
            event_rows.append({**row, 'observation_sequence': event['sequence'], 'timestamp': event['timestamp'],
                               'event_code': event['event'], 'reason': event.get('reason'),
                               'from_replay_time_s': event.get('from_replay_time_s'),
                               'simulated_gun_on': enabled, 'is_welding': enabled,
                               '_order': (observation_order, 0, 0.)})
    intervals = viewed_intervals(observations, contexts)
    files['replay_execution_intervals.csv'] = csv_text(
        ['interval_id', 'playback_id', 'start_s', 'end_s', 'start_observation_sequence', 'end_observation_sequence',
         'start_timestamp', 'end_timestamp', 'end_reason', 'state_source'], intervals)
    samples = []
    for interval in intervals:
        playback = interval['playback_id']
        context = contexts[playback]
        start, end = interval['start_s'], interval['end_s']
        common = {**metadata[playback], 'interval_id': interval['interval_id'],
                  'state_source': 'reconstructed_desktop_replay_interval'}
        for robot, clips in context.clips.items():
            boundaries = sorted({start, end, *(t for clip in clips for t in (clip.start, clip.end) if start < t < end)})
            pieces = list(zip(boundaries, boundaries[1:])) or [(start, end)]
            for lo, hi in pieces:
                clip = next((c for c in clips if c.start <= (lo + hi) / 2 < c.end), None)
                for row, arc, reason in _sample_piece(context, robot, clip, lo, hi, common):
                    samples.append({**row, 'piece_arc_m': arc, 'sampling_reason': reason})
            for clip in clips:
                for code, time, gun in phase_events(clip):
                    if not start <= time <= end:
                        continue
                    event_rows.append({**_row(context, robot, clip, time, common), 'event_code': code,
                                       'simulated_gun_on': gun, 'is_welding': gun,
                                       '_order': (interval['_start_order'], 1, time)})
    event_rows.sort(key=lambda row: row['_order'])
    for sequence, row in enumerate(event_rows, 1):
        row['sequence'] = sequence
    files['replay_execution_events.csv'] = csv_text(
        ['sequence', 'observation_sequence', 'timestamp', 'event_code', 'reason', 'from_replay_time_s', 'interval_id', *PATH_FIELDS,
         'simulated_gun_on', 'is_welding'], event_rows)
    fields = ['interval_id', *PATH_FIELDS, 'piece_arc_m', 'sampling_reason']
    files['replay_execution_5mm.csv'] = csv_text(fields, samples)
    for robot in station.robots:
        files[f'replay_execution_{robot}_5mm.csv'] = csv_text(fields, (r for r in samples if r['robot_id'] == robot))
    files['replay_export_manifest.json'] = encoded({
        'schema_version': 1, 'run_id': run_id, 'original_plan': 'trajectory_keyframes.csv',
        'recovery_plan': 'recovery_trajectories.json' if recoveries else None,
        'recovered_branch_count': len(recoveries), 'closed_viewed_intervals': len(intervals),
        'desktop_observations': len(observations), 'observed_interval_paths': 'replay_execution_5mm.csv',
        'reconstruction': 'FK along saved branch within closed desktop playback intervals, split at seeks and branch changes',
        'sample_spacing_m': SPACING_M, 'polyline_segment_length_target_m': .0025,
        'curve_midpoint_tolerance_m': .00005, 'forced_endpoints_and_rotation_time_samples': True,
        'coordinates': 'original station vehicle/world frame',
        'q_units': 'E1 m, A1-A6 rad', 'position_units': 'm', 'time_units': 's',
        'real_robot_or_gun_telemetry': False, 'geometry_event_source': 'playback_events.jsonl',
    })
    return files
