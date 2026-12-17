"""Spatially dense export of the existing, linear-joint virtual-TCP simulation.

This module neither plans nor changes a command. Every original knot is retained.
Times of inserted samples are interpolated on the original command edge, exactly
as scene.planSample does; no controller timing, real I/O or process claim is made.
"""
from __future__ import annotations

import bisect
import csv
import io
import json
import math

ROBOTS = ('R11', 'R12', 'R21', 'R22')
RESOLUTION_M = .005
MAX_JOINT_STEP_RAD = .01
MAX_RAIL_STEP_M = .005
MAX_DEPTH = 24
MAX_ROWS = 1_000_000
VIRTUAL = 'virtual_tcp_route_simulation'

FIELDS = [
    'sequence', 'row_kind', 'run_id', 'plan_run_id', 'allocation_run_id',
    'sim_time_s', 'robot_id', 'seam_id', 'candidate_id', 'tool_symbol', 'phase',
    'simulated_gun_on', 'simulation', 'process_qualified', 'process_enforced',
    'real_gun_io_observed', 'event_domain', 'event_code',
    'rail_m', 'q1_rad', 'q2_rad', 'q3_rad', 'q4_rad', 'q5_rad', 'q6_rad',
    'virtual_tcp_x_m', 'virtual_tcp_y_m', 'virtual_tcp_z_m',
    'outlet_x_m', 'outlet_y_m', 'outlet_z_m', 'spray_axis_x', 'spray_axis_y', 'spray_axis_z',
    'source_phase_index', 'source_phase_start_s', 'source_phase_end_s',
    'source_state_kind', 'source_knot_index', 'source_edge_index',
    'source_knot_left', 'source_knot_right',
    'source_local_time_left_s', 'source_local_time_right_s',
    'source_absolute_time_left_s', 'source_absolute_time_right_s',
    'source_interpolation_fraction', 'source_hold_anchor_s',
    'sampling_method', 'path_resolution_m', 'max_joint_step_rad',
]


def _csv(fields, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise')
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff' + stream.getvalue()


def _number(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite route export value: ' + label)
    return value


def append_route_path_export(output, station, config, phases, record, process_audit):
    """Append four 5 mm trajectories and a chronological, lossless event union.

    `output` must already have passed append_audit_export, so events.csv is the
    actual exported event sequence, including all simulation TASK_COMPLETE rows.
    """
    scope = process_audit.get('route_simulation', {})
    if record.get('action') != 'cross_plan' or not scope.get('enabled'):
        return output
    if process_audit.get('execution_domain') != VIRTUAL:
        return output
    from kinematics import load_arm, np
    from source_contract import configure_arm

    run_id = record.get('run_id')
    if not run_id or output.get('run_id') != run_id:
        raise ValueError('The route export must bind the actual current plan run')
    bounds = config['rail_bounds_m']
    parks = config['parks']
    if set(bounds) != set(ROBOTS) or set(parks) != set(ROBOTS):
        raise ValueError('The route export requires all four configured robots')
    arms = {}

    def fk(rid, tool, q):
        key = rid, tool or None
        if key not in arms:
            arms[key] = configure_arm(load_arm(rid, key[1]), rid)
        q = np.asarray(q, dtype=float)
        lo, hi = bounds[rid]
        if q.shape != (7,) or not np.isfinite(q).all() or not lo - 1e-10 <= q[0] <= hi + 1e-10:
            raise ValueError('Export q/E1 violates the selected configuration: ' + rid)
        point, axis, outlet = (np.asarray(v, dtype=float) for v in arms[key].process_point(q))
        if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (point, axis, outlet))
                or abs(float(np.linalg.norm(axis)) - 1.) > 1e-8
                or float(np.linalg.norm(point - outlet - .05 * axis)) > 1e-10):
            raise ValueError('The native virtual TCP must equal outlet + 50 mm * unit axis')
        return point, axis, outlet

    indexed, by_robot = [], {rid: [] for rid in ROBOTS}
    for index, (rid, sid, cid, tool, phase, start, block) in enumerate(phases):
        if rid not in by_robot:
            raise ValueError('Unknown robot in route phases')
        times = [_number(v, 'command time') for v in block['t_s']]
        joints = np.asarray(block['q'], dtype=float)
        if (len(times) < 2 or joints.shape != (len(times), 7)
                or not np.isfinite(joints).all() or times[0] != 0.
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError('A route phase must have finite, strictly increasing original knots')
        start = _number(start, 'phase start')
        lo, hi = bounds[rid]
        if np.any(joints[:, 0] < lo - 1e-10) or np.any(joints[:, 0] > hi + 1e-10):
            raise ValueError('Original E1 is outside this configuration: ' + rid)
        item = dict(index=index, rid=rid, sid=sid, cid=cid, tool=tool or '', phase=phase,
                    start=start, end=start + times[-1], times=times, q=joints)
        indexed.append(item)
        by_robot[rid].append(item)
    for rid, route in by_robot.items():
        route.sort(key=lambda p: (p['start'], p['index']))
        for left, right in zip(route, route[1:]):
            if right['start'] < left['end'] - 1e-8:
                raise ValueError('Overlapping phases cannot be exported as one robot timeline: ' + rid)
            if not np.allclose(left['q'][-1], right['q'][0], rtol=0., atol=1e-8):
                raise ValueError('Discontinuous source q cannot be silently bridged: ' + rid)
        if route and not np.allclose(np.asarray(parks[rid]['q']), route[0]['q'][0], rtol=0., atol=1e-8):
            raise ValueError('The first command differs from the configured parked q: ' + rid)

    files_by_name = {f['name']: f for f in output['files']}
    if 'events.csv' not in files_by_name:
        raise ValueError('A planned route export must include its actual events.csv')
    reader = csv.DictReader(io.StringIO(files_by_name['events.csv']['content'].lstrip('\ufeff')))
    event_fields = list(reader.fieldnames or [])
    if not {'sequence', 'sim_time_s', 'robot_id', 'event_code', 'simulated_gun_on'} <= set(event_fields):
        raise ValueError('Missing actual event columns in route export')
    original_events = list(reader)
    if any(None in e or any(v is None for v in e.values()) for e in original_events):
        raise ValueError('Malformed events.csv cannot be silently narrowed')
    # Prefix every original field, including its independent original sequence.
    combined_fields = FIELDS + ['event_' + name for name in event_fields if 'event_' + name not in FIELDS]
    total_rows = 0
    robot_rows = {rid: [] for rid in ROBOTS}
    stats = {rid: dict(rows=0, command_knots=0, interpolated_samples=0,
                     maximum_virtual_tcp_gap_m=0., maximum_midpoint_chord_m=0.,
                     maximum_joint_step_rad=0.) for rid in ROBOTS}

    def make_row(item, t, q, state, *, left=None, right=None, fraction=0., edge='', knot='',
                 hold_anchor='', rid=None, tool=None, gun=None, geometry=None):
        nonlocal total_rows
        total_rows += 1
        if total_rows > MAX_ROWS:
            raise ValueError('5 mm route export row bound exceeded; export refused')
        if item is not None:
            rid, tool = item['rid'], item['tool']
        geometry = geometry if geometry is not None else fk(rid, tool, q)
        point, axis, outlet = geometry
        row = dict(row_kind='trajectory', run_id=run_id, plan_run_id=run_id,
                   allocation_run_id=record.get('allocation_run_id', ''), sim_time_s=t,
                   robot_id=rid, seam_id=item['sid'] if item else '',
                   candidate_id=item['cid'] if item else '', tool_symbol=tool or '',
                   phase=item['phase'] if item and state != 'held_phase' else 'hold',
                   simulated_gun_on=int(item is not None and item['phase'] == 'dispense' and state != 'held_phase') if gun is None else gun,
                   simulation='true', process_qualified='false', process_enforced='false',
                   real_gun_io_observed='false', event_domain=VIRTUAL, event_code='',
                   source_phase_index=item['index'] if item else '',
                   source_phase_start_s=item['start'] if item else '',
                   source_phase_end_s=item['end'] if item else '', source_state_kind=state,
                   source_knot_index=knot, source_edge_index=edge,
                   source_knot_left=left if left is not None else '',
                   source_knot_right=right if right is not None else '',
                   source_interpolation_fraction=fraction, source_hold_anchor_s=hold_anchor,
                   sampling_method='native_FK_of_scene_linear_joint_interpolation',
                   path_resolution_m=RESOLUTION_M, max_joint_step_rad=MAX_JOINT_STEP_RAD)
        row.update(zip(['rail_m'] + [f'q{i}_rad' for i in range(1, 7)], (float(x) for x in q)))
        row.update(zip(['virtual_tcp_x_m', 'virtual_tcp_y_m', 'virtual_tcp_z_m'], (float(x) for x in point)))
        row.update(zip(['outlet_x_m', 'outlet_y_m', 'outlet_z_m'], (float(x) for x in outlet)))
        row.update(zip(['spray_axis_x', 'spray_axis_y', 'spray_axis_z'], (float(x) for x in axis)))
        if item is not None and left is not None:
            row.update(source_local_time_left_s=item['times'][left],
                       source_local_time_right_s=item['times'][right],
                       source_absolute_time_left_s=item['start'] + item['times'][left],
                       source_absolute_time_right_s=item['start'] + item['times'][right])
        return row

    for rid, route in by_robot.items():
        previous_end = 0.
        previous_item = None
        previous_q = np.asarray(parks[rid]['q'], dtype=float)
        for item in route:
            if item['start'] > previous_end + 1e-9:
                for t in (previous_end, item['start']):
                    row = make_row(previous_item, t, previous_q, 'held_phase' if previous_item else 'configured_park',
                                   left=len(previous_item['times']) - 1 if previous_item else None,
                                   right=len(previous_item['times']) - 1 if previous_item else None,
                                   knot=len(previous_item['times']) - 1 if previous_item else '',
                                   hold_anchor=previous_end, rid=rid, tool=previous_item['tool'] if previous_item else '', gun=0)
                    row['phase'] = 'hold'
                    robot_rows[rid].append(row)
            qs, ts = item['q'], item['times']
            g0 = fk(rid, item['tool'], qs[0])
            robot_rows[rid].append(make_row(item, item['start'], qs[0], 'command_knot', left=0, right=0, knot=0, geometry=g0))
            stats[rid]['command_knots'] += 1
            for edge in range(len(ts) - 1):
                qa, qb = qs[edge], qs[edge + 1]
                ga, gb = g0, fk(rid, item['tool'], qb)

                def split(fa, qa_sub, ga_sub, fb, qb_sub, gb_sub, depth):
                    fm = (fa + fb) * .5
                    qm = qa + fm * (qb - qa)
                    gm = fk(rid, item['tool'], qm)
                    chord = float(np.linalg.norm(gb_sub[0] - ga_sub[0]))
                    mid_chord = max(float(np.linalg.norm(gm[0] - ga_sub[0])), float(np.linalg.norm(gb_sub[0] - gm[0])))
                    joint_step = float(np.max(np.abs(qb_sub[1:] - qa_sub[1:])))
                    rail_step = abs(float(qb_sub[0] - qa_sub[0]))
                    if (chord > RESOLUTION_M + 1e-12 or mid_chord > RESOLUTION_M + 1e-12
                            or joint_step > MAX_JOINT_STEP_RAD + 1e-12 or rail_step > MAX_RAIL_STEP_M + 1e-12):
                        if depth >= MAX_DEPTH or fm == fa or fm == fb:
                            raise ValueError('5 mm route export subdivision bound exceeded; export refused')
                        split(fa, qa_sub, ga_sub, fm, qm, gm, depth + 1)
                        split(fm, qm, gm, fb, qb_sub, gb_sub, depth + 1)
                        return
                    st = stats[rid]
                    st['maximum_virtual_tcp_gap_m'] = max(st['maximum_virtual_tcp_gap_m'], chord)
                    st['maximum_midpoint_chord_m'] = max(st['maximum_midpoint_chord_m'], mid_chord)
                    st['maximum_joint_step_rad'] = max(st['maximum_joint_step_rad'], joint_step)
                    is_knot = fb == 1.
                    local = ts[edge + 1] if is_knot else ts[edge] + fb * (ts[edge + 1] - ts[edge])
                    if not is_knot and not ts[edge] < local < ts[edge + 1]:
                        raise ValueError('Adaptive sample time lost precision; export refused')
                    row = make_row(item, item['start'] + local, qb_sub,
                                   'command_knot' if is_knot else 'linear_joint_interpolation',
                                   left=edge + 1 if is_knot else edge, right=edge + 1,
                                   edge=edge, fraction=0. if is_knot else fb,
                                   knot=edge + 1 if is_knot else '', geometry=gb_sub)
                    robot_rows[rid].append(row)
                    st['command_knots' if is_knot else 'interpolated_samples'] += 1

                split(0., qa, ga, 1., qb, gb, 0)
                g0 = gb
            previous_end, previous_item, previous_q = item['end'], item, qs[-1]
        end = _number(record['makespan_s'], 'makespan')
        if previous_end > end + 1e-8:
            raise ValueError('Phase ends after the current plan makespan')
        if previous_end < end - 1e-9 or not route:
            for t in (previous_end, end):
                row = make_row(previous_item, t, previous_q, 'held_phase' if previous_item else 'configured_park',
                               left=len(previous_item['times']) - 1 if previous_item else None,
                               right=len(previous_item['times']) - 1 if previous_item else None,
                               knot=len(previous_item['times']) - 1 if previous_item else '',
                               hold_anchor=previous_end, rid=rid, tool=previous_item['tool'] if previous_item else '', gun=0)
                row['phase'] = 'hold'
                robot_rows[rid].append(row)
        for sequence, row in enumerate(robot_rows[rid], 1):
            row['sequence'] = sequence
        stats[rid]['rows'] = len(robot_rows[rid])

    def event_state(event):
        rid, t = event['robot_id'], _number(event['sim_time_s'], 'event time')
        if rid not in by_robot or not 0. <= t <= record['makespan_s'] + 1e-8:
            raise ValueError('Event is outside the actual robot timeline')
        route = by_robot[rid]
        matches = [p for p in route if p['sid'] == event.get('seam_id')
                   and p['cid'] == event.get('candidate_id') and p['phase'] == event.get('phase')
                   and p['start'] - 1e-8 <= t <= p['end'] + 1e-8]
        if matches:
            item = matches[-1]
        else:
            prior = [p for p in route if p['start'] <= t + 1e-12]
            item = prior[-1] if prior else None
        if item is None:
            return make_row(None, t, np.asarray(parks[rid]['q']), 'configured_park',
                            rid=rid, tool='', hold_anchor=0., gun=0)
        ts, qs = item['times'], item['q']
        if t > item['end'] + 1e-12 or event.get('phase') == 'hold':
            # WAIT_END can coincide with a new phase: sample that phase's start,
            # while WAIT_START/held intervals use the preceding phase endpoint.
            if t < item['end'] - 1e-12 and item['start'] <= t:
                local = max(0., min(ts[-1], t - item['start']))
            else:
                k = len(ts) - 1
                return make_row(item, t, qs[k], 'held_phase', left=k, right=k, knot=k,
                                hold_anchor=item['end'], gun=0)
        else:
            local = max(0., min(ts[-1], t - item['start']))
        k = bisect.bisect_left(ts, local)
        nearest = min((j for j in (k - 1, k) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - local))
        if abs(ts[nearest] - local) <= 1e-10:
            return make_row(item, t, qs[nearest], 'command_knot', left=nearest, right=nearest, knot=nearest)
        left, right = k - 1, k
        fraction = (local - ts[left]) / (ts[right] - ts[left])
        q = qs[left] + fraction * (qs[right] - qs[left])
        return make_row(item, t, q, 'linear_joint_interpolation', left=left, right=right,
                        edge=left, fraction=fraction)

    all_rows = [row for rows in robot_rows.values() for row in rows]
    for original in original_events:
        row = event_state(original)
        raw_gun = original['simulated_gun_on']
        if raw_gun.lower() not in ('0', '1', 'true', 'false'):
            raise ValueError('Unknown actual simulated event gun state')
        row.update(row_kind='event', simulated_gun_on=int(raw_gun.lower() in ('1', 'true')),
                   event_code=original['event_code'])
        row.update(('event_' + name, original[name]) for name in event_fields)
        all_rows.append(row)
    # Stable order keeps simultaneous original events in their independent order.
    # `event_sequence` is copied, never regenerated from trajectory row positions.
    all_rows.sort(key=lambda r: (r['sim_time_s'], r['robot_id'], 1 if r['row_kind'] == 'event' else 0))
    new_files = []
    for rid in ROBOTS:
        new_files.append(dict(name='trajectory_' + rid + '_5mm.csv', content=_csv(FIELDS, robot_rows[rid])))
    for sequence, row in enumerate(all_rows, 1):
        row['sequence'] = sequence
    new_files.append(dict(name='all_robots_route_5mm_events.csv', content=_csv(combined_fields, all_rows)))
    manifest = dict(schema='virtual_tcp_route_spatial_export/v1', run_id=run_id, plan_run_id=run_id,
                    allocation_run_id=record.get('allocation_run_id'), simulation=True,
                    process_qualified=False, process_enforced=False, real_gun_io_observed=False,
                    resolution_m=RESOLUTION_M, maximum_joint_step_rad=MAX_JOINT_STEP_RAD,
                    maximum_rail_step_m=MAX_RAIL_STEP_M, maximum_recursion_depth=MAX_DEPTH,
                    maximum_total_rows=MAX_ROWS, original_event_rows=len(original_events),
                    combined_rows=len(all_rows), robots=stats,
                    interpolation='identical to scene.planSample: linear q on original t_s knots',
                    source_knots='every original phase knot and zero-displacement endpoint retained',
                    virtual_tcp_definition='native source_contract.configure_arm FK; outlet + 0.05 * selected tool unit axis',
                    frame='corrected source vehicle/world frame; metres',
                    event_semantics='every original event field copied as event_*, event gun state overrides sampled boundary state',
                    timing='original simulation seconds; spatial subdivisions interpolate existing times only',
                    configuration_sha256=scope.get('configuration_sha256'),
                    commands_sha256=scope.get('commands_sha256'),
                    result_sha256=scope.get('result_sha256'), route_scope_sha256=scope.get('scope_sha256'),
                    original_files_unchanged=True)
    new_files.append(dict(name='route_5mm_export_manifest.json', content=json.dumps(manifest, ensure_ascii=False, indent=2)))
    if set(f['name'] for f in new_files) & set(files_by_name):
        raise ValueError('5 mm export filenames already exist; refusing duplicate output')
    # Commit additions only after the complete export passed all bounds/FK checks.
    output['files'].extend(new_files)
    return output
