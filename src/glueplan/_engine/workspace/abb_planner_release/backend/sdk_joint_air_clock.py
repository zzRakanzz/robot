"""Shorten gun-off intervals with one time map shared by every robot.

Unlike independent retiming, this proposal keeps every pair's relative
progress. Processing durations stay fixed. Returned commands are proposals;
the current static and all-pair gates still decide admission.
"""
from bisect import bisect_right
from copy import deepcopy
from math import dist, isfinite, ulp
from functools import lru_cache
from time import perf_counter

from shared_route_common_time import _state, fingerprint
from current_verified_playback import component_command_fingerprint
from sdk_air_shortcut import path_metrics


def _motion_fractions(interval, speeds, tip, tcp_speed):
    """Lower bound on the duration of an affine joint segment shared by all arms.

    The chord is a lower bound on tip travel, never a speed certificate.
    Spend the same two attempts near and halfway back from the limiting bound.
    """
    dt=interval['end_s']-interval['start_s']
    minimum=0.
    for robot,(a,b) in interval['states'].items():
        qa,qb=a['q7'],b['q7']
        if qa==qb:
            continue
        minimum=max(minimum,*(abs(x-y)/v for x,y,v in zip(qa,qb,speeds,strict=True)))
        if minimum>=dt:
            return ()
        tool=a['tool_symbol']
        minimum=max(minimum,dist(tip(robot,tool,tuple(qa)),tip(robot,tool,tuple(qb)))/tcp_speed)
    if minimum>=dt:
        return ()
    first=max(.5,1.-.9*(1.-minimum/dt))
    return (first,(1.+first)*.5) if first<1.-1.e-8 else ()


def joint_air_time_map(execution, qualify_interval, *, deadline_s,
                       fractions=(.5, .75), motion_limits=None):
    """Qualify every moving arm before shortening a common affine interval.

    qualify_interval(robot, tool, qa, qb, proposed_duration) returns the
    retained-segment speed certificate. No learned score grants admission.
    """
    fractions = tuple(fractions)
    if (not fractions or any(not isfinite(v) or not 0 < v < 1 for v in fractions)
            or tuple(sorted(set(fractions))) != fractions):
        raise ValueError('Distinct increasing fractions strictly between zero and one required')
    chains = execution['native_request']['assignment']['robot_chains']
    cmax = execution['common_clock']['Cmax_s']
    nodes = {r: c['original_clock_nodes'] for r, c in chains.items()}
    times = {r: [n['time_s'] for n in ns] for r, ns in nodes.items()}
    knots = sorted({0., cmax, *(t for ts in times.values() for t in ts)})
    intervals = []
    for a, b in zip(knots, knots[1:]):
        states = {r: (_state(ns, a, times[r]), _state(ns, b, times[r]))
                  for r, ns in nodes.items()}
        # Right-hand state at the left boundary defines the open interval.
        processing = any(pair[0]['glue_on'] for pair in states.values())
        intervals.append(dict(start_s=a, end_s=b, fraction=1.,
                              processing=processing, states=states))
    eligible = sorted((v for v in intervals if not v['processing']),
                      key=lambda v: (-(v['end_s'] - v['start_s']), v['start_s']))
    certificates = []; examined = 0
    for interval in eligible:
        if perf_counter() >= deadline_s:
            break
        examined += 1
        trials = fractions if motion_limits is None else _motion_fractions(interval,*motion_limits)
        for fraction in trials:
            receipts = []; passed = True
            for robot, (first, last) in interval['states'].items():
                if first['q7'] == last['q7']:
                    continue
                if perf_counter() >= deadline_s:
                    passed = False; break
                certificate = qualify_interval(robot, first['tool_symbol'],
                    first['q7'], last['q7'],
                    (interval['end_s'] - interval['start_s']) * fraction)
                receipts.append(dict(robot_id=robot, certificate=certificate))
                if certificate.get('certified') is not True:
                    passed = False; break
            certificates.append(dict(start_s=interval['start_s'],
                end_s=interval['end_s'], fraction=fraction,
                qualified=passed, arm_receipts=receipts))
            if passed:
                interval['fraction'] = fraction; break
    mapped = [0.]
    for row in intervals:
        mapped.append(mapped[-1] + (row['end_s'] - row['start_s']) * row['fraction'])
    return dict(schema='joint_gun_off_time_map/v1',
        source_clock_sha256=execution['common_clock']['clock_sha256'],
        source_command_clock_sha256=execution['common_clock']['command_clock_sha256'],
        robot_ids=sorted(chains), source_times_s=knots, mapped_times_s=mapped,
        fractions=[v['fraction'] for v in intervals],
        processing_interval_count=sum(v['processing'] for v in intervals),
        eligible_interval_count=len(eligible), examined_interval_count=examined,
        shortened_interval_count=sum(v['fraction'] < 1 for v in intervals),
        original_Cmax_s=cmax, proposed_Cmax_s=mapped[-1],
        speed_certificates=certificates, accepted=False, joint_verified=False)


def mapped_time(time_map, at):
    old, new = time_map['source_times_s'], time_map['mapped_times_s']
    if at < old[0] or at > old[-1]:
        raise ValueError('Time lies outside the source joint execution')
    i = min(bisect_right(old, at) - 1, len(old) - 2)
    return new[i] + (at - old[i]) * time_map['fractions'][i]


def encode_joint_air_time_map(components, execution, time_map):
    """Encode the shared map in air commands, release times and node holds.

    Added nodes only split existing straight joint segments. No processing
    point, tool selection, task order or spatial air curve is replaced.
    """
    if time_map['source_clock_sha256'] != execution['common_clock']['clock_sha256']:
        raise ValueError('Time map does not identify this source execution')
    updated = deepcopy(components)
    events = execution['common_clock']['original_events']
    arrivals = {}
    for event in events:
        if event['event_code'] == 'PATH_SAMPLE' and 'air_source_node_index' in event:
            key = (event['robot_id'], event['air_owner_id'], event['air_source_node_index'])
            if key in arrivals:
                raise ValueError('An air source node has multiple arrival events')
            arrivals[key] = event
    old_waits = execution.get('air_node_waits_s', {})
    waits = {}; changes = []; applied = set()
    # Only a change in time slope needs a new joint command. Original
    # nodes (including switch and wait boundaries) are still emitted by
    # rewrite. Copying every peer's knot multiplies samples on each pass.
    times = time_map['source_times_s']
    ratios = time_map['fractions']
    knots = [times[i] for i in range(1,len(ratios)) if ratios[i-1] != ratios[i]]
    # Preserve all source poses when near-coincident knots are encoded into
    # local path time and then added back to the batch clock. A positive
    # motion interval must survive those floating-point additions.
    time_resolution = 16 * ulp(max(1.,time_map['original_Cmax_s'],time_map['proposed_Cmax_s']))

    def rewrite(robot, owner, path, task, role):
        q = path['q7']; tools = path.get('tool_symbols') or [path['tool_symbol']] * len(q)
        out_q = [list(q[0])]; out_tool = [tools[0]]; out_t = [0.]
        local_waits = {}; segments = []
        rounded_intervals=0;roundoff_extension=0.
        for i in range(len(q)):
            event = arrivals[robot, owner, i]
            if event['q7'] != q[i] or event['tool_symbol'] != tools[i]:
                raise ValueError('Source path differs from the composed arrival')
            applied.add((robot, owner, i))
            arrival = event['time_s']
            hold = old_waits.get(robot, {}).get(owner, {}).get(str(i), 0.)
            departure = arrival + hold
            if hold:
                local_waits[str(len(out_q) - 1)] = mapped_time(time_map, departure) - mapped_time(time_map, arrival)
            if i == len(q) - 1:
                break
            next_event = arrivals[robot, owner, i + 1]
            end = next_event['time_s']
            if end == departure and q[i] == q[i + 1]:
                out_q.append(list(q[i + 1])); out_tool.append(tools[i + 1]); out_t.append(out_t[-1])
                segments.append(dict(source_segment_index=i, start_fraction=0., end_fraction=1.))
                continue
            if end <= departure:
                raise ValueError('Positive source air segment required')
            if abs((end - departure) - (path['time_s'][i + 1] - path['time_s'][i])) > 1e-7:
                raise ValueError('Source air timing does not match its node holds')
            inner = knots[bisect_right(knots, departure):bisect_right(knots, end)]
            if not inner or inner[-1] != end:
                inner.append(end)
            previous = departure; previous_fraction = 0.
            for at in inner:
                fraction = (at - departure) / (end - departure)
                pose = list(q[i + 1]) if at == end else [a + fraction * (b - a) for a, b in zip(q[i], q[i + 1])]
                increment = mapped_time(time_map, at) - mapped_time(time_map, previous)
                if pose != out_q[-1]and increment < time_resolution:
                    roundoff_extension+=time_resolution-increment
                    increment=time_resolution;rounded_intervals+=1
                out_q.append(pose)
                out_tool.append(tools[i + 1] if at == end else tools[i])
                out_t.append(out_t[-1] + increment)
                segments.append(dict(source_segment_index=i, start_fraction=previous_fraction, end_fraction=fraction))
                previous = at
                previous_fraction = fraction
        candidate = deepcopy(path)
        candidate.update(q7=out_q, time_s=out_t, tool_symbols=out_tool,
            accepted=False, joint_verified=False, body_self_verified=False,
            current_connection_verified=False, static_component=None, source_slices=[],
            source_node_indices=list(range(len(out_q))),
            joint_time_source_segments=segments,
            joint_time_encoding=dict(resolution_s=time_resolution,rounded_motion_intervals=rounded_intervals,
                added_duration_s=roundoff_extension,all_source_poses_retained=True),
            candidate_kind='shared_progress_air_retiming')
        candidate['proposal_id'] = 'joint_air_time:' + fingerprint([path['proposal_id'], out_q, out_t, out_tool])
        candidate['nozzle_selection_events'] = [dict(time_s=out_t[i], q7=out_q[i],
            from_tool=out_tool[i - 1], to_tool=out_tool[i], gun_on=False)
            for i in range(1, len(out_q)) if out_tool[i] != out_tool[i - 1]]
        if 'glue_on' in candidate:
            candidate['glue_on'] = [False] * len(out_q)
        if local_waits:
            waits.setdefault(robot, {})[owner] = local_waits
        changes.append(dict(robot_id=robot, operation_id=owner, task_id=task, role=role,
            original_path_id=path['proposal_id'], path=candidate,
            original_node_count=len(q), node_count=len(out_q),
            before=path_metrics(q,path['time_s']), after=path_metrics(out_q,out_t)))
        return candidate

    for robot, chain in updated['robot_chains'].items():
        for operation in chain:
            if operation.get('incoming_air_path') is None:
                raise ValueError('Resolved incoming air path required')
            operation['incoming_air_path'] = rewrite(robot, 'air:' + robot + ':' + operation['task_id'],
                operation['incoming_air_path'], operation['task_id'], 'incoming_air')
    for row in updated['final_exits']:
        row['path'] = rewrite(row['robot_id'], 'exit:' + row['robot_id'], row['path'], row['task_id'], 'final_exit')
    if applied != set(arrivals):
        raise ValueError('Every source air node must be encoded exactly once')
    delays = {r: mapped_time(time_map, execution['start_delays_s'].get(r, 0.))
              for r in updated['robot_chains']}
    updated['start_delay_hints_s'] = [delays]
    updated['start_air_node_wait_hints_s'] = [waits]
    updated['start_delay_hint_sources'] = [dict(type='shared_progress_air_retiming',
        exact_release_times=True, time_map_sha256=fingerprint(time_map))]
    return dict(components=updated, start_delays_s=delays, air_node_waits_s=waits,
        changes=changes, searches=[], changed=time_map['proposed_Cmax_s']<time_map['original_Cmax_s']-1e-8,
        source_component_sha256=component_command_fingerprint(components),
        source_clock_sha256=execution['common_clock']['clock_sha256'],
        time_map_sha256=fingerprint(time_map), processing_geometry_and_duration_preserved=True,
        same_relative_progress=True, accepted=False, joint_verified=False,
        full_static_and_common_clock_reverification_required=True)


def propose_qualified_joint_air_retiming(station, components, execution, source,
        *, settings, deadline_s, progress=lambda row: None):
    """Ordinary optimizer entry; use current registered speed limits and FK."""
    import numpy as np
    from paper_cooperative_runtime import read
    from retained_air_timing import qualify_retained_air_segment
    config=read(station.root/'station_config.json');last=perf_counter();calls=0
    def qualify(robot, tool, qa, qb, duration):
        nonlocal last,calls
        calls+=1;local_deadline=min(deadline_s,perf_counter()+.1)
        receipt=qualify_retained_air_segment(source.arm(robot,tool),qa,qb,duration,
            robot_id=robot,tool_symbol=tool,
            rail_speed_m_s=min(settings['rail_speed_m_s'],config['planning_rail_speed_limit_m_s']),
            joint_speed_limits_rad_s=np.deg2rad(config['planning_joint_speed_limits_deg_s']),
            air_tcp_speed_limit_m_s=min(settings['air_speed_m_s'],config['air_tcp_speed_limit_m_s']),
            budget_available=lambda:perf_counter()<local_deadline)
        if perf_counter()-last>=2.:
            progress(dict(stage='joint_air_retiming',qualified_arm_intervals=calls,
                message='保持相对进度，依据实际运动限制压缩关胶区间'));last=perf_counter()
        return receipt
    @lru_cache(maxsize=4096)
    def tip(robot,tool,q):
        return tuple(source.arm(robot,tool).process_point(np.asarray(q,float))[0])
    limits=(min(settings['rail_speed_m_s'],config['planning_rail_speed_limit_m_s']),
            *map(float,np.deg2rad(config['planning_joint_speed_limits_deg_s'])))
    tcp_limit=min(settings['air_speed_m_s'],config['air_tcp_speed_limit_m_s'])
    time_map=joint_air_time_map(execution,qualify,deadline_s=deadline_s,
                                motion_limits=(limits,tip,tcp_limit))
    time_map['proposal_rule']='joint_axis_and_tool_chord_lower_bound'
    if time_map['proposed_Cmax_s']>=time_map['original_Cmax_s']-1e-8:
        return dict(changed=False,changes=[],searches=[],common_time_map=time_map)
    proposal=encode_joint_air_time_map(components,execution,time_map)
    proposal['common_time_map']=time_map
    return proposal


def transport_joint_air_static_receipt(source_components, target_components,
        source_receipt, *, source_physical, current_physical, source_reference):
    """Retain the source body/self spatial sampling on the identical curves.

    Every source line must be covered by an ordered partition of new lines,
    with the same physical tool and no elapsed-time expansion. This transports
    the old sampled geometry only; it never transports moving-peer clearance.
    """
    from shared_route_common_time import motion_path_id
    if (source_physical != current_physical or not source_reference
            or source_receipt['status'] != 'complete'
            or source_receipt['execution_component_run_id'] != source_components['run_id']
            or source_receipt['profile_id'] != target_components['profile_id']
            or source_components['profile_id'] != target_components['profile_id']
            or set(source_components['robot_chains']) != set(target_components['robot_chains'])):
        raise ValueError('An unchanged physical scene, profile and complete source receipt required')
    source_rows = {(v['kind'], v['robot_id'], v['task_id']): v for v in source_receipt['components']}
    rows = []; source_receipt_sha = fingerprint(source_receipt)
    physical_sha = fingerprint(current_physical)

    def retain(kind, robot, task, old, new):
        row = source_rows[kind, robot, task]
        if row['status'] != 'passed' or row['motion_path_id'] != motion_path_id(robot, old):
            raise ValueError('Source static receipt does not cover this physical command')
        if kind == 'process':
            if old != new:
                raise ValueError('Processing geometry or timing changed')
            rows.append(deepcopy(row)); return
        segments = new['joint_time_source_segments']
        if len(segments) != len(new['q7']) - 1:
            raise ValueError('Every encoded line needs a source interval')
        old_tools = old.get('tool_symbols') or [old['tool_symbol']] * len(old['q7'])
        new_tools = new.get('tool_symbols') or [new['tool_symbol']] * len(new['q7'])
        if (new['q7'][0] != old['q7'][0] or new['q7'][-1] != old['q7'][-1]
                or new_tools[0] != old_tools[0] or new_tools[-1] != old_tools[-1]):
            raise ValueError('Original path endpoints or endpoint tools changed')
        expected_index = 0; expected_fraction = 0.
        for i, segment in enumerate(segments):
            j, a, b = (segment[k] for k in ('source_segment_index', 'start_fraction', 'end_fraction'))
            if j != expected_index or a != expected_fraction or not 0 <= a < b <= 1:
                raise ValueError('Source line partition is incomplete or reordered')
            for endpoint, fraction in ((i, a), (i + 1, b)):
                expected = old['q7'][j] if fraction == 0 else old['q7'][j + 1] if fraction == 1 else [
                    x + fraction * (y - x) for x, y in zip(old['q7'][j], old['q7'][j + 1])]
                if (len(expected) != len(new['q7'][endpoint]) or
                        max(abs(x-y) for x, y in zip(expected, new['q7'][endpoint])) > 1e-12):
                    raise ValueError('Encoded point leaves the original spatial line')
            end_tool = old_tools[j + 1] if b == 1 else old_tools[j]
            if new_tools[i] != old_tools[j] or new_tools[i + 1] != end_tool:
                raise ValueError('Physical tool selection differs from the source line')
            dt = new['time_s'][i + 1] - new['time_s'][i]
            maximum = (old['time_s'][j + 1] - old['time_s'][j]) * (b - a)
            if not isfinite(dt) or dt < 0 or dt > maximum + 1e-9:
                raise ValueError('Retained source sampling cannot cover a slower time map')
            expected_fraction = b
            if b == 1:
                expected_index += 1; expected_fraction = 0.
        if expected_index != len(old['q7']) - 1 or expected_fraction != 0.:
            raise ValueError('Source path is not covered completely')
        rows.append(dict(kind=kind, robot_id=robot, task_id=task,
            motion_path_id=motion_path_id(robot, new), status='passed',
            source=dict(schema='same_spatial_curve_joint_time_transport/v1',
                source_motion_path_id=row['motion_path_id'], source_component_sha256=fingerprint(row),
                source_receipt_sha256=source_receipt_sha, source_reference=source_reference,
                partition_sha256=fingerprint(segments), physical_components_sha256=physical_sha,
                spatial_sample_progress_retained=True, maximum_time_gap_not_increased=True,
                geometry_queries=0, moving_peer_evidence_inherited=False,
                scope='unchanged sampled body/self curves, not a continuous collision proof')))

    for robot, old_chain in source_components['robot_chains'].items():
        new_chain = target_components['robot_chains'][robot]
        if len(old_chain) != len(new_chain):
            raise ValueError('Task count changed')
        for old, new in zip(old_chain, new_chain):
            if any(old[k] != new[k] for k in ('task_id', 'robot_id', 'mode_id', 'order', 'tool_symbol')):
                raise ValueError('Assignment or processing mode changed')
            retain('process', robot, old['task_id'], dict(old['process'], tool_symbol=old['tool_symbol']),
                   dict(new['process'], tool_symbol=new['tool_symbol']))
            retain('incoming_air', robot, old['task_id'], old['incoming_air_path'], new['incoming_air_path'])
    old_exits = {v['robot_id']: v for v in source_components['final_exits']}
    new_exits = {v['robot_id']: v for v in target_components['final_exits']}
    if set(old_exits) != set(new_exits):
        raise ValueError('Final exit roster changed')
    for robot, old in old_exits.items():
        new = new_exits[robot]
        if old['task_id'] != new['task_id']:
            raise ValueError('Final task changed')
        retain('final_exit', robot, old['task_id'], old['path'], new['path'])
    result = dict(schema='selected_execution_static_receipt/v1', status='complete',
        execution_component_run_id=target_components['run_id'], assignment_id=target_components['assignment_id'],
        profile_id=target_components['profile_id'], selected_bridge_path_ids=[], components=rows,
        transport_method='same_spatial_curve_joint_time_transport/v1',
        source_receipt_sha256=source_receipt_sha, source_reference=source_reference,
        geometry_queries=0, moving_peer_evidence_inherited=False)
    return result


