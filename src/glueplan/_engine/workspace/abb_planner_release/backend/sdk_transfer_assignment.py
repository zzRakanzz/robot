"""Bind a one-task arm transfer to a new allocation before joint verification."""
from copy import deepcopy
from math import fsum, isfinite
from uuid import uuid4

from sdk_exchange_assignment import _bind_join
from sdk_gate_exchange import _tools
from shared_route_common_time import fingerprint, motion_path_id


def _validate_transfer(components, master, trial, mode, constraint):
    task, receiver = mode['task_id'], mode['robot_id']
    profile = components['profile_id']
    old, new = components['robot_chains'], trial['robot_chains']
    if (old.keys() != new.keys() or old.keys() != master['robot_chains'].keys()
            or master.get('assignment_id', components['assignment_id']) != components['assignment_id']
            or constraint.get('planning_profile_id', profile) != profile
            or mode.get('target_profile_id', profile) != profile
            or task in constraint.get('deferred_task_ids', ())
            or not trial.get('requires_new_assignment') or trial['accepted'] or trial['joint_verified']):
        raise ValueError('Transfer does not belong to the active allocation')
    if not (mode.get('body_self_verified') and mode.get('whole_process_reachable')
            and mode['static_component'].get('current_required_sampling_complete')):
        raise ValueError('Transfer needs a qualified processing mode')
    originals = {}
    for robot, ops in old.items():
        rows = master['robot_chains'][robot]
        if len(ops) != len(rows):
            raise ValueError('Different parent task counts')
        for op, row in zip(ops, rows):
            key = op['task_id']
            if (key in originals or key != row['task_id'] or op['mode_id'] != row['mode_id']
                    or op['robot_id'] != robot or row['robot_id'] != robot
                    or op['tool_symbol'] != row['tool_symbol']):
                raise ValueError('Parent assignment differs from the execution components')
            originals[key] = op
    if (task not in originals or not old.get(receiver)
            or originals[task]['robot_id'] == receiver
            or len(old[originals[task]['robot_id']]) < 2
            or any(o['mode_id'] == mode['mode_id'] for o in originals.values())):
        raise ValueError('Expected one new mode on a different active robot')
    remaining = dict(originals, **{task: mode})
    for robot, ops in new.items():
        if ([o['task_id'] for o in ops if o['task_id'] != task] !=
                [o['task_id'] for o in old[robot] if o['task_id'] != task]):
            raise ValueError('Transfer changed another task or its order')
        for op in ops:
            expected = remaining.pop(op['task_id'], None)
            if (not expected or op['robot_id'] != robot or any(op[k] != expected[k] for k in
                    ('robot_id', 'mode_id', 'tool_symbol', 'process', 'static_component'))):
                raise ValueError('Trial owner or processing mode mismatch')
    if remaining:
        raise ValueError('Transfer lost a task')


def _air_path(path, original, robot, previous, following):
    # Unchanged links retain their original route and evidence identity.
    if original is not None:
        if path != original or path.get('robot_id', robot) != robot:
            raise ValueError('Transfer modified an unrelated link')
        return original
    if (path.get('candidate_kind') not in ('arm_transfer_probe', 'closed_exchange_probe')
            or path.get('robot_id', robot) != robot):
        raise ValueError('Expected a directed transfer probe')
    poses, times, tools = path['q7'], path['time_s'], _tools(path)
    if (not poses or not len(poses) == len(times) == len(tools) == len(path['glue_on'])
            or any(path['glue_on']) or not all(map(isfinite, times))
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError('Invalid gun-off transfer')
    # probe() already restricts graph walks to the same physical tool mount.
    # Preserve every command label, including the last one. The composer
    # selects the process nozzle separately at the gun-off approach endpoint.
    bound = _bind_join(dict(path), robot, previous, following)
    source = previous['tool_symbol']
    if source != tools[0]:
        bound['nozzle_selection_events'].insert(0, dict(time_s=times[0], q7=poses[0],
            from_tool=source, to_tool=tools[0], gun_on=False))
    identity = fingerprint([motion_path_id(robot, bound), previous['mode_id'], following['mode_id'], source])
    bound.update(proposal_id='arm_transfer:' + identity, source_tool_symbol=source,
                 candidate_kind='directed_arm_transfer', body_self_verified=False,
                 current_connection_verified=False, old_peer_evidence_inherited=False,
                 accepted=False, joint_verified=False)
    return bound


def compile_transfer(components, master, trial, mode, constraint):
    """Compile probe() with the receiving mode from the station's eligible pool.

    The caller must include that mode when rebuilding execution_components
    and obtain fresh static and common-clock receipts before publication.
    """
    _validate_transfer(components, master, trial, mode, constraint)
    updated = deepcopy(master)
    groups = updated.setdefault('mode_component_ids', {})
    assignments, paths, pending, exits = [], {}, [], []
    old_exits = {x['robot_id']: x['path'] for x in components['final_exits']}
    new_exits = {x['robot_id']: x for x in trial['final_exits']}
    if (old_exits.keys() != new_exits.keys() or len(new_exits) != len(trial['final_exits'])
            or set(new_exits) != {r for r, ops in trial['robot_chains'].items() if ops}):
        raise ValueError('Exit roster changed')
    for robot, ops in trial['robot_chains'].items():
        if not ops:
            continue
        old = components['robot_chains'][robot]
        first = old[0]['incoming_air_path']
        initial = dict(task_id='@initial', mode_id='initial:' + robot,
                       tool_symbol=first.get('source_tool_symbol') or _tools(first)[0])
        original = {}
        previous = initial
        for op in old:
            original[previous['mode_id'], op['mode_id']] = op['incoming_air_path']
            previous = op
        original[previous['mode_id'], initial['mode_id']] = old_exits[robot]
        # Both inserted walks connect to the receiving robot's initial region.
        group = groups.setdefault(initial['mode_id'], initial['mode_id'])
        groups.update((op['mode_id'], group) for op in ops)

        def link(raw, src, dst):
            unchanged = original.get((src['mode_id'], dst['mode_id']))
            path = _air_path(raw, unchanged, robot, src, dst)
            q, t = path['q7'], path['time_s']
            start = first['q7'][0] if src is initial else src['process']['q7'][-1]
            end = old_exits[robot]['q7'][-1] if dst is initial else dst['process']['q7'][0]
            if q[0] != start or q[-1] != end:
                raise ValueError('Disconnected transfer endpoints')
            key = path['proposal_id']
            if not key or paths.setdefault(key, path) != path:
                raise ValueError('Conflicting selected path identities')
            return dict(path_id=key, duration_s=t[-1] - t[0], duration_kind='directed_air_path',
                        rail_distance_m=fsum(abs(a[0] - b[0]) for a, b in zip(q, q[1:])),
                        source_task_id=src['task_id'], target_task_id=dst['task_id'],
                        source_component_id=groups[src['mode_id']], target_component_id=groups[dst['mode_id']],
                        path_available=True, full_current_connection_verified=False)

        chain, clock, previous = [], 0., initial
        for order, op in enumerate(ops, 1):
            transfer = link(op['incoming_air_path'], previous, op)
            pending.append(dict(transfer, robot_id=robot))
            clock += transfer['duration_s']
            times = op['process']['time_s']
            duration = times[-1] - times[0]
            row = dict(task_id=op['task_id'], seam_id=op['task_id'], robot_id=robot,
                       mode_id=op['mode_id'], tool_symbol=op['tool_symbol'], transfer=transfer,
                       process_start_s=clock, process_end_s=clock + duration, processing_duration_s=duration,
                       whole_process_reachable=True, current_joint_verified=False)
            chain.append(row)
            assignments.append(dict(row, order=order, processing_status='已有沿胶可达路线',
                                    transfer_status='换臂后待共同时间核验'))
            previous = op
            clock += duration
        final = new_exits[robot]
        if final['task_id'] != previous['task_id']:
            raise ValueError('Exit does not follow the final task')
        exit_link = link(final['path'], previous, initial)
        exits.append(dict(exit_link, robot_id=robot, task_id=previous['task_id'],
                          status='retained_exit_path_pending_joint'))
        updated['robot_chains'][robot] = chain
        updated['robot_estimated_completion_s'][robot] = clock
        updated['robot_estimated_complete_cycle_s'][robot] = clock + exit_link['duration_s']

    aid = fingerprint(dict(profile=components['profile_id'], assignments=assignments, constraint=constraint))
    if aid == components['assignment_id']:
        raise ValueError('Transfer did not create a new allocation')
    updated.update(assignment_id=aid, run_id=uuid4().hex, accepted=False, joint_verified=False,
                   pending_connections=pending, pending_final_exits=exits, final_exit_path_available_count=len(exits),
                   unconnected_component_pairs=[], assigned_task_count=len(assignments),
                   estimated_process_chain_makespan_s=max(updated['robot_estimated_completion_s'].values()),
                   estimated_complete_cycle_makespan_s=max(updated['robot_estimated_complete_cycle_s'].values()))
    for key in ('directed_route_search','joint_sequence_refinement_moves', 'initial_chain_score', 'refined_chain_score', 'timed_pair_feedback'):
        updated.pop(key, None)
    if 'deferred_disconnected_mode_options' in updated:
        updated['deferred_disconnected_mode_options'] = [x for x in updated['deferred_disconnected_mode_options']
                                                          if x['mode_id'] != mode['mode_id']]
    return updated, assignments, list(paths.values())
