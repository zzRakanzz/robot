"""Compose retained motions and solved bridges on one four-arm clock."""
from shared_route_common_time import build_common_clock, fingerprint, motion_path_id
from math import isfinite


def compose_execution(components, bridge_results, profile, *, start_delays_s=None,
                      air_node_waits_s=None,screening_only=False,events_only=False,rejection_curves=False,
                      wait_events_only=False):
    """Preserve the original process order and gun-off transfers.

    The output is a motion proposal for common-time interference calculation.
    Missing bridges remain explicit; a gap is never replaced by a straight line.
    """
    bridges = {r['bridge_id']:r for r in bridge_results}
    missing = []
    for operations in components['robot_chains'].values():
        for operation in operations:
            bid = operation.get('incoming_bridge_id')
            if bid is not None and (bid not in bridges or not (
                    bridges[bid].get('body_self_verified') is True or
                    bridges[bid].get('bridge_component_connected') is True)):
                missing.append(bid)
    for final in components['final_exits']:
        bid=final.get('bridge_id')
        if final.get('path') is None and bid is not None and (bid not in bridges or not (
                bridges[bid].get('body_self_verified') is True or
                bridges[bid].get('bridge_component_connected') is True)):
            missing.append(bid)
    if missing:
        return dict(status='pending_air_connections',missing_bridge_ids=missing,
                    accepted=False,joint_verified=False,common_clock=None)

    delays = start_delays_s or {}
    air_waits = {}
    requested_air_waits = set()
    for robot,owners in (air_node_waits_s or {}).items():
        if robot not in components['robot_chains']:
            raise ValueError('Air wait robot is not in this execution: '+robot)
        for owner,values in owners.items():
            for index,seconds in values.items():
                if str(index)!=str(int(index)) or int(index)<0 or not isfinite(seconds) or seconds<0:
                    raise ValueError('Air wait requires an original nonnegative node index and finite seconds')
                if seconds:
                    key=(robot,owner,int(index))
                    requested_air_waits.add(key)
                    air_waits.setdefault(robot,{}).setdefault(owner,{})[str(int(index))]=float(seconds)
    applied_air_waits = set()
    pd = profile.to_dict()
    chains = {}
    exits = {r['robot_id']:r for r in components['final_exits']}
    event_sequence = 0
    selected_bridge_paths = []
    for robot,operations in components['robot_chains'].items():
        nodes = []
        current_time = 0.
        current_q = list(profile.initial_q7(robot))
        current_tool = pd['robots'][robot]['source_initial_tool_symbol']
        operation_index = -1

        def emit(q,tool,gun,phase,owner,event,task=None,**metadata):
            nonlocal event_sequence
            event_sequence += 1
            nodes.append(dict(time_s=current_time,q7=list(q),tool_symbol=tool,
                glue_on=gun,phase=phase,owner_id=owner,seam_id=task,
                operation_index=operation_index,
                event_code=event,sequence=event_sequence,real_gun_io_observed=False,**metadata))

        def air(path,phase,owner,task):
            nonlocal current_q,current_time,current_tool
            poses,times = path['q7'],path['time_s']
            if list(poses[0]) != current_q:
                raise ValueError('Air path does not start at actual preceding motion: '+owner)
            tools = path.get('tool_symbols') or [path['tool_symbol']]*len(poses)
            emit(current_q,current_tool,False,phase,owner,'AIR_MOVE_START',task)
            emit(current_q,current_tool,False,phase,owner,'MOTION_START',task)
            offset = current_time
            accumulated_wait = 0.
            for i,(pose,time_s,tool) in enumerate(zip(poses,times,tools)):
                current_time = offset+time_s-times[0]+accumulated_wait
                metadata=dict(air_owner_id=owner,air_source_node_index=i,
                              air_source_time_s=time_s-times[0])
                if tool != current_tool:
                    emit(pose,tool,False,phase,owner,'NOZZLE_SELECT',task,**metadata)
                emit(pose,tool,False,phase,owner,'PATH_SAMPLE',task,**metadata)
                current_q,current_tool = list(pose),tool
                waiting = air_waits.get(robot,{}).get(owner,{}).get(str(i),0.)
                if waiting:
                    applied_air_waits.add((robot,owner,i))
                    wait_owner='air_wait:'+owner+':'+str(i)
                    emit(pose,tool,False,phase,owner,'MOTION_END',task,**metadata)
                    emit(pose,tool,False,'hold',wait_owner,'WAIT_START',task,**metadata)
                    accumulated_wait += waiting
                    current_time += waiting
                    emit(pose,tool,False,'hold',wait_owner,'WAIT_END',task,**metadata)
                    # Resume the original segment; neither its endpoints nor
                    # its duration changes.  No wait is inserted in process().
                    emit(pose,tool,False,phase,owner,'MOTION_START',task,**metadata)
            emit(current_q,current_tool,False,phase,owner,'MOTION_END',task)
            emit(current_q,current_tool,False,phase,owner,'AIR_MOVE_END',task)

        emit(current_q,current_tool,False,'hold','@initial:'+robot,'EXECUTION_START')
        delay = delays.get(robot,0.)
        if delay:
            emit(current_q,current_tool,False,'hold','@initial:'+robot,'WAIT_START')
            current_time += delay
            emit(current_q,current_tool,False,'hold','@initial:'+robot,'WAIT_END')
        previous_task = None
        for index,operation in enumerate(operations):
            operation_index = index
            task = operation['task_id']
            path = operation.get('incoming_air_path')
            if path is None:
                path = bridges[operation['incoming_bridge_id']]
                selected_bridge_paths.append(motion_path_id(robot,path))
            air(path,'approach' if index == 0 else 'transfer','air:'+robot+':'+task,task)
            if previous_task is not None:
                emit(current_q,current_tool,False,'hold','task:'+previous_task,'TASK_COMPLETE',previous_task)
            process = operation['process']
            if current_q != list(process['q7'][0]):
                raise ValueError('Transfer and processing endpoints differ: '+task)
            current_tool = operation['tool_symbol']
            owner = operation['mode_id']
            emit(current_q,current_tool,False,'hold',owner,'NOZZLE_SELECT',task)
            emit(current_q,current_tool,True,'process',owner,'DISPENSE_ON',task)
            emit(current_q,current_tool,True,'process',owner,'DISPENSE_START',task)
            emit(current_q,current_tool,True,'process',owner,'MOTION_START',task)
            offset = current_time
            for q,time_s in zip(process['q7'],process['time_s']):
                current_time = offset+time_s-process['time_s'][0]
                current_q = list(q)
                emit(q,current_tool,True,'process',owner,'PATH_SAMPLE',task)
            emit(current_q,current_tool,True,'process',owner,'MOTION_END',task)
            emit(current_q,current_tool,True,'process',owner,'DISPENSE_END',task)
            emit(current_q,current_tool,False,'hold',owner,'DISPENSE_OFF',task)
            previous_task = task
        if operations:
            final_row=exits.get(robot,{})
            final = final_row.get('path')
            if final is None and final_row.get('bridge_id') in bridges:
                final=bridges[final_row['bridge_id']]
                selected_bridge_paths.append(motion_path_id(robot,final))
            if final is None:
                return dict(status='pending_final_exit',robot_id=robot,
                            accepted=False,joint_verified=False,common_clock=None)
            air(final,'exit','exit:'+robot,previous_task)
            emit(current_q,current_tool,False,'hold','task:'+previous_task,'TASK_COMPLETE',previous_task)
        emit(current_q,current_tool,False,'hold','@terminal:'+robot,'EXECUTION_END')
        chains[robot] = dict(original_clock_nodes=nodes,completion_time_s=current_time,
                             terminal_hold=dict(from_s=current_time,q7=current_q,tool_symbol=current_tool))
    if requested_air_waits!=applied_air_waits:
        raise ValueError('Air wait does not identify an actual gun-off path node: '+str(requested_air_waits-applied_air_waits))
    cmax = max(c['completion_time_s'] for c in chains.values())
    for chain in chains.values():
        chain['terminal_hold']['until_s'] = cmax
    ordered = sorted((node for chain in chains.values() for node in chain['original_clock_nodes']),
                     key=lambda node:(node['time_s'],node['sequence']))
    for sequence,node in enumerate(ordered,1):
        node['sequence'] = sequence
    if events_only or wait_events_only:
        # The temporal policy reads every pose from the chains, but only
        # needs wait boundaries in the separate, flattened event list.
        original_events=[dict(robot_id=robot,**node)for robot in sorted(chains)
            for node in chains[robot]['original_clock_nodes']
            if not wait_events_only or node['event_code'] in ('WAIT_START','WAIT_END')]
        return dict(status='original_event_time_curves',original_events=original_events,
            command_chains=chains,Cmax_s=cmax,profile_id=profile.profile_id,
            execution_component_run_id=components['run_id'],
            selected_bridge_path_ids=sorted(selected_bridge_paths),
            accepted=False,joint_verified=False)
    assignment = dict(robot_chains=chains,objectives=dict(Cmax_s=cmax),
                      command_clock_sha256=fingerprint(chains))
    assignment['assignment_id'] = fingerprint(assignment)
    request = dict(schema='shared_route_master_common_time_request/v1',profile_id=profile.profile_id,
                   shared_profile=pd,assignment=assignment,assignment_id=assignment['assignment_id'])
    request['request_sha256'] = fingerprint(request)
    sampling=dict(maximum_period_s=.1,maximum_joint_step_rad=.04,maximum_rail_step_m=.016) if screening_only else {}
    if rejection_curves:
        if not screening_only:
            raise ValueError('Rejection curves cannot be used as a full clock')
        sampling['rejection_curves']=True
    clock = build_common_clock(request,profile,**sampling)
    return dict(status='common_time_interference_pending',common_clock=clock,native_request=request,screening_only=screening_only,
                start_delays_s=delays,air_node_waits_s=air_waits,
                selected_bridge_path_ids=sorted(selected_bridge_paths),
                accepted=False,joint_verified=False,execution_component_run_id=components['run_id'],
                static_sampling_completion_required=True,
                final_exit_included=True,per_task_initial_reset=False,
                original_processing_nodes_preserved=True,original_motion_segment_times_preserved=True)


