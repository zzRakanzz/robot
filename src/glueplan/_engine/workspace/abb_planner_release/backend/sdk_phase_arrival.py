"""Feed actual whole-processing arrival windows back into timed reservations."""
from copy import deepcopy
from heapq import heappop,heappush
from math import ceil,isfinite


def processing_arrival_offsets(events,robot_id,task_id,maximum_extra_s,*,quantum_s=.025):
    """Use opposing phase boundaries as finite arrival candidates, not a time grid."""
    if not isfinite(maximum_extra_s)or maximum_extra_s<0 or not isfinite(quantum_s)or quantum_s<=0:
        raise ValueError('Finite nonnegative slack and positive timing quantum required')
    starts=[e['time_s']for e in events if e['robot_id']==robot_id and
            e.get('seam_id')==task_id and e['event_code']=='DISPENSE_START']
    ends=[e['time_s']for e in events if e['robot_id']==robot_id and
          e.get('seam_id')==task_id and e['event_code']=='DISPENSE_END']
    if len(starts)!=1 or len(ends)!=1 or ends[0]<=starts[0]:
        raise ValueError('One complete directed processing interval is required')
    offsets={0.,maximum_extra_s}
    for event in events:
        if event['robot_id']==robot_id or event['event_code']not in(
                'DISPENSE_START','DISPENSE_END','AIR_MOVE_START','AIR_MOVE_END'):continue
        for boundary in(starts[0],ends[0]):
            extra=ceil((event['time_s']-boundary+quantum_s-1e-9)/quantum_s)*quantum_s
            if 0<=extra<=maximum_extra_s+1e-9:offsets.add(extra)
    return sorted(offsets)


def check_phase_arrivals(events,robot_id,task_id,offsets,*,state_at,pair_check,
        sample_step_s=.025,on_record=lambda _:None,stop=lambda:False,
        processing_only=False,on_observation=lambda _:None):
    """Check processing first, then the actual entry hold and entry movement.

    Own motion uses its original local time and peers use the proposed absolute
    time. New compensating peer holds must begin after this checked interval.
    Local clearance does not admit the rest of the execution.
    """
    if not isfinite(sample_step_s)or sample_step_s<=0:raise ValueError('Positive sampling period required')
    starts=[e['time_s']for e in events if e['robot_id']==robot_id and e.get('seam_id')==task_id and e['event_code']=='DISPENSE_START']
    ends=[e['time_s']for e in events if e['robot_id']==robot_id and e.get('seam_id')==task_id and e['event_code']=='DISPENSE_END']
    if len(starts)!=1 or len(ends)!=1 or ends[0]<=starts[0]:raise ValueError('One complete processing interval required')
    first,last=starts[0],ends[0]
    entries=[e['time_s']for e in events if e['robot_id']==robot_id and e.get('seam_id')==task_id and
        e['event_code']=='PATH_SAMPLE'and not e['glue_on']and e.get('air_source_node_index')==0 and e['time_s']<=first]
    if not entries:raise ValueError('An actual gun-off entry boundary is required')
    begin=max(entries);robots=sorted({e['robot_id']for e in events});peers=[r for r in robots if r!=robot_id]
    observations=[]
    for extra in offsets:
        if not isfinite(extra)or extra<0:raise ValueError('Finite nonnegative arrival offsets required')
        if stop():break
        minimum=None;checked=0;failure=None;pending=False;phase_counts={}
        phases=[('process',first,last,extra,False)]
        if not processing_only:phases.extend([
            ('entry_hold',begin,begin+extra,0.,True),('entry_motion',begin,first,extra,False)])
        for phase,left,right,shift,held in phases:
            count=max(1,ceil((right-left)/sample_step_s));samples={left+(right-left)*i/count for i in range(count+1)}
            if not held:samples.update(e['time_s']for e in events if e['robot_id']==robot_id and left<=e['time_s']<=right)
            samples.update(e['time_s']-shift for e in events if e['robot_id']!=robot_id and left+shift<=e['time_s']<=right+shift)
            for original_time in sorted(samples):
                if stop():pending=True;break
                at=original_time+shift;own=state_at(robot_id,begin if held else original_time)
                for peer in peers:
                    if stop():pending=True;break
                    a,b=sorted((robot_id,peer));states={robot_id:own,peer:state_at(peer,at)}
                    answer=pair_check(a,states[a],b,states[b]);checked+=1;phase_counts[phase]=phase_counts.get(phase,0)+1
                    value=answer['lower_bound_m'];minimum=value if minimum is None else min(minimum,value)
                    record=dict(time_s=at,robot_a=a,robot_b=b,state_a=states[a],state_b=states[b],answer=answer,
                        arrival_check_phase=phase)
                    on_record(record)
                    if answer['status']!='clear':failure=record;pending=answer['status']!='conflict';break
                if failure is not None or pending:break
            if failure is not None or pending:break
        status=('arrival_pending'if pending else failure['arrival_check_phase']+'_conflict'if failure else
                'processing_samples_clear'if processing_only else'arrival_samples_clear')
        observations.append(dict(delay_s=extra,status=status,checked_pairs=checked,
            minimum_lower_bound_m=minimum,witness=failure,phase_checked_pairs=phase_counts,
            sample_step_s=sample_step_s,full_execution_verified=False))
        on_observation(observations[-1])
        if pending:break
    return observations


def propose_processing_arrival_repairs(execution,selected_tasks,*,robot_id,task_id,
        reserved_robot_id,arrival_observations,makespan_bound_s,maximum_seeds=12):
    """Delay entry to an observed usable process slot, then restore a later group.

    The opposing arm keeps moving through the original blocking interval. Its
    compensating waits are placed at actual gun-off nodes after that interval
    and before the selected common-processing tasks. Thus the clocks used by
    the processing-slot observation remain unchanged through that observation.
    Nothing in this module admits an entire clock.
    """
    if type(maximum_seeds)is not int or maximum_seeds<1:raise ValueError('Positive seed budget required')
    if not isfinite(makespan_bound_s):raise ValueError('Finite completion bound required')
    robots=set(execution['start_delays_s']);events=execution['common_clock']['original_events']
    if robot_id==reserved_robot_id or robot_id not in robots or reserved_robot_id not in robots:
        raise ValueError('Two different current execution robots are required')
    active=set(selected_tasks)
    if not active<=robots:raise ValueError('Processing targets must belong to the execution roster')
    if robot_id not in active or reserved_robot_id not in active:return []
    def process_time(robot,task,code):
        matches=[e for e in events if e['robot_id']==robot and e.get('seam_id')==task and e['event_code']==code]
        if len(matches)!=1:raise ValueError('Processing task identity is ambiguous')
        return matches[0]['time_s']
    affected_start=process_time(robot_id,task_id,'DISPENSE_START')
    affected_end=process_time(robot_id,task_id,'DISPENSE_END')
    target_starts={r:process_time(r,t['task_id'],'DISPENSE_START')for r,t in selected_tasks.items()}
    group_in_prefix=affected_start>target_starts[robot_id]+1e-9
    own_gates=[e for e in events if e['robot_id']==robot_id and e.get('seam_id')==task_id and
        e['event_code']=='PATH_SAMPLE'and not e['glue_on']and'air_source_node_index'in e and
        e['time_s']<=affected_start and e['air_source_node_index']==0]
    if not own_gates:return []
    own_gate=max(own_gates,key=lambda e:e['time_s'])
    finishes={e['robot_id']:e['time_s']for e in events if e['event_code']=='EXECUTION_END'}
    if set(finishes)!=robots:raise ValueError('Complete execution endpoints required')
    candidates=[];seen=set()
    for observation in sorted(arrival_observations,key=lambda row:row['delay_s']):
        extra=observation['delay_s']
        if observation['status']!='arrival_samples_clear'or not isfinite(extra)or extra<=0:continue
        own_waits=observation.get('added_node_waits_s',{0:extra})
        entry_nodes={e['air_source_node_index']:e for e in events if e['robot_id']==robot_id and
            e['event_code']=='PATH_SAMPLE'and not e['glue_on']and
            e.get('air_owner_id')==own_gate['air_owner_id']and 'air_source_node_index'in e}
        if (any(type(index)is not int or index not in entry_nodes or not isfinite(value)or value<=0
                for index,value in own_waits.items())or abs(sum(own_waits.values())-extra)>1e-8):
            raise ValueError('Arrival waits must sum to the observed delay on actual entry nodes')
        translated={robot_id}if group_in_prefix else active
        predicted=max(t+(extra if r in translated else 0.)for r,t in finishes.items())
        if predicted>makespan_bound_s+1e-9:continue
        peers=[]if group_in_prefix else sorted(active-{robot_id},key=lambda r:(r!=reserved_robot_id,r))
        choices=[]
        for peer in peers:
            eligible=[e for e in events if e['robot_id']==peer and e['event_code']=='PATH_SAMPLE'and
                not e['glue_on']and'air_source_node_index'in e and
                affected_end+extra<=e['time_s']<=target_starts[peer]+1e-9]
            if not eligible:break
            boundaries=sorted((e for e in eligible if e['air_source_node_index']==0),key=lambda e:-e['time_s'])
            unique=[];keys=set()
            for gate in boundaries+[eligible[-1],eligible[0]]:
                key=gate['air_owner_id'],gate['air_source_node_index']
                if key not in keys:unique.append(gate);keys.add(key)
                if len(unique)>=3:break
            choices.append(unique)
        if len(choices)!=len(peers):continue
        # A small balanced gate frontier retains different physical holds.
        # It is bounded independently of the number of robot combinations.
        zero=(0,)*len(choices);frontier=[(0,zero)];visited={zero};combinations=[]
        while frontier and len(combinations)<maximum_seeds:
            _,indices=heappop(frontier);combinations.append(indices)
            for axis,gates in enumerate(choices):
                nxt=list(indices);nxt[axis]+=1;nxt=tuple(nxt)
                if nxt[axis]<len(gates)and nxt not in visited:
                    visited.add(nxt);heappush(frontier,(sum(nxt),nxt))
        family=[]
        for indices in combinations:
            gates=[choices[i][j]for i,j in enumerate(indices)]
            key=extra,tuple((peer,gate['air_owner_id'],gate['air_source_node_index'])for peer,gate in zip(peers,gates))
            if key in seen:continue
            seen.add(key)
            delays=deepcopy(execution['start_delays_s'])
            waits=deepcopy(execution.get('air_node_waits_s',{}))
            synchronization=[]
            updates=[(robot_id,entry_nodes[index],value)for index,value in own_waits.items()]
            updates.extend((peer,gate,extra)for peer,gate in zip(peers,gates))
            for robot,gate,added in updates:
                local=waits.setdefault(robot,{}).setdefault(gate['air_owner_id'],{})
                index=str(gate['air_source_node_index']);local[index]=local.get(index,0.)+added
                synchronization.append(dict(robot_id=robot,owner_id=gate['air_owner_id'],node_index=int(index),
                    original_time_s=gate['time_s'],added_wait_s=added))
            family.append(dict(type='processing_arrival_feedback',start_delays_s=delays,air_node_waits_s=waits,
                affected_robot_id=robot_id,affected_task_id=task_id,reserved_robot_id=reserved_robot_id,
                selected_tasks=deepcopy(selected_tasks),arrival_observation=deepcopy(observation),
                common_target_shift_s=0. if group_in_prefix else extra,
                group_preserved_in_prefix=group_in_prefix,synchronization_gates=synchronization,
                peer_prefix_preserved_until_s=affected_end+extra,
                predicted_Cmax_s=predicted,
                source_clock_sha256=execution['common_clock'].get('clock_sha256'),
                source_processing_and_air_geometry_unchanged=True,accepted=False,joint_verified=False,
                requires_new_all_pair_check=True))
        candidates.append(family)
    # Preserve different arrival windows rather than spend every slot on the
    # many nearby hold positions belonging to one unsuccessful window.
    result=[]
    while any(candidates)and len(result)<maximum_seeds:
        for family in candidates:
            if family:result.append(family.pop(0))
            if len(result)>=maximum_seeds:break
    return result
