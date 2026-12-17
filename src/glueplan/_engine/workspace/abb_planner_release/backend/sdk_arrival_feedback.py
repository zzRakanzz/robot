"""Actual processing windows and retained-air time labels feed one repair loop."""
from copy import deepcopy
from math import ceil
from time import perf_counter

from compose_current_execution import compose_execution
from shared_route_common_time import _state
from sdk_phase_arrival import (processing_arrival_offsets,check_phase_arrivals,
    propose_processing_arrival_repairs)
from sdk_reserved_air import retime_reserved_air_path


def arrival_feedback_proposals(components,profile,parent,targets,*,makespan_bound_s,
        pair_check,on_record,stop,history=(),on_result=lambda _:None,
        phase_wall_s=45.,air_wall_s=45.):
    """Use both actual conflict sides; preserve every observed processing result.

    A local proposal is checked again by the caller's ordinary hold, coarse,
    and complete-roster gates. No nominal route can become accepted here.
    """
    raw=compose_execution(components,[],profile,start_delays_s=parent['start_delays_s'],
        air_node_waits_s=parent.get('air_node_waits_s',{}),events_only=True)
    events=raw['original_events'];chains={r:c['original_clock_nodes']for r,c in raw['command_chains'].items()}
    finishes={r:c['completion_time_s']for r,c in raw['command_chains'].items()}
    times={r:[e['time_s']for e in nodes]for r,nodes in chains.items()}
    def state(robot,at):return _state(chains[robot],at,times[robot])
    witness=parent['pair_result']['witness'];result=[]
    reference=dict(start_delays_s=parent['start_delays_s'],air_node_waits_s=parent.get('air_node_waits_s',{}),
        common_clock=dict(original_events=events,Cmax_s=raw['Cmax_s'],clock_sha256=parent['clock_sha256']))
    for side,other in(('a','b'),('b','a')):
        if stop():break
        robot=witness['robot_'+side];peer=witness['robot_'+other];task=witness['state_'+side].get('seam_id')
        operations=[o for o in components['robot_chains'][robot]if o['task_id']==task]
        if len(operations)!=1 or robot not in targets or peer not in targets:continue
        operation=operations[0];path=operation['incoming_air_path']
        affected_start=next(e['time_s']for e in events if e['robot_id']==robot and
            e.get('seam_id')==task and e['event_code']=='DISPENSE_START')
        target_start=next(e['time_s']for e in events if e['robot_id']==robot and
            e.get('seam_id')==targets[robot]['task_id']and e['event_code']=='DISPENSE_START')
        # A completed common-processing group stays in the prefix. Only the
        # yielding arm's remaining chain shifts, so another arm finishing at
        # the bound must not erase this arm's real timing slack. Before the
        # group, all active target chains receive the compensating delay.
        translated={robot}if affected_start>target_start+1e-9 else set(targets)
        slack=min(makespan_bound_s-finishes[r]for r in translated)
        if slack<=0:continue
        entry=[e for e in events if e['robot_id']==robot and e.get('seam_id')==task and
            e['event_code']=='PATH_SAMPLE'and e.get('air_source_node_index')==0]
        if len(entry)!=1:continue
        entry=entry[0];begin=entry['time_s'];owner=entry['air_owner_id']
        key=(parent['clock_sha256'],robot,task)
        prior=next((row for row in reversed(history)if
            (row['parent_clock_sha256'],row['robot_id'],row['task_id'])==key and
            abs(row['maximum_extra_s']-slack)<1e-8),None)
        if prior is not None and prior['completed']:
            result.extend(deepcopy(prior.get('proposals',[])));continue
        observed={row['delay_s']:deepcopy(row)for row in (prior or {}).get('processing_observations',[])
            if row['status']!='arrival_pending'}
        report=dict(parent_clock_sha256=key[0],robot_id=robot,task_id=task,maximum_extra_s=slack,
            processing_observations=list(observed.values()),completed=False,full_execution_verified=False)
        def preserve(row=None):
            if row is not None:observed[row['delay_s']]=deepcopy(row)
            report['processing_observations']=[observed[k]for k in sorted(observed)]
            on_result(deepcopy(report))
        offsets=processing_arrival_offsets(events,robot,task,slack)
        deadline=perf_counter()+phase_wall_s
        check_phase_arrivals(events,robot,task,[x for x in offsets if x not in observed],
            state_at=state,pair_check=pair_check,on_record=on_record,processing_only=True,
            stop=lambda:stop()or perf_counter()>=deadline,on_observation=preserve)
        goals=[k for k,row in observed.items()if row['status']=='processing_samples_clear'and k>0]
        phase_complete=all(k in observed and observed[k]['status']!='arrival_pending'for k in offsets)
        if not goals:
            report['completed']=phase_complete;preserve();continue
        deadline=perf_counter()+air_wall_s
        if parent.get('air_node_waits_s',{}).get(robot,{}).get(owner):
            # An entry already containing waits is evaluated on its actual
            # timed chain. Its old waits may not be relocated implicitly.
            local=check_phase_arrivals(events,robot,task,goals,state_at=state,pair_check=pair_check,
                on_record=on_record,stop=lambda:stop()or perf_counter()>=deadline)
            arrivals=[row for row in local if row['status']=='arrival_samples_clear']
            report['entry_observations']=local
            complete=len(local)==len(goals)and all(row['status']!='arrival_pending'for row in local)
        else:
            peers=[r for r in profile.robot_ids if r!=robot]
            def segment(node,left,right,extra,held):
                count=max(1,ceil((right-left)/.1))
                samples={left+(right-left)*i/count for i in range(count+1)}
                samples.update(e['time_s']-begin-extra for e in events if e['robot_id']!=robot and
                    begin+left+extra<=e['time_s']<=begin+right+extra)
                for local in sorted(samples):
                    if stop()or perf_counter()>=deadline:return 'pending'
                    at=begin+local+extra;own=state(robot,begin+(path['time_s'][node]if held else local))
                    for other_robot in peers:
                        if stop()or perf_counter()>=deadline:return 'pending'
                        a,b=sorted((robot,other_robot));states={robot:own,other_robot:state(other_robot,at)}
                        answer=pair_check(a,states[a],b,states[b])
                        on_record(dict(time_s=at,robot_a=a,robot_b=b,state_a=states[a],state_b=states[b],
                            answer=answer,arrival_check_phase='retained_air_time_label'))
                        if answer['status']!='clear':return answer['status']
                return 'clear'
            retimed=retime_reserved_air_path(path['time_s'],offsets,goals,
                check_motion=lambda node,extra:segment(node,path['time_s'][node],path['time_s'][node+1],extra,False),
                check_hold=lambda node,a,b:segment(node,path['time_s'][node]+a,path['time_s'][node]+b,0.,True),
                stop=lambda:stop()or perf_counter()>=deadline)
            report['retiming']=retimed;complete=retimed['status']!='retiming_pending'
            arrivals=[dict(retimed,status='arrival_samples_clear',entry_sample_step_s=.1)]if retimed['status']=='air_retiming_samples_clear'else[]
        preserve()
        proposals=propose_processing_arrival_repairs(reference,targets,robot_id=robot,task_id=task,
            reserved_robot_id=peer,arrival_observations=arrivals,makespan_bound_s=makespan_bound_s,maximum_seeds=4)
        for proposal in proposals:
            proposal['repair_source']=dict(type='processing_window_retained_air_feedback',
                actual_parent_clock_sha256=parent['clock_sha256'],actual_counterexample=deepcopy(witness),
                yielding_robot=robot,reserved_robot=peer,affected_task_id=task,
                common_target_shift_s=proposal['common_target_shift_s'],
                synchronization_gates=proposal['synchronization_gates'],
                processing_observation=deepcopy(observed[proposal['arrival_observation']['delay_s']]),
                air_arrival_observation=deepcopy(proposal['arrival_observation']),
                unchanged_processing_and_original_air_segments=True,full_roster_pairs_required=True)
        report.update(proposals=deepcopy(proposals),completed=phase_complete and complete);preserve()
        result.extend(proposals)
    return result
