"""Use actual shortcut counterexamples to request new contact-guided poses."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter


def recover_failed_air_span(station,components,execution,proposal,source,modes,cache,progress,*,deadline_s,motion_settings):
    from shared_route_common_time import fingerprint
    from paper_cooperative_runtime import read,save
    from paper_air_feedback import connection_callbacks,_physical_tool_groups
    from feedback_ranker import FeedbackRanker
    from air_contact_recovery import plan_contact_air_span
    completion={e['robot_id']:e['time_s']for e in execution['common_clock']['original_events']if e['event_code']=='EXECUTION_END'}
    choices=[];groups_by_robot={}
    for search in proposal['searches']:
        robot=search['robot_id'];opid=search['operation_id']
        path=(next(o['incoming_air_path']for o in components['robot_chains'][robot]if o['task_id']==search['task_id'])
              if search['role']=='incoming_air'else next(o['path']for o in components['final_exits']if o['robot_id']==robot))
        held=execution.get('air_node_waits_s',{}).get(robot,{}).get(opid,{})
        tools=path.get('tool_symbols')or[path['tool_symbol']]*len(path['q7'])
        for edge in search['tested_edges']:
            first,last=edge['first_node'],edge['last_node']
            if(edge['evidence'].get('status')!='actual_collision_or_clearance'
               or edge['projected_time_saving_s']<=0):continue
            if len(set(tools[first:last+1]))!=1:
                if robot not in groups_by_robot:groups_by_robot[robot]=_physical_tool_groups(station,source,robot)
                group=groups_by_robot[robot]
                if any(group[t]!=group[tools[first]]for t in tools[first:last+1]):continue
            choices.append(((-completion[robot],-edge['projected_time_saving_s'],opid,first,last),search,path,held,tools[first],first,last))
    if not choices or perf_counter()>=deadline_s:return dict(changed=False,geometry_queries=0,status='no_serviceable_collision_span')
    profile=station.scenario.profile.to_dict()
    context=fingerprint(dict(profile=profile['profile_id'],physical=station.paper_physical_components,
                             frames={r:p['world_from_base_zero_m']for r,p in profile['robots'].items()}))
    exhausted=0
    for _,search,path,held,tool,first,last in sorted(choices,key=lambda row:row[0]):
        robot=search['robot_id']
        identity=fingerprint(dict(context=context,robot=robot,path=path,first=first,last=last,motion_settings=motion_settings))
        store=Path(cache)/'contact_recovery'/identity;prior_file=store/'driver.json'
        if(store/'candidate.json').exists():
            feedback=dict(status='retained_contact_candidate_requires_full_recheck',changed=False,geometry_queries=0,
                robot_id=robot,operation_id=search['operation_id'],first_node=first,last_node=last,
                candidate_file=str(store/'candidate.json'),exhausted_span_count=exhausted,
                neural_action_ranking=dict(batch_count=0,inference_calls=0,actual_new_batches_only=True))
            return _adopt_candidate(components,execution,proposal,search,path,held,read(store/'candidate.json'),feedback)
        if prior_file.exists():
            prior=read(prior_file)
            if(prior.get('completed_paths')or(prior.get('reverse_frontiers_exhausted')is True
                    and prior.get('initial_frontiers_exhausted')is True)):
                exhausted+=1;continue
        break
    else:return dict(changed=False,geometry_queries=0,status='finite_recovery_spans_exhausted',
                     exhausted_span_count=exhausted,proven_unreachable=False)
    store.mkdir(parents=True,exist_ok=True)
    checkpoint_file=store/'checkpoint.json';checkpoint=read(checkpoint_file)if checkpoint_file.exists()else None
    groups=groups_by_robot.get(robot)or _physical_tool_groups(station,source,robot)
    symbols=[t for t,g in groups.items()if g==groups[tool]]
    remaining=max(0.,deadline_s-perf_counter())
    callbacks=connection_callbacks(station,source,robot,tool,store/'solver',context,
        maximum_queries=400,wall_s=remaining,current_along_qualified=True,verified_modes=modes,
        retained_edges=[],physical_tool_symbols=symbols,progress=progress,needs_generation=lambda _:False,
        motion_settings=motion_settings)
    ranker=FeedbackRanker.for_station(Path(__file__).with_name('neural_feedback')/'air_feedback_ranker.npz',profile,robot)
    progress(dict(stage='air_contact_recovery',robot_id=robot,operation_id=search['operation_id'],
        first_node=first,last_node=last,message=f'{robot} 接触反馈：生成新的关胶中间姿态'))
    def record(row):
        if row.get('stage')=='neural_action_batch_ordered':
            progress(dict(stage='air_contact_recovery_neural',robot_id=robot,
                inference_calls=row['inference_calls'],message=f'{robot} 神经网络排序接触恢复动作'))
    result=plan_contact_air_span(path,first,last,robot_id=robot,profile_id=profile['profile_id'],
        physical_scene=context,callbacks=callbacks,physical_tool_symbols=symbols,ranker=ranker,
        required_separation_m=.001+source.geometry_module.NUMERICAL_GUARD_M+1e-7,
        # These holds were inserted by the scheduler, not commanded process
        # stops. A changed air route may release them; the complete peer-time
        # gate below the caller must recompute any required collision waits.
        checkpoint=checkpoint,on_record=record)
    driver=result['driver'];save(checkpoint_file,driver['resume_checkpoint']);callbacks.persist()
    if ranker.disabled_reason:
        driver['neural_action_ranking']['disabled_reason']=ranker.disabled_reason
    save(store/'driver.json',{k:v for k,v in driver.items()if k!='resume_checkpoint'})
    feedback=dict(status=driver['termination_reason'],changed=False,geometry_queries=callbacks.new_queries(),
        robot_id=robot,operation_id=search['operation_id'],first_node=first,last_node=last,
        checkpoint=str(checkpoint_file),neural_action_ranking=driver['neural_action_ranking'],
        exhausted_span_count=exhausted)
    if not result['candidates']:return feedback
    candidate=min(result['candidates'],key=lambda p:p['time_s'][-1]);save(store/'candidate.json',candidate)
    return _adopt_candidate(components,execution,proposal,search,path,held,candidate,feedback)


def _adopt_candidate(components,execution,proposal,search,path,held,candidate,feedback):
    from sdk_air_shortcut import path_metrics,remap_air_wait_nodes
    robot=search['robot_id'];updated=deepcopy(components)
    if search['role']=='incoming_air':
        next(o for o in updated['robot_chains'][robot]if o['task_id']==search['task_id'])['incoming_air_path']=candidate
    else:next(o for o in updated['final_exits']if o['robot_id']==robot)['path']=candidate
    waits=deepcopy(execution.get('air_node_waits_s',{}))
    retained={str(k)for k in candidate['source_node_indices']if k is not None}
    released={k:v for k,v in held.items()if str(k)not in retained}
    if held:waits[robot][search['operation_id']]=remap_air_wait_nodes(
        {k:v for k,v in held.items()if str(k)in retained},candidate['source_node_indices'])
    updated['start_delay_hints_s']=[deepcopy(execution['start_delays_s'])]
    updated['start_air_node_wait_hints_s']=[waits];updated.pop('start_delay_hint_sources',None)
    change=dict(robot_id=robot,task_id=search['task_id'],role=search['role'],operation_id=search['operation_id'],
        original_path_id=path['proposal_id'],path=candidate,before=path_metrics(path['q7'],path['time_s']),
        after=path_metrics(candidate['q7'],candidate['time_s']),released_scheduler_waits_s=released)
    proposal.update(changed=True,components=updated,air_node_waits_s=waits,changes=[change])
    feedback.update(changed=True,proposed_time_saving_s=change['before']['duration_s']-change['after']['duration_s'],
        released_scheduler_waits_s=released,full_common_clock_repair_required=True)
    return feedback
