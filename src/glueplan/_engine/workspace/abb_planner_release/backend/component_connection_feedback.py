"""Generic current-graph wrapper around the actual reverse multifront kernel.

No paths, robot/task names, CAD, fixed rail range or collision answer is stored
here. The caller supplies current geometry callbacks and one shared budget.
"""
from copy import deepcopy
import numpy as np
from prepare_frontier_inputs import prepare_frontier_inputs,prepare_initial_frontiers
from multi_frontier_connection import connect_multiple_frontiers
from reverse_multi_frontier_connection import connect_reverse_frontiers,kernel_request_sha256,FRONTIER_SERVICE_POLICY,COLLISION_FEEDBACK_POLICY
from component_frontier_join import nearest_untried_pair
from contact_learning_feedback import retain_action_feedback


class ReplayMiss(RuntimeError):
    """An exact frozen observation is unavailable; never means clear/collision."""
    def __init__(self,scope,query):
        self.scope,self.query=scope,deepcopy(query)
        super().__init__('Exact replay observation unavailable: '+scope)


def plan_component_connection(retained_edges,request,*,frontier_records,
        axis_limits,axis_speeds,axis_resolution,physical_tool_symbols,
        observe,edge_check,part_transforms_at,tcp_at,contact_models,budget,
        air_speed_m_s,proposal_required_separation_m,retained_contact_models=(),
        maximum_target_seeds=8,maximum_frontier_expansions=24,
        on_record=lambda row:None,resume_checkpoint=None,action_ranker=None):
    """Return actual safe edges and a directed complete path, or pending.

    request: bridge_id, robot_id, tool_symbol, source_q7 (registered initial),
      target_q7 (unchanged process endpoint), source/target_tool_symbol,
      profile_id and physical_scene.
    frontier_records: genuine safe-frontier q7 records with evidence source.
    physical_tool_symbols: same full CAD+effective mount group, established by
      the caller from current assets; outlet names alone are not equivalence.
    observe(q): actual point receipt; edge_check(a,b,**slice): original full
      directed edge receipt with timing and all required sample references.
    contact_models(witness): finite models from actual pair observations.
    part_transforms_at(q,pair,body_shift_m): actual rigid part transforms.
    budget(): shared remaining query/wall/diagnostic budget for the whole call.

    No raw geometry API is called by this wrapper. Unknown replay callbacks
    raise ReplayMiss. Their partial safe edges remain available, not accepted.
    """
    needed=('bridge_id','robot_id','tool_symbol','source_q7','target_q7',
            'source_tool_symbol','target_tool_symbol','profile_id','physical_scene','frontier_service_policy_id','collision_feedback_policy_id')
    if any(k not in request for k in needed):raise ValueError('Missing current connection binding')
    if request['frontier_service_policy_id']!=FRONTIER_SERVICE_POLICY:raise ValueError('Frontier service policy changed')
    if request['collision_feedback_policy_id']!=COLLISION_FEEDBACK_POLICY:raise ValueError('Collision feedback policy changed')
    if request['tool_symbol']not in physical_tool_symbols:raise ValueError('Selected outlet absent from current physical tool group')
    binding={k:deepcopy(request[k])for k in needed}
    stable_binding={k:v for k,v in binding.items()if k!='bridge_id'}
    stable_binding.update(axis_limits=np.asarray(axis_limits).tolist(),axis_speeds=list(axis_speeds),
        axis_resolution=list(axis_resolution),physical_tool_symbols=sorted(physical_tool_symbols),
        air_speed_m_s=float(air_speed_m_s),proposal_required_separation_m=float(proposal_required_separation_m),
        maximum_target_seeds=int(maximum_target_seeds),maximum_frontier_expansions=int(maximum_frontier_expansions))
    if resume_checkpoint is not None:
        if resume_checkpoint.get('schema')!='current_component_search_checkpoint/v2' or resume_checkpoint['binding']!=stable_binding:
            raise ValueError('Component checkpoint scene/profile/tool/endpoints or motion bounds changed')
        kernel_request=resume_checkpoint['kernel_request']
        pool_meta=deepcopy(resume_checkpoint['frontier_preparation'])
        search_state=resume_checkpoint['search_state']
        if(search_state.get('schema')!='reverse_multifront_search_state/v2'or
            search_state['request_sha256']!=kernel_request_sha256(kernel_request)):
            raise ValueError('Component checkpoint exact kernel request changed')
        pending_fronts=deepcopy(resume_checkpoint.get('pending_initial_frontiers',[]))
        # A deferred, already-prepared list wins over newly ranked suggestions.
        if not pending_fronts and frontier_records:
            additions,rejected,_,source_cost=prepare_initial_frontiers(retained_edges,request,
                frontier_records=frontier_records,axis_limits=axis_limits,physical_tool_symbols=physical_tool_symbols)
            known={tuple(f['q7'])for f in kernel_request['initial_frontier_targets']}
            for f in additions:
                if tuple(f['q7'])in known:continue
                f=deepcopy(f);f['frontier_id']='initial_frontier:'+str(len(kernel_request['initial_frontier_targets'])+len(pending_fronts))
                pending_fronts.append(f);known.add(tuple(f['q7']))
            pool_meta['additional_initial_frontier_preparation']=dict(source_component_node_count=len(source_cost),
                prepared_addition_count=len(pending_fronts),rejected_frontier_records=rejected,
                original_target_seeds_preserved=True)
    else:
        pool=prepare_frontier_inputs(retained_edges,request,frontier_records=frontier_records,
          axis_limits=axis_limits,axis_speeds=axis_speeds,axis_resolution=axis_resolution,
          physical_tool_symbols=physical_tool_symbols,maximum_target_seeds=maximum_target_seeds)
        if not pool['initial_frontier_targets']:
            return dict(schema='reverse_multifront_component_feedback/v1',status='pending',
              termination_reason=pool['status'],binding=binding,completed_paths=[],verified_edges=[],
              joint_verified=False,accepted=False,frontier_preparation=pool,resume_checkpoint=None,
              new_direct_failures=[],initial_frontier_sources=[],learned_controller_called=False,
              neural_action_ranking=dict(batch_count=0,inference_calls=0,model_sha256s=[],
                  actual_new_batches_only=True,pending_lists_reordered=False))
        for i,f in enumerate(pool['initial_frontier_targets']):f['frontier_id']='initial_frontier:'+str(i)
        for i,s in enumerate(pool['seed_frontiers']):s['seed_id']='target_side:'+str(i)
        pool_meta={k:v for k,v in pool.items()if k not in('initial_frontier_targets','seed_frontiers')}
        search_state=None
        pending_fronts=[]
    # These are the real same-graph prefix/tail records, not successful output.
    if resume_checkpoint is None:
        kernel_request=dict(robot_id=request['robot_id'],tool_symbol=request['tool_symbol'],
          profile_id=request['profile_id'],physical_scene=request['physical_scene'],
          frontier_service_policy_id=request['frontier_service_policy_id'],
          collision_feedback_policy_id=request['collision_feedback_policy_id'],
          axis_resolution=list(axis_resolution),axis_limits=np.asarray(axis_limits).tolist(),
          axis_speeds=list(axis_speeds),air_speed_m_s=float(air_speed_m_s),
          proposal_required_separation_m=float(proposal_required_separation_m),
          retained_contact_models=deepcopy(list(retained_contact_models)),
          seed_frontiers=pool['seed_frontiers'],initial_frontier_targets=pool['initial_frontier_targets'],
          registered_initial_q7=deepcopy(request['source_q7']),original_target_q7=deepcopy(request['target_q7']),
          maximum_frontier_expansions=int(maximum_frontier_expansions))
    verified=[];seen=set();events=[];miss=None
    def available():return miss is None and budget()
    def observed(q):
        nonlocal miss
        if not available():return dict(valid=False,q7=list(q),reason='budget_pending')
        try:return observe(q)
        except ReplayMiss as error:
            miss=dict(scope=error.scope,query=error.query)
            return dict(valid=False,q7=list(q),reason='budget_pending')
    def checked(a,b,**kwargs):
        nonlocal miss
        if not available():return dict(valid=False,reason='budget_pending',duration_s=0.)
        try:answer=edge_check(a,b,**kwargs)
        except ReplayMiss as error:
            miss=dict(scope=error.scope,query=error.query)
            return dict(valid=False,reason='budget_pending',duration_s=0.)
        if answer.get('valid'):
            key=(tuple(a),tuple(b),float(answer['duration_s']))
            if key not in seen:
                seen.add(key)
                samples=answer.get('sampled_q7')or[list(a),list(b)]
                times=answer.get('sampled_time_s')or[0.,float(answer['duration_s'])]
                verified.append(dict(robot_id=request['robot_id'],q7=samples,time_s=times,
                  tool_symbols=[request['tool_symbol']]*len(samples),glue_on=[False]*len(samples),
                  receipt=deepcopy(answer),body_self_verified=True,joint_verified=False,accepted=False))
        return answer
    def models(witness):
        nonlocal miss
        try:return contact_models(witness)
        except ReplayMiss as error:
            miss=dict(scope=error.scope,query=error.query);return []
    def value(model,q):
        transforms=part_transforms_at(q,model['pair'],float(model.get('body_shift_m',0.)))
        A=np.asarray(transforms[model['pair'][0]],float)
        first=A[:3,:3]@np.asarray(model['local_point_a'])+A[:3,3]
        if model.get('local_point_b')is not None:
            B=np.asarray(transforms[model['pair'][1]],float)
            second=B[:3,:3]@np.asarray(model['local_point_b'])+B[:3,3]
        else:second=np.asarray(model['body_point_world'])
        return float((first-second)@np.asarray(model['normal_world']))
    prior=resume_checkpoint or{}
    learning={}
    for row in prior.get('learning_feedback',[]):retain_action_feedback(learning,row)
    def record(row):
        if row.get('stage')=='contact_action_learning_feedback':retain_action_feedback(learning,row)
        events.append(deepcopy(row));on_record(row)
    forward_request=deepcopy(prior.get('initial_side_request'))
    if forward_request is None:
        initial=deepcopy(request['source_q7'])
        seeds=[dict(seed_id='initial_side_seed:0',q7=initial,initial_path_cost_s=0.,
            initial_path_reference=dict(q7=[initial],time_s=[0.],source_slices=[]))]
        for front in kernel_request['initial_frontier_targets']:
            if front['q7']==initial:continue
            seeds.append(dict(seed_id='initial_side_seed:'+str(len(seeds)),q7=deepcopy(front['q7']),
                initial_path_cost_s=front['initial_path_cost_s'],initial_path_reference=deepcopy(front['registered_initial_path'])))
        forward_request={k:deepcopy(kernel_request[k])for k in('robot_id','tool_symbol','profile_id','physical_scene','axis_resolution',
            'axis_limits','axis_speeds','air_speed_m_s','proposal_required_separation_m','retained_contact_models','registered_initial_q7','maximum_frontier_expansions')}
        forward_request.update(seed_frontiers=seeds,target_q7=deepcopy(request['target_q7']))
    forward_state=prior.get('initial_side_search_state')
    rejoin_turn=True if resume_checkpoint is None else prior['nearest_rejoin_turn']
    side=prior.get('next_search_side','initial'if resume_checkpoint is not None else'reverse')
    reverse_exhausted=bool(prior.get('reverse_frontiers_exhausted',False));forward_exhausted=bool(prior.get('initial_frontiers_exhausted',False))
    rounds_left=int(maximum_frontier_expansions);services=[];new_direct_failures=[];forward_result=None
    result=dict(status='pending',completed_paths=[],termination_reason='query_wall_or_surface_budget_pending',
        new_direct_failures=[])
    while rounds_left>0 and available():
        if reverse_exhausted and pending_fronts:reverse_exhausted=False
        if reverse_exhausted and search_state is not None:
            if nearest_untried_pair(kernel_request['initial_frontier_targets']+pending_fronts,
                    search_state['nodes'],search_state['expansions'],axis_speeds)is not None:
                reverse_exhausted=False;rejoin_turn=True
        if reverse_exhausted and forward_exhausted:break
        if side=='initial'and forward_exhausted:side='reverse'
        elif side=='reverse'and reverse_exhausted:side='initial'
        serviced=side;side='reverse'if serviced=='initial'else'initial'
        if serviced=='initial':
            forward_result=connect_multiple_frontiers(forward_request,observe=observed,edge_check=checked,
                contact_models=models,contact_value=value,tcp_at=tcp_at,budget_available=available,on_record=record,
                resume_state=forward_state,maximum_selection_rounds=1,action_ranker=action_ranker)
            forward_state=forward_result.pop('resume_state');used=forward_result['selection_rounds_this_call']
            forward_exhausted=forward_result['termination_reason']in('finite_queued_frontiers_exhausted','actual_target_reached_pending_reverse_finish')
            known={tuple(f['q7'])for f in kernel_request['initial_frontier_targets']+pending_fronts}
            component_scope=next((f['frontier_source']['component_id']for f in kernel_request['initial_frontier_targets']
                if isinstance(f.get('frontier_source'),dict)and'component_id'in f['frontier_source']),kernel_request_sha256(stable_binding))
            for front in forward_result.pop('qualified_initial_frontiers'):
                if tuple(front['q7'])in known:continue
                front=deepcopy(front);front['frontier_id']='initial_frontier:'+str(len(kernel_request['initial_frontier_targets'])+len(pending_fronts))
                front['frontier_source'].update(kind='whole_rechecked_initial_side_growth',component_id=component_scope,
                    scoped_frontier_key=kernel_request_sha256([component_scope,front['q7']]))
                pending_fronts.append(front);known.add(tuple(front['q7']));reverse_exhausted=False
        else:
            preferred=None
            if rejoin_turn and search_state is not None:
                preferred=nearest_untried_pair(kernel_request['initial_frontier_targets']+pending_fronts,
                    search_state['nodes'],search_state['expansions'],axis_speeds)
            result=connect_reverse_frontiers(kernel_request,observe=observed,edge_check=checked,
                preferred_frontier_pair=preferred,
                contact_models=models,contact_value=value,tcp_at=tcp_at,budget_available=available,on_record=record,
                resume_state=search_state,additional_initial_frontiers=pending_fronts,maximum_selection_rounds=1,action_ranker=action_ranker)
            search_state=result.pop('resume_state');kernel_request=result.pop('updated_kernel_request');pending_fronts=result.pop('pending_initial_frontiers')
            used=result['selection_rounds_this_call'];new_direct_failures.extend(result['new_direct_failures'])
            if result['new_frontier_selections_this_call']:
                rejoin_turn=not rejoin_turn
            reverse_exhausted=result['termination_reason']=='finite_queued_frontiers_exhausted'
        rounds_left-=used;services.append(dict(side=serviced,selection_rounds=used,remaining_selection_rounds=rounds_left))
        if result['completed_paths']or not available():break
    if not any(row['side']=='reverse'for row in services):
        result.update(expansions=deepcopy(search_state['expansions'])if search_state is not None else[],
            all_frontiers=deepcopy(search_state['nodes'])if search_state is not None else[],
            new_tree_edges=deepcopy(search_state['new_edges'])if search_state is not None else[])
    if search_state is None and not result['completed_paths']:
        # A fresh call with no available budget still freezes the original
        # reverse roots; no point or edge callback is entered by that kernel.
        empty=connect_reverse_frontiers(kernel_request,observe=observed,edge_check=checked,contact_models=models,contact_value=value,
            preferred_frontier_pair=None,
            tcp_at=tcp_at,budget_available=lambda:False,on_record=record,maximum_selection_rounds=0)
        search_state=empty['resume_state']
    state=search_state
    checkpoint=None if result['completed_paths']else dict(schema='current_component_search_checkpoint/v2',
        binding=stable_binding,kernel_request=deepcopy(kernel_request),search_state=state,frontier_preparation=pool_meta,
        pending_initial_frontiers=deepcopy(pending_fronts),initial_side_request=forward_request,initial_side_search_state=forward_state,
        learning_feedback=deepcopy(list(learning.values())),
        next_search_side=side,reverse_frontiers_exhausted=reverse_exhausted,initial_frontiers_exhausted=forward_exhausted,nearest_rejoin_turn=rejoin_turn)
    result.update(new_direct_failures=new_direct_failures,initial_side_search=forward_result,
        side_service_rounds=services,next_search_side=side,total_selection_rounds_this_call=int(maximum_frontier_expansions)-rounds_left,
        bidirectional_budget_policy='alternate complete frontier rounds within the original shared boolean budget; unused rounds remain available',
        edge_resume_policy='actual pending proof retained; same endpoints/timing rechecked using exact callback cache')
    if not result['completed_paths']and not available():result['termination_reason']='query_wall_or_surface_budget_pending'
    if (not result['completed_paths']and result['termination_reason']=='finite_queued_frontiers_exhausted'
            and not(reverse_exhausted and forward_exhausted)):
        result['termination_reason']='other_search_side_or_new_frontiers_pending'
    if miss is not None:result['termination_reason']='replay_miss'
    ranking_events=[row for row in events if row.get('stage')=='neural_action_batch_ordered']
    ranking_calls=sum(row['inference_calls']for row in ranking_events)
    result.update(learned_controller_called=ranking_calls>0,neural_action_ranking=dict(batch_count=len(ranking_events),
        inference_calls=ranking_calls,model_sha256s=sorted({row['model_sha256']for row in ranking_events}),
        actual_new_batches_only=True,pending_lists_reordered=False))
    result.update(schema='reverse_multifront_component_feedback/v1',binding=binding,
       verified_edges=verified,replay_miss=miss,events=events,
       learning_feedback=deepcopy(list(learning.values())),
       frontier_preparation=pool_meta,
       initial_frontier_count=len(kernel_request['initial_frontier_targets']),target_seed_count=len(kernel_request['seed_frontiers']),
       initial_frontier_sources=[f.get('frontier_source')for f in kernel_request['initial_frontier_targets']],
       resume_checkpoint=checkpoint,resumed_checkpoint=resume_checkpoint is not None,
       reverse_frontiers_exhausted=reverse_exhausted,initial_frontiers_exhausted=forward_exhausted,
       physical_tool_symbols=list(physical_tool_symbols),single_shared_budget=True,
       joint_verified=False,accepted=False,original_process_curve_changed=False,
       full_kernel_used='initial-side connect_multiple_frontiers plus original reverse connect_reverse_frontiers and directed finish')
    return result
