"""Reachability-first allocation; retain unchanged paths and complete changed links."""
from pathlib import Path
from source_contract import input_backend
from hashlib import sha256
from uuid import uuid4
from time import perf_counter
from math import radians, isfinite
from numbers import Real
import csv,json,re
from cross_side_constraint import resolve_policy,evaluate_owner
from coupled_task_allocation import plan_reachable_tasks,expand_retained_transfer_graph
from route_reuse_components import physical_components,task_reference,deferred_tasks
from static_body_self_equivalence import resource_reference,qualified_auxiliary_paths

ID='paper_closed_loop_shared'
PRIORITY_ID='paper_prioritized_reservations'
NAME='跨层核验反馈闭环协同规划'
PLANNERS={ID:NAME,PRIORITY_ID:'时序先验增量协同规划'}
SCHEMA='paper_closed_loop_shared_result/v1'
SETTINGS=dict(coverage_policy='maximize_coverage',region_padding_m=.15,rail_speed_m_s=.35,air_speed_m_s=1.,
              online_connection_rank=False)

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def require(ok,message):
    if not ok:raise ValueError(message)

def constraint_binding(station):
    profile=station.scenario.profile.to_dict()
    points={sid:[list(n['xyz_m'])for n in s['nodes']]for sid,s in station.seams.items()if not s.get('supplementary')}
    bases={r:[v['world_from_base_zero_m'][i][3]for i in range(3)]for r,v in profile['robots'].items()}
    policy=resolve_policy(station.config.get('paper_execution_ownership_policy'))
    return dict(policy=policy.to_dict(),deferred_task_ids=sorted(deferred_tasks()),planning_profile_id=profile['profile_id'],
        source_points_sha256=digest(points),bases_sha256=digest(bases)),points,bases

def _pool(station,*,user_generated_provider=None):
    path=(input_backend()/'paper_algorithm_inputs')/'reachable_route_library.json'
    if not hasattr(station,'paper_route_library'):
        station.paper_route_library=json.loads(path.read_text('utf-8'))if path.is_file()else None
    library=station.paper_route_library;profile=station.scenario.profile.to_dict()
    binding,points,bases=constraint_binding(station)
    if not hasattr(station,'paper_physical_components'):
        station.paper_physical_components=physical_components(station.root)
    physical_matches=library is not None and station.paper_physical_components==library['physical_components']
    frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],
        e1_world_displacement_per_m=v['e1_world_displacement_per_m'])for r,v in profile['robots'].items()}
    physical_matches=physical_matches and frames==library['base_frames']
    model=json.loads((station.root/'cad/joint_model.json').read_text('utf-8-sig'))
    joint_limits=[]
    for joint in model['joints']:
        limits=joint['limits_deg']
        if(not isinstance(limits,(list,tuple))or len(limits)!=2 or
            any(isinstance(v,bool)or not isinstance(v,Real)or not isfinite(v)for v in limits)or limits[0]>limits[1]):
            raise ValueError('Current CAD joint model requires finite ordered rotational-axis limits')
        joint_limits.append(tuple(radians(v)for v in limits))
    if not joint_limits:raise ValueError('Current CAD joint model has no rotational-axis limits')
    def numeric(robot,poses):
        if robot not in profile['robots']:return False
        lo,hi=station.scenario.profile.rail_interval(robot)
        return all(len(q)==len(joint_limits)+1 and
            all(isinstance(v,Real)and not isinstance(v,bool)and isfinite(v)for v in q)and
            lo<=q[0]<=hi and all(a<=x<=b for x,(a,b)in zip(q[1:],joint_limits))for q in poses)
    additional_path=path.parent/'alternative_process_modes.json'
    owner_path=path.parent/'owner_transfer_modes.json'
    additional=json.loads(additional_path.read_text('utf-8'))if additional_path.is_file()else None
    owner_options=json.loads(owner_path.read_text('utf-8'))if owner_path.is_file()else None
    generated_path=path.parent/'generated_process_modes.json'
    generated=json.loads(generated_path.read_text('utf-8'))if generated_path.exists()else{}
    published_path=path.parent/'published_process_modes.json'
    published=json.loads(published_path.read_text('utf-8'))if published_path.exists()else{}
    periodic_path=path.parent/'periodic_process_modes.json'
    periodic=json.loads(periodic_path.read_text('utf-8'))if periodic_path.exists()else{}
    providers=[(name,provider)for name,provider in
        [('historical',library),('alternative',additional),('owner_transfer',owner_options),('generated',generated),('periodic',periodic),('published',published)]
        if provider is not None]
    from paper_cold_modes import user_provider
    providers.append(('user_generated',user_provider(station)if user_generated_provider is None else user_generated_provider))
    alternatives=[mode for provider in(additional,owner_options)if provider is not None for mode in provider['modes']]
    generated_modes=generated.get('modes',[])
    current_references={task:task_reference(station.seams[task])for task in points}
    # References remain owned by the provider which produced each q trajectory.
    # A newly generated task revision must never validate an older provider's q.
    provider_modes=[]
    for provider_name,provider in providers:
        provider_physical_matches=provider.get('physical_components')==station.paper_physical_components
        if 'base_frames'in provider:provider_physical_matches=provider_physical_matches and frames==provider['base_frames']
        for mode in provider.get('modes',[]):
            equivalence=(resource_reference(station,path,provider,mode['robot_id'])
                if provider_name=='historical'and not provider_physical_matches else None)
            provider_modes.append((mode,provider_name,provider.get('source_task_references',{}),
                provider_physical_matches or equivalence is not None,equivalence))
    gaps_path=path.parent/'process_sampling_updates.json'
    gap_updates=json.loads(gaps_path.read_text('utf-8'))if gaps_path.exists()else{}
    gap_passed={r['mode_id']:r for r in gap_updates.get('records',[])if gap_updates.get('profile_id')==profile['profile_id']
        and gap_updates.get('physical_components')==station.paper_physical_components
        and r.get('body_self_verified')is True and r.get('status')=='sampling_gap_closed'}
    deferred=deferred_tasks()
    modes=[];pending={};numeric_count=0
    for old,provider_name,references,provider_physical_matches,equivalence in provider_modes:
        task,rid=old['task_id'],old['robot_id']
        if task not in points or task in deferred or rid not in profile['robots']:continue
        inside=numeric(rid,old['process']['q7']);numeric_count+=int(inside)
        if not provider_physical_matches:
            pending.setdefault(task,'车身、工具或安装关系已变更，需更新沿胶可达候选');continue
        if references.get(task)!=current_references[task]:
            pending[task]='本条原胶路定义已修改，需更新该任务候选；其他未变化胶路继续复用';continue
        if not inside:
            pending[task]='原轨迹超出当前独立导轨区间，需重新求解七轴路线';continue
        if not evaluate_owner(points[task],rid,bases[rid],binding['policy'])['allowed']:
            pending[task]='原模式为同侧加工，需生成对侧机器人完整沿胶路线';continue
        mode_id='mode:'+digest(dict(task=task,robot=rid,profile=profile['profile_id'],process=old['process']))[:32]
        component=dict(old['static_component'])
        if equivalence is not None:
            component['body_self_equivalence_reference']=dict(equivalence,
                original_mode_id=old['mode_id'],original_static_component_sha256=digest(old['static_component']))
        if mode_id in gap_passed:
            component.update(current_required_sampling_complete=True,incremental_sampling_receipt=gap_passed[mode_id])
        modes.append(dict(old,new_numeric_process_pass=True,target_profile_id=profile['profile_id'],mode_id=mode_id,
            whole_process_reachable=True,static_body_self_reused=True,static_component=component,
            source_provider=provider_name,source_task_reference=references[task]))
    selected={m['task_id']for m in modes}
    transfers=[]
    for edge in library['transfers']if library is not None else():
        equivalence=resource_reference(station,path,library,edge['robot_id'])if not physical_matches else None
        if not(physical_matches or equivalence is not None):continue
        if not({edge['source_task_id'],edge['target_task_id']}<=selected and
            all(library['source_task_references'].get(task)==current_references.get(task)
                for task in(edge['source_task_id'],edge['target_task_id']))and numeric(edge['robot_id'],edge['q7'])):continue
        retained=dict(edge,proposal_id=edge['materialized_id'])
        if equivalence is not None:retained['body_self_equivalence_reference']=dict(equivalence,
            original_materialized_id=edge['materialized_id'],original_command_sha256=digest(edge))
        transfers.append(retained)
    gaps=sorted({m['task_id']for m in modes if not(m['static_component'].get('original_25ms_spatial_resolution_sufficient',False)or
        m['static_component'].get('current_required_sampling_complete'))})
    for task in set(points)-deferred-selected:pending.setdefault(task,'尚缺少满足当前约束的完整沿胶候选')
    scope=dict(schema='layered_route_scope/v1',profile_id=profile['profile_id'],target_profile_id=profile['profile_id'],
        original_process_command_count=len(library['modes'])if library is not None else 0,current_numeric_mode_count=numeric_count,
        additional_historical_process_mode_count=len(alternatives),qualified_process_mode_count=len(modes),
        newly_generated_process_mode_count=len(generated_modes),
        fixed_periodic_joint_mode_count=len(periodic.get('modes',[])),
        body_self_component_available_count=len(selected),body_self_component_task_ids=sorted(selected),
        static_sampling_gap_pending_count=len(gaps),static_sampling_gap_pending_task_ids=gaps,
        current_sampling_gap_closed_mode_count=sum(m['mode_id']in gap_passed for m in modes),
        static_peer_pending_mode_count=len(selected),directed_transfer_candidate_count=len(transfers),
        transfer_graph_built=False,
        directed_transfers_peer_pending=True,joint_verified_task_count=0,joint_verified_task_ids=[],
        whole_cycle_accepted=False,initial_peer_and_joint_evidence_inherited=False,geometry_queries=0)
    return modes,transfers,scope,pending,binding,points,bases

def catalog(station):
    _,_,scope,_,binding,_,_=_pool(station)
    return dict(id=ID,name=NAME,enabled=True,implementation_ready=True,action='paper_plan',input_schema_version=1,
        settings=dict(SETTINGS),constraint=binding,layered_route_scope=scope,
        description='先筛选当前行程下可达的整段胶路，再联合选择任务顺序、转场与并行组合；复用未变化路段。',
        method_origin='project_paper_closed_loop',paper_role='proposed_method',
        route_pool_scope='reachability_before_assignment',learned_controller_called=False,cold_route_generation=True,
        continuation_action='paper_continue',continuation_capabilities=dict(actual_common_clock=True,
            temporal_conflict_feedback=True,temporal_feedback_reassignment=True,missing_air_bridge_generation=True,cold_mode_generation=True,
            verified_short_corridor_generation=True))


def planning_catalog(station):
    original=catalog(station)
    return [original,dict(original,id=PRIORITY_ID,name=PLANNERS[PRIORITY_ID],
        description='逐台加入机械臂，将前序机械臂的完整运动作为随时间变化的占用，调整关胶等待并复核全部机器人组合。',
        coordination_method='prioritized_reservations',timing_seed_acceptance_inherited=False)]

def attach_candidate_preparation(result,preparation,wall_s):
    result['candidate_preparation']={k:preparation[k]for k in (
        'candidate_request_id','preparation_attempt_id','candidate_preparation_file','status',
        'candidate_set_changed','assignment_created','new_geometry_queries')}
    result['new_geometry_queries']+=preparation['new_geometry_queries']
    result['total_compute_wall_s']=wall_s
    for key in ('current_initial_geometry','initial_geometry_queries_this_call','repair_geometry_queries_this_call',
                'repair_geometry_preparation_wall_s','cold_mode_feedback','air_connection_feedback',
                'repair_bridge_attempt_counts','entry_follow_counterexample_responses','repair_task_dispatch',
                'repair_task_selection','repair_task_last_attempt_sequence',
                'entry_follow_regeneration_task_ids','neural_action_ranking','learned_controller_called'):
        if key in preparation:result[key]=preparation[key]
    if preparation['status']=='pending_initial_state_repair':
        result['status']='pending_initial_state_repair'


def plan(station,request,progress=lambda _:None,*,clock=perf_counter,temporal_repair=None,retain_verified_incumbent=True,prepare_candidates=True,mode_strategy=None):
    from copy import deepcopy
    started=clock();run_id=uuid4().hex
    require(request.get('algorithm_id')==ID and isinstance(request.get('planning_algorithm_id'),str)
        and request['planning_algorithm_id']in PLANNERS,'论文算法标识不匹配')
    require(request.get('scenario_id')==station.scenario.scenario_id and
        request.get('planning_profile_id')==station.scenario.profile.profile_id,'场景已变更，请重新读取分配输入')
    settings=dict(SETTINGS,**request.get('settings',{}));require(set(settings)==set(SETTINGS),'未知任务分配参数')
    require(type(settings['online_connection_rank']) is bool,'在线连通排序须为布尔值')
    progress(dict(stage='reachability',completed=0,total=3,message='读取已验沿胶路线并应用当前导轨、对侧和整段约束'))
    from paper_cold_modes import user_provider
    feedback=user_provider(station)
    modes,transfers,scope,pending,binding,points,bases=_pool(station,user_generated_provider=feedback)
    require(request.get('constraint')==binding,'分配约束已改变，请重新读取场景')
    deferred=deferred_tasks();active=set(points)-deferred;requested=request.get('seam_ids')
    require(isinstance(requested,list)and requested and len(set(requested))==len(requested)
        and set(requested)<=active,'请选择当前活动胶路')
    # Task selection changes processing endpoints, not the verified transit graph.
    transit_modes,transit_transfers=modes,transfers
    selected=set(requested);modes=[m for m in modes if m['task_id']in selected]
    transfers=[e for e in transfers if {e['source_task_id'],e['target_task_id']}<=selected]
    original_transfer_count=len(transfers)
    pd=station.scenario.profile.to_dict()
    from current_verified_playback import CurrentVerifiedPlayback
    clock_store=CurrentVerifiedPlayback(station)
    batches=clock_store.catalog()
    joint_tasks=sorted({t for b in batches for t in b['task_ids']})
    scope.update(joint_verified_task_count=len(joint_tasks),joint_verified_task_ids=joint_tasks)
    air_file=(input_backend()/'paper_algorithm_inputs')/'auxiliary_air_paths.json'
    air_provider=json.loads(air_file.read_text('utf-8'))if air_file.is_file()else None
    auxiliary=qualified_auxiliary_paths(station,air_file,air_provider)+clock_store.air_paths()
    auxiliary.extend(feedback.get('paths',[]))
    # The selectable ports share a physical gun when their actual mount is the same.
    mount_groups={name:json.dumps(spec.get('zero_tool_to_robot_matrix','default_mount'),sort_keys=True)
        for name,spec in station.tool_variants.items()}
    expanded=expand_retained_transfer_graph(modes,transit_transfers,transit_modes=transit_modes,auxiliary_air_paths=auxiliary,
        rail_bounds_by_robot={r:station.scenario.profile.rail_interval(r)for r in pd['robots']},
        initial_states={r:dict(q7=v['initial_q7'],tool_symbol=v['source_initial_tool_symbol'])for r,v in pd['robots'].items()},
        tool_geometry_groups=mount_groups)
    transfers=transfers+expanded
    scope.update(directed_transfer_candidate_count=len(transfers),transfer_graph_built=True,
        transfer_count_scope='current_requested_tasks_including_entry_exit')
    # Execution allocation uses only complete real entry/exit connections.
    # The research master retains its separate exploratory lower-bound modes.
    entry_modes={p['target_mode_id']for p in expanded if p['source_task_id']=='@initial'}
    exit_modes={p['source_mode_id']for p in expanded if p['target_task_id']=='@initial'}
    along_tasks={m['task_id']for m in modes}
    modes=[m for m in modes if m['mode_id']in entry_modes&exit_modes]
    failed_modes=[];failed_connections=[]
    if temporal_repair is not None:
        # This is an internal, single-candidate search restriction derived
        # from a saved current-run witness, never a persistent route verdict.
        require(temporal_repair.get('scope')=='one_feedback_reassignment',
            '时序修复只能限制本次替代分配')
        if temporal_repair['kind']=='alternative_mode':
            old=temporal_repair['mode_id'];task=temporal_repair['task_id']
            require(any(m['mode_id']==old and m['task_id']==task for m in modes)
                and any(m['mode_id']!=old and m['task_id']==task for m in modes),
                '冲突任务尚无另一条完整进退场模式')
            failed_modes=[old]
        elif temporal_repair['kind']=='alternative_adjacency':
            key=tuple(temporal_repair['connection'])
            require(len(key)==3 and key[0]in pd['robots'] and
                all(t=='@initial'or t in selected for t in key[1:]),'时序修复邻接关系无效')
            failed_connections=[key]
        else:raise ValueError('未知时序反馈修复方式')
    connected_tasks={m['task_id']for m in modes}
    for task in along_tasks-connected_tasks:
        pending[task]='沿胶可达，完整进退场待规划；本次不纳入执行分配'
    scope.update(initial_connected_task_count=len(connected_tasks),initial_connected_task_ids=sorted(connected_tasks),
        entry_exit_pending_task_ids=sorted(along_tasks-connected_tasks),assignment_requires_complete_initial_connections=True)
    incumbent=(clock_store.incumbent(dict(request,settings=settings),modes,eligible_task_ids=connected_tasks,
        pending_task_ids=selected-connected_tasks)
        if temporal_repair is None and retain_verified_incumbent else None)
    preparation=None
    if prepare_candidates and selected-connected_tasks and temporal_repair is None and incumbent is None:
        from paper_cooperative_runtime import prepare_before_assignment
        candidate_context=dict(planning_profile_id=pd['profile_id'],scenario_id=station.scenario.scenario_id,
            constraint=binding,settings=settings,requested_task_ids=sorted(selected),
            unresolved_task_ids=sorted(selected-connected_tasks))
        preparation=prepare_before_assignment(station,candidate_context,progress,mode_strategy=mode_strategy)
        if preparation['candidate_set_changed']:
            revised=plan(station,request,progress,clock=clock,retain_verified_incumbent=retain_verified_incumbent,prepare_candidates=False,mode_strategy=mode_strategy)
            attach_candidate_preparation(revised,preparation,clock()-started)
            revised_folder=station.results_dir/'paper_closed_loop'/revised['run_id']
            (revised_folder/'result.json').write_text(json.dumps(revised,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
            return revised
    elif prepare_candidates and selected-connected_tasks and incumbent is not None:
        progress(dict(stage='retained_reachable_scope',completed=len(connected_tasks),total=len(selected),
            message=f'先分配已有完整已验路线的 {len(connected_tasks)} 条胶路；{len(selected-connected_tasks)} 条保留待专项求解'))
    regions={r:dict(side='positive_y'if bases[r][1]>0 else'negative_y',interval_m=v['center_world_X_bounds_m'])
        for r,v in pd['robots'].items()}
    progress(dict(stage='coupled_assignment',completed=1,total=3,message='仅对已有完整进退场的胶路联合选择归属、转场与任务配对'))
    joint_speeds=station.config['planning_joint_speed_limits_deg_s']
    if (not isinstance(joint_speeds,(list,tuple)) or not joint_speeds or
        any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) or v<=0 for v in joint_speeds)):
        raise ValueError('Registered positive rotational-axis speed limits are required')
    axis_speeds={r:[settings['rail_speed_m_s'],*(radians(v)for v in joint_speeds)]for r in regions}
    speed_source=dict(rotational_axes='station_config.planning_joint_speed_limits_deg_s',
        rotational_input_deg_s=list(joint_speeds),rotational_conversion='degrees to radians',
        external_axis='current_request.settings.rail_speed_m_s',
        external_axis_input_m_s=settings['rail_speed_m_s'])
    began=clock()
    master=plan_reachable_tasks(modes,transfers,points,regions,
        axis_speed_limits_by_robot=axis_speeds,
        initial_q7={r:list(station.scenario.profile.initial_q7(r))for r in regions},
        region_padding_m=settings['region_padding_m'],air_speed_m_s=settings['air_speed_m_s'],
        failed_modes=failed_modes,failed_connections=failed_connections)
    master_wall=clock()-began
    candidate_master=master
    if incumbent is not None:master=deepcopy(incumbent['master'])
    assignments=[]
    for robot,chain in master['robot_chains'].items():
        for order,row in enumerate(chain):
            assignments.append(dict(row,order=order+1,processing_status='已有沿胶可达路线',
                transfer_status='保留原空程路径，等待联合复核'if row['transfer']['path_available']else'需补齐当前任务连接'))
    covered=sorted(a['seam_id']for a in assignments);unresolved=sorted(selected-set(covered))
    for task in unresolved:pending.setdefault(task,'候选连接或时序尚未贯通')
    aid=digest(dict(profile=pd['profile_id'],assignments=assignments,constraint=binding))
    planner_id=request['planning_algorithm_id']
    result=dict(schema=SCHEMA,action='paper_plan',run_id=run_id,algorithm_id=ID,planning_algorithm_id=planner_id,
        algorithm_name=NAME,planning_algorithm_name=PLANNERS[planner_id],scenario_id=station.scenario.scenario_id,
        planning_profile_id=pd['profile_id'],execution_domain='virtual_tcp_route_simulation',constraint=binding,settings=settings,
        physical_components=station.paper_physical_components,
        identical_geometry_source_run_ids=clock_store.qualified_current_run_ids(),
        actual_master_executed=True,master_status='reachability_filtered_assignment_proposed',master_wall_s=master_wall,
        total_compute_wall_s=clock()-started,master_optimality_proven=False,assignment_id=aid,assignments=assignments,
        requested_task_ids=sorted(selected),requested_count=len(selected),covered_task_ids=covered,unresolved_task_ids=unresolved,
        covered_count=len(covered),pending_count=len(active)-len(covered),active_count=len(active),deferred_count=len(set(points)&deferred),
        pending_reasons={t:pending[t]for t in unresolved},all_requested_tasks_covered=not unresolved,layered_route_scope=scope,
        has_complete_schedule=False,accepted=False,joint_verified=False,replay_ready=False,verified_playback=None,
        physical_execution_authorized=False,evidence_reused=True,new_geometry_queries=0,learned_controller_called=False,
        status='reachable_assignment_connections_pending',
        retained_transfer_graph=dict(original_path_count=original_transfer_count,expanded_path_count=len(expanded),
            auxiliary_air_path_count=len(auxiliary),
            selected_retained_path_count=sum(a['transfer']['path_available']for a in assignments),
            source_geometry_changed=False,per_task_return_to_initial=False),
        initial_chain_score=master.get('initial_chain_score'),refined_chain_score=master.get('refined_chain_score'),
        joint_sequence_refinement_moves=master.get('joint_sequence_refinement_moves',0),
        new_candidate=dict(assignment_id=aid if incumbent is None else None,Cmax_s=candidate_master['estimated_complete_cycle_makespan_s'],
            axis_cost_model=candidate_master['axis_cost_model'],axis_speed_limit_source=speed_source,
            process_chain_makespan_s=candidate_master['estimated_process_chain_makespan_s'],
            robot_estimated_complete_cycle_s=candidate_master['robot_estimated_complete_cycle_s'],
            estimate_excludes_final_exit=False,contains_unplanned_connection_lower_bounds=any(not row['transfer']['path_available']
                for chain in candidate_master['robot_chains'].values()for row in chain)
                or candidate_master['final_exit_path_available_count']<len(candidate_master['robot_chains']),
            accepted=False,joint_verified=False),
        pending_connections=master['pending_connections'],pending_final_exits=master['pending_final_exits'],
        algorithm_scope='reachability-first assignment with coupled transfer and work-region scheduling')
    if temporal_repair is not None:
        result['temporal_repair_trigger']=temporal_repair
    if preparation is not None:attach_candidate_preparation(result,preparation,clock()-started)
    folder=station.results_dir/'paper_closed_loop'/run_id;folder.mkdir(parents=True,exist_ok=False)
    if incumbent is not None:
        result.update(verified_incumbent=incumbent['source_reference'],assignment_source='current_verified_incumbent',
            selected_feasible_Cmax_s=incumbent['publication']['clock']['Cmax_s'],
            master_status='current_verified_incumbent_selected')
        result['new_candidate'].update(selected_for_execution=False,proposal_file='numeric_candidate_master.json')
        master.update(run_id=run_id,assignment_id=aid)
        (folder/'numeric_candidate_master.json').write_text(json.dumps(candidate_master,ensure_ascii=False,separators=(',',':')),'utf-8')
    selected_path_ids={row['transfer'].get('path_id')for chain in master['robot_chains'].values()for row in chain}
    selected_path_ids.update(row.get('path_id')for row in master['pending_final_exits'])
    paths_by_id={path['proposal_id']:path for path in transfers}
    selected_paths=[paths_by_id[key]for key in sorted(selected_path_ids-{None})if key in paths_by_id]
    if incumbent is not None:
        candidate_ids={row['transfer'].get('path_id')for chain in candidate_master['robot_chains'].values()for row in chain}
        candidate_ids.update(row.get('path_id')for row in candidate_master['pending_final_exits'])
        (folder/'numeric_candidate_transfer_paths.json').write_text(json.dumps(
            [paths_by_id[key]for key in sorted(candidate_ids-{None})if key in paths_by_id],ensure_ascii=False,separators=(',',':')),'utf-8')
        selected_paths=incumbent['paths']
    # A new allocation expands its own candidate graph. Continuation consumes
    # only selected paths. Keep all connected modes for temporal reassignment.
    for name,value in [('result.json',result),('master.json',master),('selected_modes.json',modes),('transfer_paths.json',selected_paths)]:
        with (folder/name).open('w',encoding='utf-8')as stream:
            json.dump(value,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    progress(dict(stage='saved',completed=3,total=3,message=f'已分配 {len(covered)} 条完整进退场候选；共同时间仍需实际核验'))
    if incumbent is not None:
        from current_initial_geometry import verify_initial_state
        initial=verify_initial_state(station,progress=progress)
        station.scenario.require_initial_geometry(station)
        from paper_cooperative_runtime import _publish_selected_incumbent
        result.update(initial_geometry_queries_this_call=0 if initial['reused_same_initial_geometry']else initial['static_queries']+initial['pair_queries'],
            current_initial_geometry=initial,repair_geometry_queries_this_call=0)
        result=_publish_selected_incumbent(station,request,result,master,modes,selected_paths,
            _pool(station)[0],folder,progress,operation_started=started,
            repair_geometry_queries=0,geometry_source=None,pending_search_attempted=False,validated_incumbent=incumbent)
        result['total_compute_wall_s']=clock()-started
        (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
    return result

def _clock_allocation(rows,summary):
    """Project verified times onto the CSV without mutating the assignment hash."""
    def identity(row):
        return (row['robot_id'],row['seam_id'],row['mode_id'])
    verified={identity(a):a for a in summary['assignments']}
    require(len(verified)==len(summary['assignments'])==len(rows) and
            set(verified)=={identity(r) for r in rows},'时间表与分配的加工任务不一致')
    return [dict(row,process_start_s=verified[identity(row)]['process_start_s'],
                 process_end_s=verified[identity(row)]['process_end_s'],
                 order=verified[identity(row)]['order'],processing_status='沿胶轨迹已核验',
                 transfer_status='共同时间表已核验') for row in rows]


def _write_allocation_csv(folder, allocation):
    fields=['robot_id','seam_id','mode_id','order','process_start_s','process_end_s','processing_status','transfer_status']
    tmp=folder/('task_allocation.'+uuid4().hex+'.tmp')
    try:
        with tmp.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(allocation)
        tmp.replace(folder/'task_allocation.csv')
    finally:
        tmp.unlink(missing_ok=True)


def sync_verified_timetable(station,result):
    """Refresh only the run's small clock table. External exports remain snapshots."""
    if not all(result.get(k) is True for k in ('accepted','joint_verified','replay_ready')):
        return
    summary=result['verified_playback']
    run=result['run_id']
    link=summary['paper_assignment_link']
    require(re.fullmatch('[0-9a-f]{32}',run) and link['run_id']==run and
            link['assignment_id']==result['assignment_id'],'回放批次与本次分配不一致')
    folder=station.results_dir/'paper_closed_loop'/run
    current=json.loads((folder/'result.json').read_text('utf-8'))
    require(current['run_id']==run and current['assignment_id']==result['assignment_id'] and
            current['verified_playback']['clock_sha256']==summary['clock_sha256'],
            '该时间表已被另一轮规划替换')
    rows=_clock_allocation(current['assignments'],current['verified_playback'])
    _write_allocation_csv(folder,rows)


def export(station,request):
    run_id=request.get('paper_run_id');require(isinstance(run_id,str)and re.fullmatch('[0-9a-f]{32}',run_id),'结果编号无效')
    folder=station.results_dir/'paper_closed_loop'/run_id;result=json.loads((folder/'result.json').read_text('utf-8'))
    require(result['planning_profile_id']==station.scenario.profile.profile_id,'该结果属于此前导轨配置')
    require(request.get('planning_algorithm_id')==result['planning_algorithm_id'],'导出方法与本次规划结果不一致')
    allocation=result['assignments']
    assigned_count=len(allocation)
    exported=None
    if assigned_count>0 and result.get('joint_verified') is True and result.get('replay_ready') is True:
        from current_verified_playback import CurrentVerifiedPlayback
        proof=result['verified_playback']
        from current_path_export import export_current_paths
        store=CurrentVerifiedPlayback(station)
        publication=folder/'publication.json'
        data=store.load(path=publication) if publication.exists() else store.load(proof['batch_id'])
        require(data and proof['paper_assignment_link']['run_id']==run_id and
                proof['paper_assignment_link']['assignment_id']==result['assignment_id'] and
                data['summary']['batch_id']==proof['batch_id'] and
                data['clock']['clock_sha256']==proof['clock_sha256'],'回放批次与本次分配不一致')
        summary=store.summary(data=data)
        allocation=_clock_allocation(allocation,summary)
        exported=export_current_paths(station,data,summary)
    _write_allocation_csv(folder,allocation)
    if assigned_count==0:
        note='本次已分配0条胶路，当前无可执行分配；仅导出本次结果与待规划诊断。\n'
        note+='本次结果不包含可执行仿真指令或实机控制程序。\n'
    elif exported is not None:
        note=f'本次已分配{assigned_count}条胶路，完整共同时间表已通过核验。\n'
        note+='task_allocation.csv 使用共同时间表中的加工起止时刻，包含启动延迟和关胶等待。result.json 的原分配记录保留分配阶段估时。\n'
        note+='已导出各机械臂独立及合并5毫米路径事件、原始时间采样、机器人与工具坐标定义。\n'
    else:
        note=f'本次已分配{assigned_count}条胶路，包含所选沿胶候选、关胶路径及分配结果。\n'
        note+='完整共同时间尚未通过核验，不包含已核验共同时间的路径事件；估计节拍不是实际执行时间。\n'
    if assigned_count>0:note+='导出的是仿真规划指令，未完成实机控制器校准和真实工艺验收。\n'
    (folder/'使用说明.md').write_text(note,'utf-8')
    files=[dict(name=name,path=str(folder/name),bytes=(folder/name).stat().st_size,
        content=(folder/name).read_text('utf-8'))for name in
        ('result.json','master.json','selected_modes.json','transfer_paths.json','task_allocation.csv','使用说明.md')]
    if exported is not None:
        files.extend(exported['files'])
        return dict(action='paper_export',paper_run_id=run_id,run_id=run_id,output_dir=str(folder),directory=str(folder),files=files,
            scope=result['layered_route_scope'],accepted=True,joint_verified=True,execution_domain='virtual_tcp_route_simulation',
            batch_id=proof['batch_id'],path_export_sampling=exported['path_export_sampling'])
    return dict(action='paper_export',paper_run_id=run_id,run_id=run_id,output_dir=str(folder),directory=str(folder),files=files,
        scope=result['layered_route_scope'],accepted=False,joint_verified=False,execution_domain='virtual_tcp_route_simulation')
