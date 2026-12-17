"""Joint timing and task exchange within the verified-incumbent cycle."""
from time import perf_counter
from math import radians
from sdk_exchange_search import search_exchanges,advance_critical,splice_motion
from sdk_exchange_assignment import compile_exchange,exchange_receipt
from sdk_paired_releases import joint_release_hints
from compose_current_execution import compose_execution


def rank_exchange_hints(components,profile,options,ranker,source_clock_sha256,limit):
    """Forecast from the approach and dispensing of two actual shared windows."""
    hints=[]
    for p in options:
        waits=p['air_node_waits_s']
        delays=p['start_delays_s']
        raw=compose_execution(components,[],profile,events_only=True,
                              start_delays_s=delays,air_node_waits_s=waits)
        source=dict(exact_release_times=True,source_clock_sha256=source_clock_sha256)
        windows=sorted(p['processing_windows_s'],key=lambda w:w[0]-w[1])
        for label,(l,h) in zip(('selected_tasks','protected_tasks'),windows):
            group={}
            for r,c in raw['command_chains'].items():
                event=next(e for e in reversed(c['original_clock_nodes'])
                           if e['time_s']<=(l+h)/2 and e['event_code'] in ('DISPENSE_START','DISPENSE_END'))
                if event['event_code']!='DISPENSE_START':raise ValueError('Expired overlap')
                group[r]=dict(task_id=event['seam_id'],mode_id=event['owner_id'])
            source[label]=group
        hints.append(dict(start_delays_s=delays,source=source,air_node_waits_s=waits))
        del raw
    return ranker.order_release_hints(components,hints,{},completion_bound_s=limit)


def draft_child(parent,new_master,assignments,source):
    child=dict(parent,run_id=new_master['run_id'],assignment_id=new_master['assignment_id'],
               predecessor_run_id=parent['run_id'],assignments=assignments,
               assignment_source=source,master_status='exchange_candidate',
               accepted=False,joint_verified=False,replay_ready=False,verified_playback=None,
               has_complete_schedule=False,physical_execution_authorized=False)
    for k in ('verified_incumbent','incumbent_reuse','cycle_optimization','closed_loop_assignment_feedback',
              'temporal_repair_attempts','numeric_candidate_feedback','initial_chain_score','refined_chain_score',
              'joint_sequence_refinement_moves','new_candidate','paired_window_screen','temporal_repair_successor_run_id',
              'arm_transfer','temporal_neural_ranking','transfer_search','tail_refinement','group_retiming'):
        child.pop(k,None)
    return child


def challenge_exchange(station,parent,components,execution,static,master,modes,screen,
                       library,oracle,ranker,attempt,progress,observation,deadline_s):
    """Keep the incumbent until a full successor passes all ordinary checks."""
    from paper_cooperative_runtime import execution_components,save
    profile=station.scenario.profile
    clock=execution['common_clock']
    if not screen.get('conflict_pairs') or not all(components['robot_chains'].values()):
        return None
    def report(row):
        progress(dict(stage='task_exchange',robot_id=row['robot_id'],new_pair_queries=oracle.queries,
            message=f"换序筛查 {row['robot_id']}，比较 {row['offsets']} 个相对时差，暂留 {row['retained']} 组"))
    started=perf_counter()
    options,stats=search_exchanges(components,execution,profile,screen['conflict_pairs'],oracle,
                                  deadline_s=deadline_s,progress=report,keep=3)
    trace=dict(stats=stats,source_clock_sha256=clock['clock_sha256'],proposals=options,advances=[])
    save(attempt/'task_exchange.json',trace)
    if not options or perf_counter()>=deadline_s:return None
    # One allocation per trial. Its phase proposals can share a static receipt.
    p=options[0]
    same=[q for q in options if q['component_run_id']==p['component_run_id']]
    advanced=[]
    for candidate in same:
        if perf_counter()>=deadline_s:break
        better,info=advance_critical(components,profile,candidate,oracle,deadline_s=deadline_s,
                                     minimum_two_s=stats['source_overlap_s'][2],keep=2)
        advanced.extend(better)
        trace['advances'].append(dict(stats=info,proposals=better))
    trace['search_time_s']=perf_counter()-started
    cfg=station.config
    limits=[cfg['planning_rail_speed_limit_m_s'],*map(radians,cfg['planning_joint_speed_limits_deg_s'])]
    trace['splice_diagnostics']=[splice_motion(components,p['changed_robot'],p['cuts'],
                                   window_s=w,speed_limits=limits) for w in (.01,.025,.05)]
    save(attempt/'task_exchange.json',trace)
    if perf_counter()>=deadline_s:return None
    if any(row['status']!='sampled' or row['after']['max_speed_ratio']>1+1e-8
           for sample in trace['splice_diagnostics'] for row in sample['splices']):return None
    new_master,assignments,paths=compile_exchange(components,master,p,parent['constraint'])
    child=draft_child(parent,new_master,assignments,'conflict_driven_task_exchange')
    proposed=execution_components(child,new_master,modes,paths)
    checked=exchange_receipt(components,proposed,static,source_physical=parent['physical_components'],
                             current_physical=station.paper_physical_components)
    original_options=advanced+same
    best=min(original_options,key=lambda v:(v['predicted_Cmax_s'],-v['predicted_all_robot_processing_s']))
    # Reserve time for the full common clock even if the paired screen fills its budget.
    now=perf_counter()
    extra,info=joint_release_hints(proposed,profile,best,oracle,
                                   deadline_s=now+max(0.,deadline_s-now)/3)
    trace['paired_release_search']=dict(stats=info,proposals=extra)
    trace['search_time_s']=perf_counter()-started
    ranked=[]
    for group in (extra,original_options):
        if group:
            ranked.extend(rank_exchange_hints(proposed,profile,group,ranker,clock['clock_sha256'],clock['Cmax_s']))
    ranked.sort(key=lambda v:v['source'].get('temporal_neural_ranking',{}).get('expected_search_priority',0.))
    proposed.update(start_delay_hints_s=[v['start_delays_s']for v in ranked],
                    start_delay_hint_sources=[v['source']for v in ranked],
                    start_air_node_wait_hints_s=[v['air_node_waits_s'] for v in ranked])
    trace.update(child_assignment_id=child['assignment_id'],static_edges_reused=checked['exchanged_edges'],
                 neural_order=ranked)
    save(attempt/'task_exchange.json',trace)
    return review_challenge(station,parent,child,proposed,checked,new_master,modes,paths,library,oracle,
        ranker,attempt,progress,observation,deadline_s,clock,stats['source_overlap_s'],trace,ranked,started,
        scope='task_exchange_with_critical_release')


def review_challenge(station,parent,child,proposed,checked,new_master,modes,paths,library,oracle,
                     ranker,attempt,progress,observation,deadline_s,clock,original,trace,ranked,started,*,scope):
    from paper_cooperative_runtime import save
    from schedule_current_execution import schedule_execution
    if perf_counter()>=deadline_s or not ranked:return None
    profile=station.scenario.profile
    progress(dict(stage='task_exchange_clock',message='核验新分配下全部机械臂的共同时间表和机间净距'))
    temporal=schedule_execution(proposed,[],profile,oracle,max_candidates=len(ranked),
        prefer_timing_hints=True,proposal_ranker=ranker,on_record=observation,
        optimization_deadline_s=deadline_s,makespan_bound_s=clock['Cmax_s'],
        minimum_all_robot_processing_overlap_s=original[len(profile.robot_ids)])
    selected=temporal.pop('selected_execution',None)
    temporal.pop('first_feasible_execution',None)
    temporal['pair_query_accounting']=dict(native_calls=oracle.queries,exact_reuse=oracle.reused,
        derived_certificates=oracle.derived_certificates,ignored_derived_history=oracle.ignored_derived_history,
        recorded_native_anchors=oracle.recorded_native_anchors,certificate_context_records=oracle.certificate_context_records,
        certificate_records_file=(str(attempt/'pair_certificates.jsonl')
                                  if (attempt/'pair_certificates.jsonl').exists() else None),
        scope='exchange search and fresh common clock')
    save(attempt/'exchange_pair_result.json',temporal)
    if selected is None:return None
    return publish_challenge(station,parent,child,proposed,checked,new_master,modes,paths,library,
        selected,temporal,clock,original,trace,progress,started,scope=scope,ranker=ranker)


def publish_challenge(station,parent,child,proposed,checked,new_master,modes,paths,library,
                      selected,temporal,clock,original,trace,progress,started,*,scope,ranker=None):
    from paper_cooperative_runtime import save,assignment_playback_proof
    from publish_current_execution import prepare_publication
    profile=station.scenario.profile
    publication=prepare_publication(selected,temporal,checked,proposed,library)
    summary=publication['summary']
    summary['planning_algorithm_id']=parent['planning_algorithm_id']
    glue=summary['motion_overlap']['glue_on']
    before=(round(clock['Cmax_s'],8),-round(original[len(profile.robot_ids)],8),-round(original[2],8))
    after=(round(summary['makespan_s'],8),-round(glue['all_robot_s'],8),-round(glue['at_least_two_s'],8))
    # An idle arm remains in every geometry query, but cannot open a valve.
    # Compare time with every assigned arm dispensing, retaining the original
    # definition of the full-roster KPI in the published record.
    assigned=len(summary.get('active_robot_ids',()))
    if scope=='split_reservations' and 3<=assigned<len(profile.robot_ids):
        previous=original[assigned]
        updated=sum(dt for k,dt in glue['duration_by_concurrency_s'].items() if int(k)>=assigned)
        before=(before[0],-round(previous,8),before[2])
        after=(after[0],-round(updated,8),after[2])
    if after>=before:return None
    proof=assignment_playback_proof(station,publication,child)
    child.update(accepted=True,joint_verified=True,has_complete_schedule=True,replay_ready=True,
        verified_playback=proof,status='current_assignment_joint_verified',master_status='exchange_verified',
        evidence_source=dict(batch_id=publication['batch_id'],clock_sha256=proof['clock_sha256']),
        makespan_s=summary['makespan_s'],selected_feasible_Cmax_s=summary['makespan_s'],
        clock_assignment_id=selected['common_clock']['assignment_id'],
        new_geometry_queries=(parent['initial_geometry_queries_this_call']+
                              temporal['pair_query_accounting']['native_calls']+checked.get('geometry_queries',0)),
        cooperative_compute_wall_s=perf_counter()-started,pair_query_accounting=temporal['pair_query_accounting'],
        cycle_optimization=dict(status='improved',scope=scope,
            parent_assignment_id=parent['assignment_id'],before_Cmax_s=clock['Cmax_s'],
            after_Cmax_s=summary['makespan_s'],before_all_robot_s=original[len(profile.robot_ids)],
            after_all_robot_s=glue['all_robot_s'],before_two_or_more_s=original[2],
            after_two_or_more_s=glue['at_least_two_s'],robot_count=len(profile.robot_ids)))
    if scope=='split_reservations' and 3<=assigned<len(profile.robot_ids):
        child['cycle_optimization'].update(assigned_arms=assigned,before_assigned_overlap_s=previous,
                                           after_assigned_overlap_s=updated)
    trace.update(status='accepted',selected_clock_sha256=selected['common_clock']['clock_sha256'])
    if 'arm_transfer' in child:
        child['arm_transfer'].update(start_delays_s=selected['start_delays_s'],
                                     air_node_waits_s=selected['air_node_waits_s'])
        child['temporal_neural_ranking']=ranker.summary()
    if 'tail_refinement' in child or 'group_retiming' in child:
        child['cycle_optimization'].update(before_rail_m=clock['rail_check']['total_rail_distance_m'],
            after_rail_m=summary['total_rail_distance_m'],inherited_pairs=temporal['inherited_pairs'],
            fresh_pair_checks=temporal['fresh_pair_checks'])
    folder=station.results_dir/'paper_closed_loop'/child['run_id']
    folder.mkdir(exist_ok=False)
    for name,value in [('master',new_master),('selected_modes',modes),('transfer_paths',paths),
                       ('execution_components',proposed),('selected_static_receipt',checked),
                       ('pair_result',temporal),('selected_execution',selected),('task_exchange',trace),
                       ('publication',publication),('result',child)]:
        save(folder/(name+'.json'),value)
    progress(dict(stage='published',message=f"联合核验通过，整批加工时间 {summary['makespan_s']:.3f} 秒"))
    return child

