"""Generate, geometrically check and commit current-cycle air refinements."""
from copy import deepcopy
from math import ceil
from time import perf_counter
import json

from sdk_air_shortcut import propose_air_refinement
from shared_route_common_time import fingerprint


def critical_return_arm(components,execution):
    """Prefer the limiting chain, then a detour that can delay a peer."""
    if not any(len(chain)>1 for chain in components['robot_chains'].values()):
        return None
    completion={e['robot_id']:e['time_s'] for e in execution['common_clock']['original_events']
                if e['event_code']=='EXECUTION_END'}
    if not completion:return None
    last=max(completion,key=completion.get)
    choices=[]
    for robot in completion:
        chain=components['robot_chains'][robot]
        if len(chain)<2:continue
        start=chain[0]['incoming_air_path']['q7'][0]
        for op in chain[1:]:
            path=op['incoming_air_path']
            if start in path['q7'][1:-1] and not any(path['glue_on']):
                choices.append((robot==last,path['time_s'][-1],robot))
    return max(choices)[2] if choices else None


def return_shortcut(components, execution, duration_for, verify_edge, *, mount_for=None):
    """Skip an intermediate return on an arm that may also block a peer.

    Keep the exact loaded process commands, nozzle selections and hold nodes.
    Only a gun-off section between such events may change. The new motion
    must still go through the ordinary complete clock verification.
    """
    from sdk_air_shortcut import optimize_air_path,remap_air_wait_nodes
    robot=critical_return_arm(components,execution)
    if robot is None:return None
    chain=components['robot_chains'][robot]
    start=chain[0]['incoming_air_path']['q7'][0]
    waits=execution.get('air_node_waits_s',{})
    best=None
    for idx,op in enumerate(chain[1:],1):
        path=op['incoming_air_path']
        q=path['q7'];t=path['time_s']
        if len(q)<3 or start not in q[1:-1] or any(path['glue_on']):continue
        tools=path.get('tool_symbols')or [path['tool_symbol']]*len(q)
        owner='air:'+robot+':'+op['task_id']
        held=waits.get(robot,{}).get(owner,{})
        # A reversed, gun-off process trace may replay multiple selections
        # on a rigid multi-outlet tool. Only fold a closed selection cycle
        # between equal outlets. Keep mount changes and actual holds fixed.
        fixed={0,len(q)-1,*map(int,held)}
        switches={j for j in range(1,len(q)) if tools[j]!=tools[j-1]}
        boundaries=sorted(fixed)
        for a,b in zip(boundaries,boundaries[1:]):
            if (mount_for is None or tools[a]!=tools[b] or
                any(mount_for(t)!=mount_for(tools[a]) for t in tools[a+1:b+1])):
                fixed.update(j for j in switches if a<j<b)
        anchors=sorted(fixed)
        for left,right in zip(anchors,anchors[1:]):
            if start not in q[left+1:right] or tools[left]!=tools[right]:continue
            if q[left]==q[right]:continue
            saving=t[right]-t[left]-duration_for(robot,q[left],q[right],tools[left])
            if saving>1e-9 and (best is None or saving>best[0]):
                best=(saving,idx,left,right,owner,held)
    if best is None:return None
    saving,idx,left,right,owner,held=best
    op=chain[idx];path=op['incoming_air_path']
    row=optimize_air_path(path,
        duration_for=lambda x,y,t:duration_for(robot,x,y,t),
        verify_edge=lambda x,y,dt,t:verify_edge(robot,x,y,dt,t),
        protected_indices=[*range(left+1),*range(right,len(path['q7']))],
        maximum_new_edges=1,proposal_order='counterexample_rail')
    if not row['changed']:return None
    row.update(robot_id=robot,task_id=op['task_id'],role='incoming_air',operation_id=owner,
               original_path_id=path['proposal_id'])
    new=row['path']
    new.update(candidate_kind='verified_transfer_without_intermediate_return',
               proposal_id='air_refine:'+fingerprint([robot,path['proposal_id'],new['q7'],new['time_s'],new['tool_symbols']])[:40])
    proposed=deepcopy(components);controls=deepcopy(waits)
    if held:controls[robot][owner]=remap_air_wait_nodes(held,new['source_node_indices'])
    proposed['robot_chains'][robot][idx]['incoming_air_path']=new
    proposed.pop('start_delay_hint_sources',None)
    proposed.update(start_delay_hints_s=[dict(execution['start_delays_s'])],
        start_air_node_wait_hints_s=[controls])
    return dict(components=proposed,air_node_waits_s=controls,changes=[row],searches=[row],
                changed=True,accepted=False,joint_verified=False)


def exit_transit_anchor(components,execution):
    """Find the start of a sustained rail/yaw transfer on the limiting exit."""
    ends={e['robot_id']:e['time_s'] for e in execution['common_clock'].get('original_events',())
          if e['event_code']=='EXECUTION_END'}
    if not ends:return None
    arm=max(ends,key=ends.get)
    row=next((x for x in components.get('final_exits',()) if x['robot_id']==arm),None)
    if not row:return None
    path=row['path'];q=path['q7']
    if len(q)<5 or any(path['glue_on']):return None
    if execution.get('air_node_waits_s',{}).get(arm,{}).get('exit:'+arm):return None
    # A rail move with invariant shoulder, elbow and wrist isolates the
    # withdrawal from the transfer. Only propose a shortcut to an existing node.
    def transit(i):
        return (abs(q[i+1][0]-q[i][0])>1e-9 and len(q[i])>2
                and all(abs(x-y)<1e-9 for x,y in zip(q[i][2:],q[i+1][2:])))
    for i in range(2,len(q)-2):
        if not transit(i-1) and transit(i) and transit(i+1):
            return row,i
    return None


def shorten_withdrawal(components,execution,duration_for,verify_edge,mount_for):
    from sdk_air_shortcut import optimize_air_path
    target=exit_transit_anchor(components,execution)
    if not target:return None
    item,k=target
    arm=item['robot_id'];path=item['path']
    tools=path.get('tool_symbols') or [path['tool_symbol']]*len(path['q7'])
    if any(mount_for(t)!=mount_for(tools[0]) for t in tools[1:k+1]):return None
    row=optimize_air_path(path,
        duration_for=lambda x,y,t:duration_for(arm,x,y,t),
        verify_edge=lambda x,y,dt,t:verify_edge(arm,x,y,dt,t),
        protected_indices=range(k,len(tools)),maximum_new_edges=1,proposal_order='counterexample_rail')
    if not row['changed']:return None
    new=row['path']
    row.update(robot_id=arm,task_id=item['task_id'],role='final_exit',operation_id='exit:'+arm,
               original_path_id=path['proposal_id'])
    new.update(candidate_kind='verified_withdrawal_to_transit',
        proposal_id='air_refine:'+fingerprint([arm,path['proposal_id'],new['q7'],new['time_s'],new['tool_symbols']])[:40])
    proposed=deepcopy(components);controls=deepcopy(execution.get('air_node_waits_s',{}))
    next(x for x in proposed['final_exits'] if x['robot_id']==arm)['path']=new
    proposed.pop('start_delay_hint_sources',None)
    proposed.update(start_delay_hints_s=[dict(execution['start_delays_s'])],
        start_air_node_wait_hints_s=[controls])
    return dict(components=proposed,air_node_waits_s=controls,changes=[row],searches=[row],
                changed=True,accepted=False,joint_verified=False)


def advance_reserved_peers(target, incumbent, quantum=.025):
    """Translate a delayed peer into time freed by an earlier arm.

    Keep earlier, independent releases in place and re-align the limiting
    peers with other process windows before full pairwise verification.
    """
    from math import floor
    from schedule_current_execution import align_release_slack
    if any(incumbent.get('air_node_waits_s',{}).values()):return []
    releases=incumbent['start_delays_s']
    events=target['original_events']
    end={e['robot_id']:e['time_s']for e in events if e['event_code']=='EXECUTION_END'}
    previous={e['robot_id']:e['time_s']for e in incumbent['common_clock']['original_events']
              if e['event_code']=='EXECUTION_END'}
    if not end or set(end)!=set(previous) or set(end)!=set(releases):return []
    old_bound=max(end[r]+releases[r] for r in end)
    hints=[];seen=set()
    for arm in sorted(end,key=lambda r:end[r]+releases[r]-previous[r]):
        saving=previous[arm]-releases[arm]-end[arm]
        later=[r for r in releases if releases[r]>releases[arm]
               and releases[r]+end[r]>=old_bound-1e-9]
        if not later or saving<quantum:continue
        slack=min(releases[r]-releases[arm]for r in later)
        shift=quantum*floor((min(slack,saving)+1e-9)/quantum)
        if shift<=0:continue
        shifted={r:round(t-shift,9)if r in later else t for r,t in releases.items()}
        bound=max(end[r]+shifted[r]for r in end)
        if bound>=old_bound-1e-9:continue
        clock=dict(original_events=[dict(e,time_s=e['time_s']+shifted[e['robot_id']])
            for e in events if e['event_code']in ('DISPENSE_START','DISPENSE_END')],Cmax_s=bound)
        aligned=align_release_slack(dict(common_clock=clock,start_delays_s=shifted),end,quantum)
        for delays in [h['delays'] for h in aligned if h['robot'] in later]+[shifted]:
            key=tuple(sorted(delays.items()))
            if key in seen or min(delays.values())<0:continue
            seen.add(key)
            hints.append(dict(start_delays_s=delays,source=dict(kind='advance_reserved_peers',
                exact_release_times=True,changed_robot=arm,released_time_s=shift,
                predicted_Cmax_s=max(end[r]+delays[r]for r in end),inherited_acceptance=False)))
    return hints


def rebase_releases(target, incumbent, previous_trials, quantum=.025):
    """Recombine witnessed releases after changing transfer durations.

    A robot that previously waited to align with a later chain can become
    critical after that chain shortens. Recover earlier releases observed on
    the parent clock, then align processing inside the new completion bound.
    These are proposals. No previous pair clearance travels with a release.
    """
    from math import isfinite
    from schedule_current_execution import align_release_slack
    events=target['original_events']
    base={e['robot_id']:e['time_s']for e in events if e['event_code']=='EXECUTION_END'}
    parent=incumbent['start_delays_s']
    if not base or set(base)!=set(parent) or any(incumbent.get('air_node_waits_s',{}).values()):
        return []
    earliest=dict(parent)
    sources={}
    for trial in previous_trials:
        pair=trial.get('pair_result',{})
        if pair.get('status')!='sampled_pair_clear' or not pair.get('all_pairs_checked'):continue
        if any(trial.get('air_node_waits_s',{}).values()):continue
        delays=trial['start_delays_s']
        if set(delays)!=set(base) or not all(isfinite(t) and t>=0 for t in delays.values()):continue
        for arm,start in delays.items():
            if start<earliest[arm]:
                earliest[arm]=start
                sources[arm]=trial['candidate_index']
    if not sources:return []
    end=max(earliest[r]+base[r]for r in base)
    original=max(parent[r]+base[r]for r in base)
    if end>=original-1e-9:return []
    clock=dict(original_events=[dict(e,time_s=e['time_s']+earliest[e['robot_id']])
            for e in events if e['event_code']in ('DISPENSE_START','DISPENSE_END')],Cmax_s=end)
    shifts=align_release_slack(dict(common_clock=clock,start_delays_s=earliest),base,quantum)
    hints=[]
    for delays in [s['delays']for s in shifts[:2]]+[earliest]:
        if max(delays[r]+base[r]for r in base)>end+1e-8:continue
        hints.append(dict(start_delays_s=delays,source=dict(kind='rebase_after_transfer',
            exact_release_times=True,earlier_release_trials=sources,predicted_Cmax_s=end,
            parent_releases_Cmax_s=original,inherited_acceptance=False)))
    return hints



def refine_current_cycle(station, result, master, modes, paths, components, execution,
                         static, folder, source, progress, *, optimization_budget,
                         operation_started, binding_geometry_queries):
    """Called by the ordinary optimize action; no input-specific recorded paths."""
    import numpy as np
    from curve_mode_planner import _tcp_axis_radii
    from paper_cooperative_runtime import check_selected_static, edge_key, read, save, tool_group, _processing_feedback_context
    from publish_current_execution import prepare_publication, overlap_statistics
    from schedule_current_execution import CurrentPairGeometry, schedule_execution
    from sdk_air_shortcut import verification_sample_indices, rewrite_air_plan
    if perf_counter()>=optimization_budget['deadline_s']:return None
    root=folder/'cycle_optimization/air_refinement';root.mkdir(parents=True,exist_ok=True)
    context=dict(physical=station.paper_physical_components,profile_id=components['profile_id'],
        frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],
            e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
            for r,v in station.scenario.profile.to_dict()['robots'].items()},
        body_shifts_m=[0.,-.001,.001],thresholds_m=dict(body=.001,self=.001),
        sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004))
    cache=root/fingerprint(context);cache.mkdir(exist_ok=True)
    save(cache/'context.json',context)
    index=0
    while(root/f'attempt_{index:03d}').exists():index+=1
    attempt=root/f'attempt_{index:03d}';attempt.mkdir()
    edges=read(cache/'edges.json')if(cache/'edges.json').exists()else{}
    for part in static['components']:
        for ref in part.get('edge_references',[]):edges.setdefault(ref['edge_id'],ref['receipt'])
    observed={};fresh=reused=0;radii={};failures={}
    observations=cache/'static_observations.jsonl'
    def pose_key(robot,tool,q):return fingerprint([robot,tool_group(station,tool),q])
    if observations.exists():
        for line in observations.read_text('utf-8').splitlines():
            row=json.loads(line);observed[pose_key(row['robot_id'],row['tool_symbol'],row['q7'])]=row
    counts=read(cache/'search_counts.json')if(cache/'search_counts.json').exists()else{}
    # Timing failures refer to an allocation's actual commanded paths. Reuse
    # them to choose a blocking air motion, including an earlier-finishing arm.
    from current_verified_playback import component_command_fingerprint
    command_binding=component_command_fingerprint(components)
    temporal_conflicts=[]
    for directory in sorted((folder/'cycle_optimization').glob('attempt_*')):
        file=directory/'execution_components.json'
        if not file.exists()or component_command_fingerprint(read(file))!=command_binding:continue
        for candidate in sorted(directory.glob('candidate_*.json')):
            trial=read(candidate)
            if trial.get('pair_result',{}).get('status')=='conflict':temporal_conflicts.append(trial)
    config=read(station.root/'station_config.json')
    limits=np.r_[config['planning_rail_speed_limit_m_s'],np.deg2rad(config['planning_joint_speed_limits_deg_s'])]
    limits[0]=min(limits[0],result['settings']['rail_speed_m_s'])
    air_speed=min(config['air_tcp_speed_limit_m_s'],result['settings']['air_speed_m_s'])
    deadline=min(optimization_budget['deadline_s'],perf_counter()+max(1.,(optimization_budget['deadline_s']-perf_counter())*.35))
    def duration(robot,a,b,tool):
        key=robot,tool
        if key not in radii:radii[key]=_tcp_axis_radii(source.arm(robot,tool))
        delta=np.abs(np.asarray(b)-np.asarray(a))
        return max(float(np.max(delta/limits)),float(delta[0]+radii[key]@delta[1:])/air_speed,1e-9)
    last_progress=perf_counter()
    def verify(robot,a,b,dt,tool):
        nonlocal fresh,reused,last_progress
        key=edge_key(robot,tool_group(station,tool),a,b,dt)
        inverse=edge_key(robot,tool_group(station,tool),b,a,dt)
        old=edges.get(key)
        if old is None and edges.get(inverse,{}).get('status')=='passed':old=edges[inverse]
        if old is not None and old.get('status')in('passed','actual_collision_or_clearance'):
            reused+=1
            return dict(old,valid=old['status']=='passed')
        count=max(1,ceil(dt/.025),ceil(abs(b[0]-a[0])/.004),*(ceil(abs(y-x)/.01)for x,y in zip(a[1:],b[1:])))
        fractions=failures.setdefault(robot,[])
        for checked,i in enumerate(verification_sample_indices(count,priority_fractions=fractions[-8:]),1):
            q=a if i==0 else b if i==count else[x+(y-x)*i/count for x,y in zip(a,b)]
            signature=pose_key(robot,tool,q);answer=observed.get(signature)
            if answer is None:
                if perf_counter()>=deadline or fresh>=4000:
                    return dict(valid=False,status='budget_pending',required_samples=count+1,checked_samples=checked-1)
                answer=source.check_static(robot,tool,q);observed[signature]=answer;fresh+=1
                with observations.open('a',encoding='utf-8')as f:f.write(json.dumps(answer,separators=(',',':'))+'\n')
            else:reused+=1
            if perf_counter()-last_progress>=2.:
                progress(dict(stage='air_path_refinement',robot_id=robot,new_queries=fresh,reused=reused,
                    message=f'{robot} 空程连接：实际查询 {fresh}，复用 {reused}'))
                last_progress=perf_counter()
            if not answer['valid']:
                fractions.append(i/count)
                evidence=dict(valid=False,status='actual_collision_or_clearance',failed_sample_index=i,
                    required_samples=count+1,checked_samples=checked,failure=answer)
                edges[key]=evidence;save(cache/'edges.json',edges);return evidence
        evidence=dict(valid=True,status='passed',source='current_optimize_actual_static_queries',
            edge_id=key,required_samples=count+1,checked_samples=count+1,observation_file=str(observations),
            sampling=context['sampling'],body_shifts_m=context['body_shifts_m'],thresholds_m=context['thresholds_m'])
        edges[key]=evidence;save(cache/'edges.json',edges);return evidence
    from sdk_air_retiming import propose_qualified_air_retiming
    from sdk_joint_air_clock import propose_qualified_joint_air_retiming,transport_joint_air_static_receipt
    proposal=return_shortcut(components,execution,duration,verify,
        mount_for=lambda t:tool_group(station,t))
    if proposal is None:
        proposal=shorten_withdrawal(components,execution,duration,verify,lambda t:tool_group(station,t))
    if proposal is None:
        proposal=propose_qualified_joint_air_retiming(station,components,execution,source,settings=result['settings'],
            deadline_s=min(deadline,perf_counter()+20.),progress=progress)
    if not proposal['changed']:
        proposal=propose_qualified_air_retiming(station,components,execution,source,settings=result['settings'],
        deadline_s=min(deadline,perf_counter()+20.))
    if not proposal['changed'] and perf_counter()<deadline:
        from sdk_rail_turns import propose_exit_turns
        # Recover only the failed exit at the same parent clock. A counterexample
        # never certifies an alternative or excludes the robot's process route.
        failed=set()
        for file in root.glob('attempt_*/exit_feedback.json'):
            row=read(file)
            if row['parent_clock']==execution['common_clock']['clock_sha256']:
                failed.update(tuple(x) for x in row['failed'])
        proposal=propose_exit_turns(components,execution,arm_for=source.arm,limits=limits,
            air_speed=air_speed,verify_edge=verify,deadline_s=deadline,conflicts=failed)
    if not proposal['changed']:
        proposal=propose_air_refinement(components,execution,duration_for=duration,verify_edge=verify,
            maximum_paths=min(2,len(components['robot_chains'])),
            edge_budget_for=lambda path:counts.get(fingerprint(path),0)+64,
            temporal_conflicts=temporal_conflicts)
    for row in proposal['searches']:
        owner=next((op['incoming_air_path']for op in components['robot_chains'][row['robot_id']]
            if op['task_id']==row['task_id']),None)if row['role']=='incoming_air'else next(
                op['path']for op in components['final_exits']if op['robot_id']==row['robot_id'])
        tested=row['tested_edges'];counts[fingerprint(owner)]=len(tested)-(bool(tested)and tested[-1]['evidence'].get('status')=='budget_pending')
    save(cache/'search_counts.json',counts);save(attempt/'proposal.json',proposal)
    feedback=dict(attempt=attempt.relative_to(folder).as_posix(),geometry_queries=fresh,
        static_pose_queries=fresh,pair_queries=0,changed=proposal['changed'],accepted=False,
        candidate_operation_count=len(proposal['changes']),source_clock_sha256=execution['common_clock']['clock_sha256'],
        candidate_methods=sorted({r['path'].get('candidate_kind','oracle_qualified_shortcut')for r in proposal['changes']}))
    result['air_refinement_feedback']=feedback
    contact_queries=0
    if not proposal['changed'] and perf_counter()<optimization_budget['deadline_s']:
        from sdk_air_contact_recovery import recover_failed_air_span
        remaining=max(0.,optimization_budget['deadline_s']-perf_counter())
        recovery=recover_failed_air_span(station,components,execution,proposal,source,modes,cache,progress,
            deadline_s=perf_counter()+remaining*.6,motion_settings=result['settings'])
        contact_queries=recovery['geometry_queries']
        result['air_contact_recovery_feedback']=recovery
        feedback.update(geometry_queries=feedback['geometry_queries']+contact_queries,
            contact_recovery_queries=contact_queries,changed=proposal['changed'],candidate_operation_count=len(proposal['changes']),
            candidate_methods=sorted({r['path'].get('candidate_kind','oracle_qualified_shortcut')for r in proposal['changes']}))
        save(attempt/'contact_recovery.json',recovery);save(attempt/'proposal.json',proposal)
    if not proposal['changed']:return None
    proposed=proposal['components'];release_hints=[]
    if proposal.get('timing_qualification'):
        from compose_current_execution import compose_execution
        from sdk_air_retiming import propose_retiming_phase_hints
        raw=compose_execution(proposed,[],station.scenario.profile,air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
        target=dict(common_clock=dict(original_events=raw['original_events']))
        processing_groups=[];overlap_file=folder/'processing_overlap.json'
        if overlap_file.exists():
            old_overlap=read(overlap_file)
            if old_overlap.get('profile_id')==components['profile_id']and old_overlap.get('run_id')==components['run_id']:
                for delays,group in zip(old_overlap['start_delay_hints_s'],old_overlap['start_delay_hint_sources']):
                    processing_groups.append(dict(selected_tasks=group['selected_tasks'],
                        phase_start_s={r:t['process_start_s']+delays[r]for r,t in group['selected_tasks'].items()}))
        hints=propose_retiming_phase_hints(execution,target,
            minimum_overlap_s=overlap_statistics(execution['common_clock'])['glue_on']['all_robot_s'],processing_groups=processing_groups)
        release_hints=hints
        previous_delays=proposed['start_delay_hints_s'];previous_waits=proposed['start_air_node_wait_hints_s']
        proposed['start_delay_hints_s']=[h['start_delays_s']for h in hints]+previous_delays
        proposed['start_air_node_wait_hints_s']=[deepcopy(proposal['air_node_waits_s'])for h in hints]+previous_waits
        proposed['start_delay_hint_sources']=[h['source']for h in hints]+[{}for _ in previous_delays]
        feedback['retiming_processing_group_hints']=len(hints)
        save(attempt/'proposal.json',proposal)
    if not release_hints and not any(proposal['air_node_waits_s'].values()):
        from compose_current_execution import compose_execution
        events=compose_execution(proposed,[],station.scenario.profile,events_only=True)
        history=(read(p) for p in sorted(folder.glob('candidate_*.json')))
        rebased=advance_reserved_peers(events,execution)+rebase_releases(events,execution,history)
        if rebased:
            before=proposed['start_delay_hints_s']
            sources=proposed.get('start_delay_hint_sources') or [{} for _ in before]
            proposed['start_delay_hints_s']=[h['start_delays_s']for h in rebased]+before
            proposed['start_air_node_wait_hints_s']=[{}for _ in rebased]+proposed['start_air_node_wait_hints_s']
            proposed['start_delay_hint_sources']=[h['source']for h in rebased]+sources
            feedback['rebased_releases']=len(rebased)
            save(attempt/'proposal.json',proposal)
    save(attempt/'execution_components.json',proposed)
    save(attempt/'input_context.json',dict(binding=_processing_feedback_context(station,proposed)))
    from sdk_air_retiming import transport_air_static_receipts
    transported=transport_air_static_receipts(proposal['changes'],edges,
        lambda robot,tool,a,b,dt:edge_key(robot,tool_group(station,tool),a,b,dt),sampling=context['sampling'])
    edges.update(transported);feedback['retimed_static_edges_reused']=len(transported)
    save(attempt/'static_edges.json',{key:value for key,value in edges.items()if value.get('status')=='passed'})
    if proposal.get('common_time_map'):
        save(attempt/'source_static_receipt.json',static)
        save(attempt/'common_time_map.json',proposal['common_time_map'])
        checked_static=transport_joint_air_static_receipt(components,proposed,static,
            source_physical=station.paper_physical_components,current_physical=station.paper_physical_components,
            source_reference=(attempt.relative_to(folder)/'source_static_receipt.json').as_posix())
        feedback['same_curve_static_components_reused']=len(checked_static['components'])
        save(attempt/'selected_static_receipt.json',checked_static)
    else:
        checked_static=check_selected_static(station,proposed,source,attempt,progress,verified_modes=modes)
    feedback['geometry_queries']+=checked_static['geometry_queries']
    if checked_static['status']!='complete':return None
    pair_file=attempt/'pair_observations.jsonl';cert_file=attempt/'pair_certificates.jsonl'
    with pair_file.open('a',encoding='utf-8',buffering=1)as stream,cert_file.open('a',encoding='utf-8',buffering=1)as certificates:
        oracle=CurrentPairGeometry(source,station.scenario.profile,
            on_certificate_record=lambda row:certificates.write(json.dumps(row,separators=(',',':'))+'\n'))
        from temporal_reservation_policy import make_temporal_proposal_ranker
        neural_ranker=make_temporal_proposal_ranker(station.scenario.profile,oracle,station=station)
        if proposal.get('exit_trials') and len(proposed['robot_chains'])==4 and proposal['air_node_waits_s']:
            from sdk_paired_releases import joint_release_hints
            from sdk_exchange_runtime import rank_exchange_hints
            from compose_current_execution import compose_execution
            from sdk_exchange_search import _order_events,_concurrency
            profile=station.scenario.profile
            starts={r:execution['start_delays_s'].get(r,0.)for r in proposed['robot_chains']}
            current=compose_execution(proposed,[],profile,start_delays_s=starts,
                            air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
            spans,ends,_,_=_order_events(current)
            common=_concurrency(spans,{})
            pair=sorted(ends,key=ends.get)[:2]
            reference=dict(pair_start_delays_s={r:starts[r]for r in pair},start_delays_s=starts,
                air_node_waits_s=proposal['air_node_waits_s'],predicted_Cmax_s=current['Cmax_s'],
                predicted_all_robot_processing_s=common[4],concurrency_s=common)
            now=perf_counter()
            extra,stats=joint_release_hints(proposed,profile,reference,oracle,
                deadline_s=now+max(0.,optimization_budget['deadline_s']-now)/3)
            if extra:
                ranked=rank_exchange_hints(proposed,profile,extra,neural_ranker,
                    execution['common_clock']['clock_sha256'],execution['common_clock']['Cmax_s'])
                proposed['start_delay_hints_s'][:0]=[v['start_delays_s']for v in ranked]
                proposed['start_air_node_wait_hints_s'][:0]=[v['air_node_waits_s']for v in ranked]
                proposed['start_delay_hint_sources'][:0]=[v['source']for v in ranked]
                save(attempt/'execution_components.json',proposed)
            save(attempt/'paired_releases.json',dict(options=extra,stats=stats,ranking=neural_ranker.summary()))
        if release_hints:
            ranked=neural_ranker.order_release_hints(proposed,release_hints,proposal['air_node_waits_s'],
                completion_bound_s=execution['common_clock']['Cmax_s'])
            proposed['start_delay_hints_s']=[h['start_delays_s']for h in ranked]+previous_delays
            proposed['start_air_node_wait_hints_s']=[deepcopy(proposal['air_node_waits_s'])for h in ranked]+previous_waits
            proposed['start_delay_hint_sources']=[h['source']for h in ranked]+[{}for _ in previous_delays]
            feedback['release_hint_neural_ordering']=neural_ranker.summary()
            save(attempt/'proposal.json',proposal);save(attempt/'execution_components.json',proposed)
        histories=[folder/'pair_observations.jsonl',*sorted((folder/'cycle_optimization').glob('*/pair_observations.jsonl')),
                   *sorted(root.glob('*/pair_observations.jsonl'))]
        for file in histories:
            if file==pair_file or not file.exists():continue
            for line in file.open(encoding='utf-8'):oracle.retain_observation(json.loads(line))
        last_progress=perf_counter()
        def record(row):
            nonlocal last_progress
            if not row['answer'].get('reused_identical_geometry'):stream.write(json.dumps(row,separators=(',',':'))+'\n')
            if perf_counter()-last_progress>=2.:
                progress(dict(stage='air_refinement_common_clock',checking_time_s=row['time_s'],
                    new_pair_queries=oracle.queries,reused=oracle.reused,
                    message=f"空程优化共同时间核验：{row['time_s']:.2f} s，实际查询 {oracle.queries}，复用 {oracle.reused}"))
                last_progress=perf_counter()
        def candidate(row,value):
            save(attempt/f"candidate_{row['candidate_index']:03d}.json",row)
            if row['pair_result'].get('all_pairs_checked'):save(attempt/'best_so_far_execution.json',value)
        temporal=schedule_execution(proposed,[],station.scenario.profile,oracle,max_candidates=12,
            proposal_ranker=neural_ranker,
            on_record=record,on_candidate=candidate,prefer_timing_hints=True,
            minimum_all_robot_processing_overlap_s=overlap_statistics(execution['common_clock'])['glue_on']['all_robot_s'],
            optimization_deadline_s=optimization_budget['deadline_s'],makespan_bound_s=execution['common_clock']['Cmax_s'])
    selected=temporal.pop('selected_execution',None);temporal.pop('first_feasible_execution',None)
    save(attempt/'pair_result.json',temporal)
    feedback.update(pair_queries=oracle.queries,geometry_queries=feedback['geometry_queries']+oracle.queries,
        whole_clock_candidate_available=selected is not None)
    if selected is None:
        if proposal.get('exit_trials'):
            failed=set()
            for file in attempt.glob('candidate_*.json'):
                trial=read(file)
                if trial['start_delays_s']!=execution['start_delays_s'] or trial.get('air_node_waits_s',{})!=proposal['air_node_waits_s']:continue
                pair=trial.get('pair_result',{})
                if pair.get('status')!='conflict':continue
                w=pair['witness']
                for side in ('a','b'):
                    arm=w['robot_'+side]
                    if w['state_'+side].get('phase')!='exit':continue
                    failed.update((arm,x['path']['proposal_id'])for x in proposal['changes']if x['robot_id']==arm)
            if failed:save(attempt/'exit_feedback.json',dict(parent_clock=execution['common_clock']['clock_sha256'],failed=sorted(failed)))
        return None
    save(attempt/'selected_execution.json',selected)
    def score(e):
        overlap=overlap_statistics(e['common_clock'])['glue_on']
        return(round(e['common_clock']['Cmax_s'],9),-round(overlap['all_robot_s'],9),
            round(e['common_clock']['rail_check']['total_rail_distance_m'],9))
    if score(selected)>=score(execution):return None
    library=dict(physical_components=station.paper_physical_components,
        source_task_references={m['task_id']:m['source_task_reference']for m in modes})
    publication=prepare_publication(selected,temporal,checked_static,proposed,library)
    publication['summary']['planning_algorithm_id']=result['planning_algorithm_id']
    save(attempt/'publication.json',publication)
    updated_master,updated_paths=rewrite_air_plan(master,paths,proposal['changes'])
    feedback['accepted']=True
    updated=deepcopy(result);updated.pop('verified_incumbent',None);updated.pop('incumbent_reuse',None)
    proof=dict(publication['summary'],scenario_id=station.scenario.scenario_id,
        paper_assignment_link=dict(run_id=result['run_id'],assignment_id=result['assignment_id']))
    updated.update(status='current_assignment_joint_verified',accepted=True,joint_verified=True,replay_ready=True,
        has_complete_schedule=True,verified_playback=proof,makespan_s=proof['makespan_s'],
        assignment_source='current_assignment_with_refined_air_paths',selected_feasible_Cmax_s=proof['makespan_s'],
        clock_assignment_id=selected['common_clock']['assignment_id'],
        evidence_source=dict(batch_id=publication['batch_id'],clock_sha256=proof['clock_sha256']),
        cooperative_compute_wall_s=perf_counter()-operation_started,
        new_geometry_queries=result['initial_geometry_queries_this_call']+binding_geometry_queries+fresh+contact_queries+checked_static['geometry_queries']+oracle.queries,
        cycle_optimization=dict(status='improved',attempt=attempt.relative_to(folder/'cycle_optimization').as_posix(),
            method='verified_air_refinement',candidate_methods=feedback['candidate_methods'],robot_count=len(proposed['robot_chains']),
            before_Cmax_s=execution['common_clock']['Cmax_s'],after_Cmax_s=proof['makespan_s'],
            source_clock_sha256=execution['common_clock']['clock_sha256'],selected_clock_sha256=proof['clock_sha256'],
            changed_operations=[dict(robot_id=r['robot_id'],task_id=r['task_id'],role=r['role'],before=r['before'],after=r['after'])for r in proposal['changes']],
            new_static_queries=fresh+contact_queries+checked_static['geometry_queries'],new_pair_queries=oracle.queries,
            before_all_robot_s=overlap_statistics(execution['common_clock'])['glue_on']['all_robot_s'],
            after_all_robot_s=proof['motion_overlap']['glue_on']['all_robot_s']))
    if len(proposed['robot_chains'])==4:
        updated['cycle_optimization'].update(before_T4_s=updated['cycle_optimization']['before_all_robot_s'],
                                            after_T4_s=updated['cycle_optimization']['after_all_robot_s'])
    # All actual commands and proofs pass before replacing the selected plan.
    for name,value in [('master.json',updated_master),('transfer_paths.json',updated_paths),
            ('execution_components.json',proposed),('selected_static_receipt.json',checked_static),
            ('static_edges.json',read(attempt/'static_edges.json')),('selected_execution.json',selected),
            ('pair_result.json',temporal),('publication.json',publication),('result.json',updated)]:save(folder/name,value)
    progress(dict(stage='published',completed=1,total=1,
        message=f"空程优化已通过全部机对核验：{execution['common_clock']['Cmax_s']:.2f} → {proof['makespan_s']:.2f} s"))
    return updated
