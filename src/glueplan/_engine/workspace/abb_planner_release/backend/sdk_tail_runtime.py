"""Optimize the critical suffix without spending an existing all-arm overlap."""
from time import perf_counter

from compose_current_execution import compose_execution
from sdk_exchange_search import _concurrency, _order_events, _precedences_met
from sdk_exchange_runtime import draft_child, publish_challenge
from sdk_slack_overlap import _intersect, _intervals
from sdk_tail_order import tail_orders, compile_tail, _duration
from sdk_tail_static import TailReview
from sdk_tail_evidence import check_tail_pairs
from schedule_current_execution import CurrentPairGeometry


def critical_suffix(execution):
    robots,spans,ends=_intervals(execution)
    if len(robots)<2 or not all(spans.values()):
        return None
    latest=sorted(ends,key=ends.get,reverse=True)
    if ends[latest[0]]<=ends[latest[1]]+1.e-8:
        return None
    joint=spans[robots[0]]
    for other in robots[1:]:
        joint=_intersect(joint,spans[other])
    return latest[0], joint[-1][1] if joint else 0., _concurrency(spans,{})


def _ranked_suffixes(candidates,execution,robot,original_controls,deadline_s):
    """Pair each critical suffix with earlier holds on peer arms and score actual glue time."""
    from sdk_suffix_waits import prepare_suffix_waits
    _,spans,ends=_intervals(execution)
    retime=prepare_suffix_waits(execution,spans,ends,robot)
    result=[]
    for trial,choice in candidates:
        if perf_counter()>=deadline_s:
            break
        first=choice['first_index']
        changed=spans[robot][:first]
        clock=choice['prefix_end_s']
        for op in trial['robot_chains'][robot][first:]:
            clock+=_duration(op['incoming_air_path'])
            end=clock+_duration(op['process'])
            changed.append((clock,end))
            clock=end
        controls,revised=retime(changed)
        original=dict(spans)
        original[robot]=changed
        proposals=[(original_controls,original)]
        if controls!=original_controls:
            proposals.append((controls,revised))
        for settings,intervals in proposals:
            score=_concurrency(intervals,{})
            spent=sum(dt for owners in settings['air_node_waits_s'].values()
                      for actions in owners.values() for dt in actions.values())
            key=(-round(choice['saved_s'],8),-round(score[len(ends)],8),-round(score[2],8),
                 spent,-choice['rail_saved_m'])
            result.append((key,trial,choice,settings))
    return [v[1:] for v in sorted(result,key=lambda v:v[0])]


def screen_suffix(components,profile,controls,proposal,minimum,oracle,deadline_s,*,step_s=.05,
                  changed_peers=(),precedences=()):
    """Screen all changed arms against the complete roster, including parked arms."""
    from math import ceil
    from itertools import combinations
    robot=proposal['changed_robot']
    raw=compose_execution(components,[],profile,events_only=True,**controls)
    spans,ends,state,bounds=_order_events(raw)
    duration=max(ends.values())
    overlap=_concurrency(spans,{})
    info=dict(predicted_Cmax_s=duration,processing_overlap=overlap,step_s=step_s)
    if overlap[len(ends)] < minimum-1.e-8:
        return dict(info,status='overlap_loss')
    if not _precedences_met(bounds,{},precedences):
        return dict(info,status='precedence_violation')
    changed={robot,*changed_peers}
    changed.update(r for r,ids in proposal.get('interval_selection',{}).items() if ids)
    if proposal.get('concurrent_exit'):
        changed.add(proposal['concurrent_exit']['robot_id'])
    pairs=[(a,b)for a,b in combinations([robot]+sorted(set(ends)-{robot}),2) if a in changed or b in changed]
    at=0. if changed_peers else proposal['prefix_end_s']
    for k in range(ceil((duration-at)/step_s)+1):
        if perf_counter()>=deadline_s:
            return dict(info,status='pending')
        t=min(duration,at+k*step_s)
        states={r:state(r,min(t,h))for r,h in ends.items()}
        for a,b in pairs:
            arm,peer=states[a],states[b]
            result=oracle(a,arm,b,peer)
            if result['status']!='clear':
                return dict(info,status='peer_conflict',pair=[a,b],robot_id=b,time_s=t,
                            task_id=arm.get('seam_id'),peer_task_id=peer.get('seam_id'),
                            lower_bound_m=result['lower_bound_m'])
        if changed_peers and len(oracle.results)>25000:
            oracle.results.clear()
    return dict(info,status='screen_clear')


def refine_suffix(station,parent,master,modes,components,execution,receipt,pairs,library,
                  folder,source,progress,*,deadline_s,terminal=False,retime=False,paired=False,shared_gap=False):
    from paper_air_feedback import _physical_tool_groups
    from paper_cooperative_runtime import execution_components,save
    if not all(components['robot_chains'].values()) or len(components['robot_chains'])<2:
        return None
    start=perf_counter()
    found=critical_suffix(execution)
    if not found or start>=deadline_s:return None
    r,protected,original=found
    parent_clock=execution['common_clock']
    controls={k:execution[k] for k in ('start_delays_s','air_node_waits_s')}
    precedences=parent['constraint'].get('precedences',())
    profile=station.scenario.profile
    source_physical=parent['physical_components']
    review=TailReview(station,source,components,receipt,physical=source_physical)
    if terminal:
        import numpy as np
        from sdk_tail_shortcuts import terminal_candidates
        config=station.config
        limits=np.r_[min(config['planning_rail_speed_limit_m_s'],parent['settings']['rail_speed_m_s']),
                     np.deg2rad(config['planning_joint_speed_limits_deg_s'])]
        speed=min(config['air_tcp_speed_limit_m_s'],parent['settings']['air_speed_m_s'])
        kwargs=dict(arm_for=source.arm,limits=limits,air_speed=speed,
                    deadline_s=start+.55*(deadline_s-start),progress=progress)
        if shared_gap:
            from sdk_joint_intervals import shared_gap_candidates
            stagger=parent.get('optimization_last_stage')=='execution_options'
            candidates=shared_gap_candidates(components,execution,r,review,stagger=stagger,**kwargs)
        elif paired:
            from sdk_joint_intervals import joint_candidates
            candidates=joint_candidates(components,execution,r,review,**kwargs)
        else:
            candidates=terminal_candidates(components,execution,r,review,retime=retime,**kwargs)
    else:
        groups=_physical_tool_groups(station,source,r)
        options=tail_orders(components,controls,r,physical_groups=groups,earliest_s=protected,
                            deadline_s=deadline_s,keep=24,precedences=precedences)
        candidates=_ranked_suffixes(options,execution,r,controls,deadline_s) if options else []
    if not candidates:return None
    oracle=CurrentPairGeometry(source,profile)
    trace=dict(source_clock_sha256=parent_clock['clock_sha256'],last_shared_end_s=protected,
               changed_robot=r,candidates=0 if shared_gap else len(candidates),trials=[])
    root=folder/'cycle_optimization'
    root.mkdir(parents=True,exist_ok=True)
    log=root/('shared_gap.json' if shared_gap else 'joint_intervals.json' if paired else 'terminal_retime.json' if retime else 'terminal_shortcuts.json' if terminal else 'tail_orders.json')
    for trial,choice,revised in candidates:
        if shared_gap:trace['candidates']+=1
        if perf_counter()>=deadline_s:break
        if choice['saved_s']<=1e-8 or choice['rail_saved_m']< -1.e-8:continue
        label='沿原路线调整关胶速度' if retime else '缩短回位和关胶转场' if terminal else '调整顺序，复查转场'
        progress(dict(stage='tail_order',robot_id=r,message=f"{r} 从 {choice['prefix_end_s']:.2f} 秒起{label}"))
        changed=[p for p,w in revised['air_node_waits_s'].items() if controls['air_node_waits_s'].get(p)!=w]
        changed.extend(p for p in controls['air_node_waits_s'] if p not in revised['air_node_waits_s'])
        for arm,credit in choice.get('released_starts',{}).items():
            if (controls['start_delays_s'][arm]!=credit['before_s'] or
                    revised['start_delays_s'][arm]!=credit['after_s']):
                raise ValueError('Start release differs from applied control')
            changed.append(arm)
        screen=screen_suffix(trial,profile,revised,choice,original[len(profile.robot_ids)],oracle,
                             deadline_s,changed_peers=() if shared_gap else changed,precedences=precedences)
        item=dict(proposal=choice,screen=screen,controls=revised,changed_wait_arms=changed)
        trace['trials'].append(item)
        save(log,trace)
        if screen['status']!='screen_clear' or (terminal and any(
                screen['processing_overlap'][k]+1.e-8<v for k,v in original.items() if k>=2)):continue
        new_master,assignments,paths=compile_tail(components,master,trial,parent['constraint'])
        child=draft_child(parent,new_master,assignments,
                          'verified_terminal_air_refinement' if terminal else 'verified_air_graph_suffix_order')
        proposed=execution_components(child,new_master,modes,paths)
        checked=review.receipt(proposed,deadline_s)
        item['static_passed']=checked is not None
        if not checked or perf_counter()>=deadline_s:continue
        progress(dict(stage='tail_compose',robot_id=r,message='按优化后的运动指令合成各臂的共同时间表'))
        selected=compose_execution(proposed,[],profile,**revised)
        clock=selected['common_clock']
        if (clock['Cmax_s'] >= parent_clock['Cmax_s']-1e-8 or
            clock['rail_check']['total_rail_distance_m']>parent_clock['rail_check']['total_rail_distance_m']+1e-8):
            item['status']='non_improving'
            del selected,clock
            continue
        last=perf_counter()
        def observe(evt):
            nonlocal last
            if len(oracle.results)>25000:oracle.results.clear()
            if perf_counter()-last>5:
                last=perf_counter()
                progress(dict(stage='tail_check',time_s=evt['time_s'],new_pair_queries=oracle.queries,
                              message=f"核验新顺序下所有机对，当前仿真时间 {evt['time_s']:.2f} 秒"))
        result=check_tail_pairs(parent_clock,clock,pairs,oracle,source_physical=source_physical,
                         current_physical=station.paper_physical_components,on_record=observe)
        item.update(inherited_pairs=result['inherited_pairs'],fresh_pair_checks=result['fresh_pair_checks'],
                    status=result['status'])
        if not result['pair_schedule_verified']:
            item['witness']=result['selected_pair_result'].get('witness')
            save(log,trace)
            del selected,clock
            continue
        result['pair_query_accounting']=dict(native_calls=oracle.queries,exact_reuse=oracle.reused,
            scope='screening and complete suffix after an identical prefix',
            prefix_rows=result['prefix_rows'],inherited_pairs=result['inherited_pairs'],
            fresh_pair_checks=result['fresh_pair_checks'])
        child['tail_refinement']=dict(choice,controls=revised,changed_wait_arms=changed,
            source_clock_sha256=parent_clock['clock_sha256'],
            final_clock_sha256=clock['clock_sha256'],accepted=True,joint_verified=True)
        improved=publish_challenge(station,parent,child,proposed,checked,new_master,modes,paths,library,
            selected,result,parent_clock,original,trace,progress,start,
            scope='offset_reservations' if choice.get('offset_overlap_s') else 'shared_gap_retiming' if shared_gap else 'joint_interval_retiming' if paired else 'terminal_air_retiming' if retime else 'terminal_air_refinement' if terminal else 'critical_suffix_order')
        if improved:
            trace.update(successor_run_id=improved['run_id'])
            save(log,trace)
            return improved
    save(log,trace)
    return None

