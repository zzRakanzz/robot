"""Jointly change the release and gun-off waiting policy of a verified assignment."""
from itertools import combinations
from math import ceil
from time import perf_counter
from uuid import uuid4

from compose_current_execution import compose_execution
from schedule_current_execution import CurrentPairGeometry
from sdk_exchange_runtime import draft_child, publish_challenge
from sdk_exchange_search import _concurrency, _order_events, _precedences_met
from sdk_group_retiming import choose_sites, shifts
from sdk_wait_policy import check_changed_interval, order_moves
from sdk_retimed_pairs import check_retimed_pairs
from sdk_slack_overlap import _intervals
from sdk_tail_evidence import _events
from shared_route_common_time import _state, fingerprint
from temporal_reservation_policy import make_temporal_proposal_ranker


def delay_screen(components,profile,controls,baseline,oracle,*,deadline_s,step=.05,precedences=(),prefer_all=False):
    """Reject for a concrete sampled witness. Never supply approval."""
    raw=compose_execution(components,[],profile,events_only=True,**controls)
    spans,ends,state,bounds=_order_events(raw)
    score=_concurrency(spans,{})
    n=len(ends)
    end=max(ends.values())
    result=dict(predicted_Cmax_s=end,processing_overlap=score,step_s=step)
    protect_two = not prefer_all or score[n] <= baseline[n]+1.e-8
    if (score[n]+1.e-8<baseline[n] or (protect_two and score[2]+1.e-8<baseline[2]) or
            not _precedences_met(bounds,{},precedences)):
        return dict(result,status='objective_or_precedence')
    for k in range(ceil(end/step)+1):
        if perf_counter()>=deadline_s:
            return dict(result,status='pending')
        t=min(end,k*step)
        current={r:state(r,min(t,h))for r,h in ends.items()}
        for a,b in combinations(sorted(ends),2):
            answer=oracle(a,current[a],b,current[b])
            if answer['status']!='clear':
                return dict(result,status='conflict',time_s=t,pair=[a,b],
                            lower_bound_m=answer['lower_bound_m'],limiting_parts=answer.get('limiting_parts'),
                            detail=answer['status'])
        if len(oracle.results)>25000:
            oracle.results.clear()
    return dict(result,status='screen_clear')


def _shift_objective(move,spans,bounds,baseline,precedences):
    """Air-hold endpoints never cut an open dispensing interval."""
    robot=move['robot_id']
    def offset(l,h):
        return move['delta_s'] if move['begin_s']<.5*(l+h)<move['end_s'] else 0.
    revised=dict(spans)
    revised[robot]=[(l+offset(l,h),h+offset(l,h)) for l,h in spans[robot]]
    score=_concurrency(revised,{})
    if any(score[k]+1.e-8<baseline[k] for k in (len(spans),2)):
        return None
    if precedences:
        changed={k:(r,l+offset(l,h),h+offset(l,h)) if r==robot else (r,l,h)
                 for k,(r,l,h) in bounds.items()}
        if not _precedences_met(changed,{},precedences):
            return None
    return score[len(spans)]


def repair_screen(components,profile,controls,baseline,oracle,screen,*,deadline_s,precedences=()):
    """Shift adjacent air holds around a sampled failure. Always rescreen."""
    from sdk_hold_shift import hold_shifts
    a,b=screen['pair']
    t=screen['time_s']
    raw=compose_execution(components,[],profile,events_only=True,**controls)
    spans,ends,state,bounds=_order_events(raw)
    nodes={r:[] for r in (a,b)}
    for e in raw['original_events']:
        if e['robot_id'] in nodes:
            nodes[e['robot_id']].append(e)
    witness=dict(robot_a=a,robot_b=b,time_s=t)
    waits=controls['air_node_waits_s']
    alternatives=hold_shifts(nodes,waits,witness)
    # Keep adjacent waits feasible. Beyond half a second try coarser actions.
    if screen.get('limiting_parts'):
        alternatives.extend(x for x in hold_shifts(nodes,waits,witness,step_s=.125,radius_s=4.)
                            if abs(x['delta_s'])>.5)
    count=len(alternatives)
    qualified=[]
    for change in alternatives:
        score=_shift_objective(change,spans,bounds,baseline,precedences)
        if score is not None:
            qualified.append(dict(change,full_overlap_s=score))
    alternatives=order_moves(qualified,screen,state,ends,oracle)
    alternatives.sort(key=lambda v:-round(v['full_overlap_s'],8))
    trace=dict(source=screen,alternatives=count,objective_rejected=count-len(qualified),tested=[],
               learned_priority=any('predicted_score' in x for x in alternatives))
    memory={}
    for change in alternatives:
        if perf_counter()>=deadline_s:
            break
        hit=check_changed_interval(change,screen,state,ends,oracle,memory,deadline_s=deadline_s)
        record=dict(hit,delta_s=change['delta_s'],robot=change['robot_id'],
                    predicted_score=change.get('predicted_score'))
        trace['tested'].append(record)
        if hit['status']!='interval_screen_clear':
            continue
        revised=dict(controls,air_node_waits_s=change['air_node_waits_s'])
        result=delay_screen(components,profile,revised,baseline,oracle,deadline_s=deadline_s,
                            precedences=precedences)
        record['rescreen']=result
        if result['status']=='screen_clear':
            trace['chosen']={k:v for k,v in change.items() if k!='air_node_waits_s'}
            return revised,result,trace
    return controls,screen,trace


def retime_group(station,parent,master,modes,paths,components,execution,static,pairs,library,
                 folder,source,progress,*,deadline_s,align=False,split=False,blocks=False):
    from paper_cooperative_runtime import save
    start=perf_counter()
    clock=execution['common_clock']
    robots,spans,ends=_intervals(execution)
    if len(robots)<3 or (not split and not all(spans.values())) or perf_counter()>=deadline_s:
        return None
    nodes=_events(clock,robots)
    starts=execution['start_delays_s']
    baseline=_concurrency(spans,{})
    if blocks:
        from sdk_reservation_windows import reservation_windows, rank_windows
        proposals=reservation_windows(station.scenario.profile,nodes,spans,ends,starts,
            execution.get('air_node_waits_s',{}),deadline_s=deadline_s)
    elif split:
        from sdk_split_windows import split_proposals, select_split_site
        proposals,sites=split_proposals(nodes,spans,starts,execution.get('air_node_waits_s',{}),
                deadline_s=deadline_s,precedences=parent['constraint'].get('precedences',()))
    elif align:
        from sdk_overlap_windows import overlap_windows
        proposals=overlap_windows(execution,parent['group_retiming'],
                                  precedences=parent['constraint'].get('precedences',()))
    else:
        proposals=shifts(nodes,spans,ends,starts,deadline_s=deadline_s)
    if not proposals:
        return None
    times={r:[n['time_s'] for n in rows] for r,rows in nodes.items()}
    def state(r,t):
        return _state(nodes[r],t,times[r])
    profile=station.scenario.profile
    oracle=CurrentPairGeometry(source,profile)
    ranker=make_temporal_proposal_ranker(profile,oracle,station=station)
    if blocks:
        proposals=rank_windows(proposals,components,profile,ranker,deadline_s=deadline_s)
    report=dict(source_clock_sha256=clock['clock_sha256'],trials=[],candidate_count=len(proposals))
    root=folder/'cycle_optimization'
    root.mkdir(parents=True,exist_ok=True)
    log=root/('reservation_windows.json' if blocks else 'group_retiming.json')
    progress(dict(stage='group_retiming',message=f'分段调时生成 {len(proposals)} 组启动和等待方案'))
    for proposal in proposals:
        if perf_counter()>=deadline_s:
            break
        if split:
            action=select_split_site(proposal,sites,starts,execution.get('air_node_waits_s',{}),
                                     components,profile,ranker,oracle,deadline_s)
            if action is None:
                continue
        elif align or blocks:
            action=proposal['controls'],[]
        else:
            action=choose_sites(proposal,starts,execution.get('air_node_waits_s',{}),state,ranker,
                                deadline_s=deadline_s)
        if not action:
            break
        controls,decisions=action
        detail={k:v for k,v in proposal.items() if k not in ('changes','controls')}
        trial=dict(proposal=detail,controls=controls,decisions=decisions)
        report['trials'].append(trial)
        report['temporal_neural_ranking']=ranker.summary()
        save(log,report)
        trial['screen']=delay_screen(components,profile,controls,baseline,oracle,deadline_s=deadline_s,prefer_all=blocks,
            precedences=parent['constraint'].get('precedences',()))
        if not split and not blocks and trial['screen']['status']=='conflict' and perf_counter()<deadline_s:
            controls,trial['screen'],trial['repair']=repair_screen(
                components,profile,controls,baseline,oracle,trial['screen'],deadline_s=deadline_s,
                precedences=parent['constraint'].get('precedences',()))
            trial['controls']=controls
        save(log,report)
        if trial['screen']['status']!='screen_clear' or perf_counter()>=deadline_s:
            continue
        # Keep the complete parent available for replay. A timing edit changes the
        # batch and execution id, not the task assignment or static motion paths.
        revised=dict(master,run_id=uuid4().hex)
        child=draft_child(parent,revised,parent['assignments'],'group_retiming')
        proposed=dict(components,run_id=child['run_id'])
        checked=dict(static,execution_component_run_id=child['run_id'],
                     prior_static_sha256=fingerprint(static))
        progress(dict(stage='group_compose',message='核验分段等待后的全部指令及各机对净距'))
        selected=compose_execution(proposed,[],profile,**controls)
        after=selected['common_clock']
        if (after['Cmax_s']>clock['Cmax_s']+1.e-8 or
            after['rail_check']['total_rail_distance_m']>clock['rail_check']['total_rail_distance_m']+1.e-8):
            trial['status']='no_improvement'
            del selected,after
            continue
        last=perf_counter()
        def observe(row):
            nonlocal last
            if perf_counter()-last>8.:
                last=perf_counter()
                progress(dict(stage='group_clock',time_s=row['time_s'],new_pair_queries=oracle.queries,
                              message=f"分段等待后的机间核验已到 {row['time_s']:.2f} 秒"))
        temporal=check_retimed_pairs(clock,after,pairs,oracle,source_physical=parent['physical_components'],
                          current_physical=station.paper_physical_components,on_record=observe)
        trial.update(status=temporal['status'],inherited_pairs=temporal['inherited_pairs'],
                     fresh_pair_checks=temporal['fresh_pair_checks'])
        if not temporal['pair_schedule_verified']:
            trial['witness']=temporal['selected_pair_result']['witness']
            save(log,report)
            del selected,after
            continue
        info=temporal['pair_query_accounting']
        info.update(screen_and_rejected_calls=oracle.queries-info['native_calls'],native_calls=oracle.queries,
                    exact_reuse=oracle.reused)
        child.update(group_retiming=dict(
            source_clock_sha256=clock['clock_sha256'],final_clock_sha256=after['clock_sha256'],
            controls=controls,proposal=detail,decisions=decisions))
        if not align:
            child['temporal_neural_ranking']=ranker.summary()
        if 'repair' in trial:
            child['group_retiming']['repair']=trial['repair']
        scope=('neural_reservation_windows' if blocks else 'split_reservations' if split
               else 'overlap_windows' if align else 'neural_group_retiming')
        successor=publish_challenge(station,parent,child,proposed,checked,revised,modes,paths,library,
              selected,temporal,clock,baseline,report,progress,start,scope=scope)
        if successor:
            report['successor_run_id']=successor['run_id']
            save(log,report)
            return successor
        del selected,after
    save(log,report)
    return None

