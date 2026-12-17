"""Choose missing execution options from measured chain slack and fixed rails.

The value used here ranks geometric work, not executable allocation cost. A
returned arm/curve pair still needs continuous IK, entry, exit and peer checks.
"""
from math import sqrt


def _distance_to_rail(point, robot):
    origin=[row[3] for row in robot['world_from_base_zero_m'][:3]]
    axis=robot['e1_world_displacement_per_m']
    lo,hi=robot['fixed_rail_interval_m']
    norm=sum(x*x for x in axis)
    if norm<=0:raise ValueError('Registered rail direction must be nonzero')
    e1=max(lo,min(hi,sum((x-a)*v for x,a,v in zip(point,origin,axis))/norm))
    return sqrt(sum((x-a-v*e1)**2 for x,a,v in zip(point,origin,axis)))


def removable_excursions(components,execution):
    """Measure closed gun-off excursions using exact shared state, never IDs.

    Only operations with no retained wait on either adjoining path qualify.
    The returned savings refer to deleting a loop on the donor alone.
    """
    waits=execution.get('air_node_waits_s',{})
    result={}
    def states(path):
        tools=path.get('tool_symbols') or [path['tool_symbol']]*len(path['q7'])
        return ((tuple(q),tool)for q,tool in zip(path['q7'],tools,strict=True))
    exits={row['robot_id']:row['path'] for row in components['final_exits']}
    for robot,chain in components['robot_chains'].items():
        if not chain:continue
        paths=[op['incoming_air_path']for op in chain]+[exits[robot]]
        ids=['air:'+robot+':'+op['task_id']for op in chain]+['exit:'+robot]
        for k,op in enumerate(chain):
            if any(waits.get(robot,{}).get(key)for key in ids[k:k+2]):continue
            before,after=paths[k:k+2]
            if not before or not after or any(before['glue_on'])or any(after['glue_on']):continue
            anchor={}
            for i,key in enumerate(states(before)):anchor.setdefault(key,i)
            best=None
            for j,key in enumerate(states(after)):
                if key not in anchor:continue
                i=anchor[key]
                cost=before['time_s'][-1]-before['time_s'][i]+after['time_s'][j]-after['time_s'][0]
                if best is None or cost>best[0]:best=(cost,i,j)
            if best is not None:
                result[op['task_id']]=dict(in_node=best[1],out_node=best[2],
                    donor_motion_s=best[0]+op['process']['time_s'][-1]-op['process']['time_s'][0])
    return result


def rail_insertion(windows, paths):
    """Minimum extra E1 travel against each existing gun-off transfer.

    Project the previous E1 onto successive intervals in source order.
    The final projection back to the fixed exit includes the return trip.
    """
    best=None
    for slot,(start,end,old) in enumerate(paths):
        e=start
        distance=0.
        for lo,hi in windows:
            nxt=min(max(e,lo),hi)
            distance+=abs(nxt-e)
            e=nxt
        distance+=abs(end-e)
        candidate=(distance-old,distance,slot)
        if best is None or candidate<best:best=candidate
    if best is None:return None
    return dict(delta_lower_bound_m=best[0],travel_lower_bound_m=best[1],slot=best[2])


def execution_reach_screen(station,geometry,components,execution,eligible,points):
    from sdk_reach_envelope import rail_envelope,point_rail_windows
    from process_accuracy import SOURCE_POSITION_TOLERANCE_M
    models={};summary={};eliminated=0;checks=0
    transfers={}
    exits={row['robot_id']:row['path'] for row in components['final_exits']}
    for rid,chain in components['robot_chains'].items():
        transfers[rid]=[]
        for path in [op['incoming_air_path'] for op in chain]+[exits.get(rid)]:
            if not path:continue
            e=[q[0] for q in path['q7']]
            transfers[rid].append((e[0],e[-1],sum(abs(x-y) for x,y in zip(e,e[1:]))))
        if not chain and not transfers[rid]:
            park=station.scenario.profile.initial_q7(rid)[0]
            transfers[rid].append((park,park,0.))
    # Use the mounted tool geometry as a conservative superset. The process
    # planner enforces allowed nozzle choices when building actual motions.
    tools=sorted(station.tool_variants)
    for task,targets in eligible.items():
        if not tools:continue
        for robot in targets:
            options={}
            for tool in tools:
                if (robot,tool) not in models:
                    models[robot,tool]=rail_envelope(geometry.arm(robot,tool))
                model=models[robot,tool]
                evidence=point_rail_windows(model,points[task],tolerance_m=SOURCE_POSITION_TOLERANCE_M)
                checks+=1
                if evidence['excluded']:eliminated+=1
                windows=evidence.pop('node_windows_m',None)
                if windows and robot in transfers:
                    evidence['rail_insertion']=rail_insertion(windows,transfers[robot])
                options[tool]=dict(evidence,radius_m=model['radius_m'])
            summary[task,robot]=options
    return summary,removable_excursions(components,execution),dict(arm_tool_checks=checks,
        tools_outside_envelope=eliminated,entire_pairs_excluded=sum(
            all(v['excluded']for v in opt.values())for opt in summary.values()),geometric_verification=False)



def partial_service(records,task,target):
    """Return one observed parameter span; never merge different IK branches."""
    best=None
    for record in records:
        if record['task_id']!=task:continue
        for attempt in record['attempts']:
            if attempt['robot_id']!=target:continue
            work=(attempt.get('failure')or{}).get('partial_point_follow')or{}
            u=work.get('source_u',[])
            if (not work.get('geometry_checked_nodes_only') or not work.get('original_process_order_preserved')
                    or len(u)<2 or len(u)!=len(work.get('q7',[]))
                    or not all(0<=x<y<=1 for x,y in zip(u,u[1:]))):continue
            span=float(u[-1]-u[0])
            if best is None or span>best['parameter_span']:
                best=dict(parameter_span=span,first_u=u[0],last_u=u[-1],nodes=len(u),
                          tool_symbol=attempt['tool_symbol'],whole_route_verified=False,
                          entry_connected=bool(work.get('initial_anchor_connection_verified')))
    return best


def select_execution_expansions(components, execution, robots, task_points, eligible_robots,
                                available_modes, *, attempts=(), maximum_tasks=1,reach=None,excursions=None):
    """Serve missing arm/curve choices without revisiting an admitted option.

    Existing complete processing choices are left for connection/planning;
    this selector asks for absent choices only. Eligibility is supplied by the
    current ownership policy, not inferred from labels or robot names.
    """
    if type(maximum_tasks)is not int or maximum_tasks<1:
        raise ValueError('A positive task budget is required')
    chains=components['robot_chains']
    if set(chains)!=set(robots):raise ValueError('Robot roster differs from current execution')
    finishes={e['robot_id']:e['time_s']for e in execution['common_clock']['original_events']
              if e['event_code']=='EXECUTION_END'}
    if set(finishes)!=set(robots):raise ValueError('Complete current execution end times are required')
    if len(robots)<2:return []
    cmax=max(finishes.values())
    admitted={(m['task_id'],m['robot_id'])for m in available_modes}
    visits={};furthest={};progressed={}
    for item in attempts:
        pair=item['task_id'],item['target_robot_id']
        visits[pair]=visits.get(pair,0)+1
        span=(item.get('partial_service')or{}).get('parameter_span',0.)
        progressed[pair]=span if span>furthest.get(pair,0.)+1.e-9 else 0.
        furthest[pair]=max(span,furthest.get(pair,0.))
    proposals=[]
    for owner,chain in chains.items():
        for op in chain:
            task=op['task_id'];points=task_points[task]
            process=op['process']['time_s'][-1]
            air=op['incoming_air_path']['time_s'][-1]
            loop=(excursions or {}).get(task)
            removable_proxy=loop['donor_motion_s'] if loop else air+process
            for target in eligible_robots[task]:
                if target not in robots:raise ValueError('Eligibility names an unregistered robot')
                if target==owner or(task,target)in admitted:continue
                tools=(reach or {}).get((task,target),{})
                possible=[v for v in tools.values() if not v['excluded']]
                if tools and not possible:continue
                # Dimensionless reach reserve weights search priority only.
                # A positive radius margin supplies no IK or clearance proof.
                reserve=max((max(0.,t['reach_margin_m'])/max(t['radius_m'],1.e-9)
                            for t in possible),default=1.)
                # Unknown new transfers are excluded from this work-priority
                # proxy; no zero-time transfer is added to the actual planner.
                predicted=max(finishes[owner]-removable_proxy,
                              finishes[target]+process,
                              *[t for r,t in finishes.items()if r not in(owner,target)])
                gain=cmax-predicted
                pair_relief=max(finishes[owner],finishes[target])-max(
                    finishes[owner]-removable_proxy,finishes[target]+process)
                # A different arm can remain the global bottleneck. Moving
                # work off a busy chain may then improve processing overlap
                # at the same makespan; do not suppress that missing mode.
                if gain< -1e-9 or(gain<=1e-9 and pair_relief<=1e-9):continue
                distance=max(_distance_to_rail(p,robots[target])for p in points)
                insertion=min((v['rail_insertion'] for v in possible if v.get('rail_insertion')),
                              key=lambda row:row['delta_lower_bound_m'],default=None)
                extra=max(0.,insertion['delta_lower_bound_m']) if insertion else 0.
                lo,hi=robots[target]['fixed_rail_interval_m']
                rail_factor=1./(1.+extra/max(hi-lo,1.e-9))
                ongoing=progressed.get((task,target),0.)
                proposals.append(dict(task_id=task,current_robot_id=owner,target_robot_id=target,
                    advancing_partial_span=ongoing,
                    measured_incoming_air_s=air,measured_process_s=process,
                    donor_excursion=loop,rail_envelopes=tools,relative_reach_reserve=reserve,
                    optimistic_rail_insertion=insertion,rail_priority_factor=rail_factor,
                    source_completion_s=finishes[owner],target_completion_s=finishes[target],
                    optimistic_cycle_relief_s=gain,max_point_to_rail_m=distance,
                    optimistic_pair_completion_relief_s=pair_relief,
                    previous_attempt_count=visits.get((task,target),0),
                    # Once another arm caps the global time benefit, prefer
                    # the nearer registered rail before an optimistic removal
                    # of the old incoming path. That old path is not a cost
                    # estimate for the new arm's unplanned transfer.
                    ranking=(not bool(ongoing),-ongoing,visits.get((task,target),0),gain<=1.e-9,loop is None,-gain*reserve*rail_factor,extra,
                             distance,-pair_relief,finishes[target],task,target),
                    estimated_execution_cost_available=False,accepted=False,joint_verified=False,
                    reason='missing_execution_option_with_current_completion_slack'))
    proposals.sort(key=lambda p:p['ranking'])
    selected=[];tasks=set()
    for row in proposals:
        if row['task_id']in tasks:continue
        tasks.add(row['task_id']);selected.append(row)
        if len(selected)>=maximum_tasks:break
    return selected


def expand_current_options(station,result,components,execution,folder,geometry,progress,*,
                           optimization_budget,mode_strategy=None):
    """Compute one missing execution option while preserving the accepted batch.

    The caller runs allocation and the complete common-clock check afterwards.
    A stopped geometric search remains retryable; it never removes its task.
    """
    from time import perf_counter
    from copy import deepcopy
    from uuid import uuid4
    from paper_closed_loop_shared import _pool,digest
    from cross_side_constraint import evaluate_owner
    from paper_cold_modes import generate_missing_modes,user_provider
    from paper_cooperative_runtime import connection_feedback_rounds,_optimization_remaining,save
    modes,_,_,_,binding,points,bases=_pool(station)
    robots=station.scenario.profile.to_dict()['robots']
    context=digest(dict(profile=station.scenario.profile.to_dict(),constraint=binding,
                        physical=station.paper_physical_components))
    old=result.get('execution_candidate_expansion',{})
    attempts=deepcopy(old.get('attempts',[]))if old.get('context_sha256')==context else[]
    eligible={t:[r for r in robots if evaluate_owner(ps,r,bases[r],binding['policy'])['allowed']]
              for t,ps in points.items()}
    reach,excursions,screen=execution_reach_screen(station,geometry,components,execution,eligible,points)
    pending=next((a for a in reversed(attempts)if a.get('connection_pending')),None)
    if pending is not None:
        choice={k:pending[k]for k in('task_id','target_robot_id','current_robot_id')}
    else:
        choices=select_execution_expansions(components,execution,robots,points,eligible,modes,attempts=attempts,
                                            reach=reach,excursions=excursions)
        choice=choices[0]if choices else None
    state=dict(schema='measured_slack_execution_expansion/v1',context_sha256=context,attempts=attempts,
               source_clock_sha256=execution['common_clock']['clock_sha256'],candidate_set_changed=False,
               original_qualified_batch_retained=True,adopted_new_allocation=False,
               reach_screen=screen,removable_excursion_count=len(excursions))
    if choice is None:
        state['status']='no_missing_slack_option';return state
    began=perf_counter();task=choice['task_id'];target=choice['target_robot_id']
    round_dir=folder/'execution_candidate_expansion'/f'round_{len(attempts):03d}_{uuid4().hex}'
    round_dir.mkdir(parents=True,exist_ok=False)
    progress(dict(stage='execution_candidate_expansion',completed=0,total=1,task_id=task,
        target_robot_id=target,message=f'根据完工时间与空程代价，为 {task} 计算 {target} 执行候选'))
    save(round_dir/'selection.json',choice)
    before={(m['task_id'],m['robot_id'],m['mode_id'])for m in modes}
    before_air={p['air_path_id']for p in user_provider(station).get('paths',[])}
    remaining=_optimization_remaining(optimization_budget)
    generated=None
    if pending is None and remaining>0.:
        generated=generate_missing_modes(station,result,round_dir,geometry,progress,max_tasks=1,
            task_wall_s=min(240.,remaining*.5),maximum_queries_per_task=1200,
            entry_follow_task_ids=[task],mode_strategy=mode_strategy,target_robot_ids_by_task={task:[target]})
    current=_pool(station)[0]
    target_modes=[m for m in current if m['task_id']==task and m['robot_id']==target]
    remaining=_optimization_remaining(optimization_budget)
    connections=None
    if target_modes and remaining>0.:
        connections=connection_feedback_rounds(station,dict(result,unresolved_task_ids=[task],
            connection_target_robot=target),round_dir,
            geometry,progress,current_modes=current,maximum_queries=600,wall_s=min(120.,remaining*.5))
    # A positive edge gain retains a useful connector frontier. With no new
    # edge, give another missing execution option its next bounded opportunity.
    connection_pending=bool(target_modes and(connections is None or(
        task not in connections.get('newly_connected_task_ids',[]) and
        connections.get('status')!='no_disconnected_existing_mode'and connections.get('graph_added_edge_count',0)>0)))
    if pending is not None:pending['connection_pending']=False
    after={(m['task_id'],m['robot_id'],m['mode_id'])for m in _pool(station)[0]}
    added_air={p['air_path_id']for p in user_provider(station).get('paths',[])}-before_air
    # An incomplete processing search can still add independently checked
    # gun-off edges. Rebuild allocation connectivity with these edges instead
    # of silently waiting for a new whole processing mode.
    changed=after!=before or bool(added_air)or bool(connections and connections.get('graph_added_edge_count'))
    partial=(generated or {}).get('partial_services',{}).get(task,{}).get(target)
    attempt=dict(choice,generated=generated,connections=connections,target_mode_ids=[m['mode_id']for m in target_modes],
        partial_service=None if target_modes else partial,
        connection_pending=connection_pending,wall_s=perf_counter()-began,
        geometry_queries=(0 if generated is None else generated['geometry_queries']+generated.get('initial_geometry_queries',0))+
            (0 if connections is None else connections['geometry_queries']),
        proof_directory=str(round_dir),not_an_unreachable_certificate=True)
    attempts.append(attempt)
    state.update(status='candidates_updated'if changed else'candidate_search_pending',
        candidate_set_changed=changed,geometry_queries=attempt['geometry_queries'],
        added_qualified_air_path_ids=sorted(added_air),
        current_target_mode_count=len(target_modes),wall_s=perf_counter()-began)
    save(round_dir/'result.json',state)
    return state
