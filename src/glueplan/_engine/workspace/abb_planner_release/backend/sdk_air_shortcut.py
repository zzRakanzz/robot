"""Monotone air-path shortcutting; a supplied geometric oracle is mandatory.

No task identities, vehicle dimensions, rail limits or robot joint count are
embedded. Processing nodes/IO transitions must be protected by the caller.
The output is not a peer collision certificate: every changed common clock
must be rechecked against all participating robots.
"""
from copy import deepcopy
from math import isfinite
from collections import deque
from heapq import heappop, heappush
from bisect import bisect_left
from hashlib import sha256
import json


def verification_sample_indices(interval_count, *, priority_fractions=()):
    """Order the unchanged uniform grid by counterexamples, then bisection.

    Priority locations are dimensionless observations from earlier candidates.
    The returned set is exactly 0..interval_count: acceptance still requires
    every registered sample, while an observed failure may reject early.
    """
    if type(interval_count)is not int or interval_count<1:
        raise ValueError('Positive integer interval count required')
    emitted=set();ordered=[]
    def add(index):
        if index not in emitted:emitted.add(index);ordered.append(index)
    for fraction in priority_fractions:
        if isinstance(fraction,bool)or not isfinite(fraction)or not 0<=fraction<=1:
            raise ValueError('Priority fractions must be finite values in [0,1]')
        add(round(fraction*interval_count))
    add(0);add(interval_count)
    pending=deque([(0,interval_count)])
    while pending:
        left,right=pending.popleft()
        if right-left<=1:continue
        middle=(left+right)//2;add(middle)
        pending.extend(((left,middle),(middle,right)))
    return ordered


def path_metrics(q, time_s):
    return dict(duration_s=time_s[-1]-time_s[0],
        rail_travel_m=sum(abs(b[0]-a[0]) for a,b in zip(q,q[1:])),
        axis_total_variation=[sum(abs(b[k]-a[k]) for a,b in zip(q,q[1:]))
                              for k in range(len(q[0]))],node_count=len(q))


def remap_air_wait_nodes(wait_nodes, source_node_indices):
    """Keep gun-off holds at identical retained original physical nodes.

    Supply held nodes as protected_indices during shortcut search.
    A removed hold is an unresolved timing condition, not a movable delay.
    """
    inverse={str(old):str(new)for new,old in enumerate(source_node_indices)}
    if any(str(index)not in inverse for index in wait_nodes):
        raise ValueError('Protect every held air node before optimizing its path')
    return {inverse[str(index)]:seconds for index,seconds in wait_nodes.items()}


def contract_rail_turn(path, protected, duration_for, verify_edge, *, steps=24, edge_budget=64):
    """Keep the joint sequence and progressively restore the rail excursion."""
    q,t=path['q7'],path['time_s']
    n=len(q)
    if n<3 or len(path.get('glue_on',()))!=n or any(path['glue_on']):return None
    tools=path.get('tool_symbols') or [path['tool_symbol']]*n
    fixed={0,n-1,*protected}
    for k in range(1,n):
        if tools[k]!=tools[k-1] or q[k]==q[k-1]:
            fixed.update((k-1,k))
    bounds=sorted(fixed)
    ranges=[]
    for i,j in zip(bounds,bounds[1:]):
        if j-i<2:continue
        for sign in (1,-1):
            floor=max(sign*q[i][0],sign*q[j][0])
            peak=max(sign*x[0] for x in q[i:j+1])
            if peak>floor+1e-7:ranges.append((peak-floor,i,j,sign,floor))
    for depth,i,j,sign,floor in sorted(ranges,reverse=True):
        failed=None
        for step in range(steps):
            cap=floor+depth*step/steps
            states=list(q)
            moved=set()
            for k in range(i+1,j):
                if sign*q[k][0]>cap:
                    states[k]=[sign*cap,*q[k][1:]]
                    moved.update((k-1,k))
            if any(states[k]==states[k+1] for k in moved):continue
            dt={k:float(duration_for(states[k],states[k+1],tools[k])) for k in sorted(moved)}
            if any(not isfinite(d) or d<=0 for d in dt.values()):continue
            times=[0.]
            for k in range(n-1):
                # Preserve the lower bound after differencing cumulative timestamps.
                interval=dt[k]*(1.+1e-10) if k in dt else t[k+1]-t[k]
                times.append(times[-1]+interval)
            if times[-1]>=t[-1]-1e-7:continue
            # A failed edge is tested first on the next, shallower excursion.
            order=sorted(moved,key=lambda k:(k!=failed,-dt[k],k))
            proofs=[]
            for k in order:
                if edge_budget<=0:return None
                edge_budget-=1
                evidence=verify_edge(states[k],states[k+1],times[k+1]-times[k],tools[k])
                if evidence.get('status')=='budget_pending':return None
                if evidence.get('valid') is not True or evidence.get('status')!='passed':
                    failed=k
                    break
                proofs.append(dict(first_node=k,last_node=k+1,evidence=evidence))
            else:
                new={k:path[k] for k in ('robot_id','tool_symbol','source_tool_symbol','source_task_id',
                     'target_task_id','source_mode_id','target_mode_id') if k in path}
                new.update(q7=states,time_s=times,tool_symbols=tools,glue_on=[False]*n,
                    nozzle_selection_events=[dict(time_s=times[k],q7=states[k],from_tool=tools[k-1],
                        to_tool=tools[k],gun_on=False) for k in range(1,n) if tools[k]!=tools[k-1]],
                    original_air_path_id=path.get('proposal_id'),source_node_indices=list(range(n)),
                    source_slices=[],static_geometry_path_reused=False,static_component=None,
                    candidate_kind='rail_peak_contraction',body_self_verified=False,
                    current_connection_verified=False,accepted=False,joint_verified=False)
                return dict(changed=True,path=new,before=path_metrics(q,t),after=path_metrics(states,times),
                    rail_edge_proofs=proofs,selected_edges=[],peer_reverification_required=True,
                    processing_geometry_changed=False)
    return None


def propose_air_refinement(components, execution, *, duration_for, verify_edge,
                           maximum_paths=2, edge_budget_for=lambda path:64,
                           temporal_conflicts=()):
    """Choose current bottleneck arms, protect holds, generate new air paths.

    Callback signatures include robot_id before the optimize_air_path arguments.
    Only the supplied motions and common-clock completion times select work.
    This function returns proposals, never an accepted common clock.
    """
    completion={e['robot_id']:e['time_s']for e in execution['common_clock']['original_events']
                if e['event_code']=='EXECUTION_END'}
    entries=[]
    for robot,chain in components['robot_chains'].items():
        entries.extend(dict(robot_id=robot,task_id=op['task_id'],role='incoming_air',
            operation_id='air:'+robot+':'+op['task_id'],path=op['incoming_air_path'])for op in chain)
    entries.extend(dict(robot_id=row['robot_id'],task_id=row['task_id'],role='final_exit',
        operation_id='exit:'+row['robot_id'],path=row['path'])for row in components['final_exits'])
    by_operation={row['operation_id']:row for row in entries}
    blockers={}
    bound=max(completion.values())
    for trial in temporal_conflicts:
        pair=trial.get('pair_result',{})
        if pair.get('status')!='conflict':continue
        witness=pair['witness']
        if any(witness.get('robot_'+side)not in completion for side in('a','b')):continue
        for side,other in(('a','b'),('b','a')):
            robot,peer=witness['robot_'+side],witness['robot_'+other]
            state=witness['state_'+side]
            owner=state.get('air_owner_id',state.get('owner_id'))
            row=by_operation.get(owner)
            if row is None or row['robot_id']!=robot or len(row['path']['q7'])<3:continue
            candidate_bound=trial.get('Cmax_s',bound)
            if not isfinite(candidate_bound)or candidate_bound>bound+1e-8:continue
            def control_unchanged(arm):
                return (trial.get('start_delays_s',{}).get(arm,0.)==execution.get('start_delays_s',{}).get(arm,0.)and
                    trial.get('air_node_waits_s',{}).get(arm,{})==execution.get('air_node_waits_s',{}).get(arm,{}))
            release_blocker=control_unchanged(robot)and not control_unchanged(peer)
            key=(-completion[peer],not release_blocker,-(bound-candidate_bound),witness['time_s'])
            evidence=dict(reason='actual_timed_pair_conflict',peer_robot_id=peer,
                peer_completion_s=completion[peer],source_candidate_clock_sha256=trial.get('clock_sha256'),
                source_candidate_Cmax_s=candidate_bound,witness_time_s=witness['time_s'],
                unchanged_motion_blocks_peer_release=release_blocker,
                source_operation_id=owner,actual_counterexample=witness)
            if owner not in blockers or key<blockers[owner][0]:blockers[owner]=(key,evidence)
    preferred={}
    for row in entries:
        p=row['path'];q=p['q7']
        if len(q)<3:continue
        variation=[sum(abs(b[k]-a[k])for a,b in zip(q,q[1:]))for k in range(len(q[0]))]
        detours=[max(0.,value-abs(q[-1][k]-q[0][k]))for k,value in enumerate(variation)]
        # A fixed or monotone rail can still contain substantial arm motion
        # reversals. Such a path must remain eligible for the same oracle.
        if max(detours)<=1e-9:continue
        row=dict(row,rail_detour_m=detours[0],joint_detour_rad=sum(detours[1:]))
        old=preferred.get(row['robot_id'])
        if old is None or (p['time_s'][-1],detours[0])>(old['path']['time_s'][-1],old['rail_detour_m']):
            preferred[row['robot_id']]=row
    blocking=[]
    for owner,(key,evidence)in sorted(blockers.items(),key=lambda item:(item[1][0],item[0])):
        row=dict(by_operation[owner],temporal_blocker=evidence)
        q=row['path']['q7']
        row['rail_detour_m']=sum(abs(b[0]-a[0])for a,b in zip(q,q[1:]))-abs(q[-1][0]-q[0][0])
        blocking.append(row)
    critical=sorted(preferred.values(),key=lambda row:(-completion[row['robot_id']],-row['path']['time_s'][-1],row['robot_id']))
    # Give both observed peer blockage and the measured last-finishing arm
    # search opportunity. Several historical blockers must not consume the
    # whole per-call path budget before the current critical chain is tried.
    prioritized=[]
    for index in range(max(len(blocking),len(critical))):
        if index<len(blocking):prioritized.append(blocking[index])
        if index<len(critical):prioritized.append(critical[index])
    selected=[];selected_ids=set()
    for row in prioritized:
        if len(selected)>=maximum_paths:break
        if row['operation_id']in selected_ids:continue
        selected.append(row);selected_ids.add(row['operation_id'])
    updated=deepcopy(components);waits=deepcopy(execution.get('air_node_waits_s',{}));changes=[];searches=[]
    for row in selected:
        robot=row['robot_id'];opid=row['operation_id'];held=waits.get(robot,{}).get(opid,{})
        budget=edge_budget_for(row['path'])
        result=optimize_air_path(row['path'],
            duration_for=lambda a,b,t:duration_for(robot,a,b,t),
            verify_edge=lambda a,b,dt,t:verify_edge(robot,a,b,dt,t),
            protected_indices=[int(k)for k in held],maximum_new_edges=budget,
            proposal_order='counterexample_rail')
        if not result['changed'] and row['rail_detour_m']>1e-7:
            alternative=contract_rail_turn(row['path'],list(map(int,held)),
                lambda a,b,t:duration_for(robot,a,b,t),
                lambda a,b,dt,t:verify_edge(robot,a,b,dt,t),
                edge_budget=budget-len(result['tested_edges']))
            if alternative:result.update(alternative)
        result.update(robot_id=robot,task_id=row['task_id'],role=row['role'],operation_id=opid,
                      original_path_id=row['path']['proposal_id'])
        if 'temporal_blocker'in row:result['temporal_blocker']=row['temporal_blocker']
        searches.append(result)
        if not result['changed']:continue
        path=result['path']
        identity=json.dumps([robot,row['path']['proposal_id'],path['q7'],path['time_s'],path['tool_symbols']],
                            sort_keys=True,separators=(',',':'),allow_nan=False)
        path['proposal_id']='air_refine:'+sha256(identity.encode()).hexdigest()[:40]
        if held:waits[robot][opid]=remap_air_wait_nodes(held,path['source_node_indices'])
        if row['role']=='incoming_air':
            op=next(op for op in updated['robot_chains'][robot]if op['task_id']==row['task_id'])
            op['incoming_air_path']=path
        else:
            next(op for op in updated['final_exits']if op['robot_id']==robot)['path']=path
        changes.append(result)
    for key in('start_delay_hints_s','start_air_node_wait_hints_s','start_delay_hint_sources'):
        updated.pop(key,None)
    updated['start_delay_hints_s']=[deepcopy(execution['start_delays_s'])]
    updated['start_air_node_wait_hints_s']=[waits]
    return dict(components=updated,air_node_waits_s=waits,changes=changes,searches=searches,
                changed=bool(changes),accepted=False,joint_verified=False)


def rewrite_air_plan(master, paths, changes):
    """Commit operation-specific path identities after common-clock acceptance."""
    updated=deepcopy(master);by_id={p['proposal_id']:p for p in paths}
    for row in changes:
        robot=row['robot_id'];path=row['path'];by_id[path['proposal_id']]=path
        if row['role']=='incoming_air':
            op=next(op for op in updated['robot_chains'][robot]if op['task_id']==row['task_id'])['transfer']
        else:
            op=next(op for op in updated['pending_final_exits']if op['robot_id']==robot)
        if op['path_id']!=row['original_path_id']:raise ValueError('Air refinement source operation changed')
        op.update(path_id=path['proposal_id'],duration_s=path['time_s'][-1],
            duration_kind='current_counterexample_refined_path',rail_distance_m=row['after']['rail_travel_m'],
            full_current_connection_verified=True)
    needed={op['transfer']['path_id']for chain in updated['robot_chains'].values()for op in chain}
    needed.update(op['path_id']for op in updated['pending_final_exits'])
    return updated,[by_id[key]for key in sorted(needed)]


def optimize_air_path(path, *, duration_for, verify_edge, protected_indices=(),
                      maximum_new_edges=32, proposal_order='span_stratified'):
    """Keep baseline edges; insert only actually verified directed shortcuts.

    duration_for(qa,qb,tool) returns the permitted interpolation duration.
    verify_edge(qa,qb,duration,tool) returns {valid: bool, ...evidence}.
    All outlets must belong to the same physical rigid tool; callers must
    partition other tool changes into protected independent operations.
    """
    q=path['q7'];t=path['time_s'];n=len(q)
    if n<2 or len(t)!=n or t[0]!=0 or any(b<a for a,b in zip(t,t[1:])):
        raise ValueError('At least two ordered nodes with zero-origin times required')
    if any(path.get('glue_on',[False]*n)):
        raise ValueError('Only entirely gun-off paths can be shortcut')
    if any(len(v)!=len(q[0]) or any(not isfinite(x)for x in v)for v in q):
        raise ValueError('Finite vectors of consistent axis count required')
    tools=path.get('tool_symbols')or[path['tool_symbol']]*n
    if len(tools)!=n:raise ValueError('Tool state count differs from path nodes')
    protect={0,n-1,*protected_indices};edges={(i,i+1):dict(duration_s=t[i+1]-t[i],
        rail_travel_m=abs(q[i+1][0]-q[i][0]),source='unchanged_baseline_edge')for i in range(n-1)}
    rail_prefix=[0.]
    for a,b in zip(q,q[1:]):
        rail_prefix.append(rail_prefix[-1]+abs(b[0]-a[0]))
    protected_prefix=[0]
    for k in range(n):
        protected_prefix.append(protected_prefix[-1]+(k in protect))
    if type(maximum_new_edges)is not int or maximum_new_edges<0:
        raise ValueError('Nonnegative integer edge budget required')
    tested=[];splits=[]
    def proposal(i,j):
        duration=float(duration_for(q[i],q[j],tools[i]))
        if not isfinite(duration)or duration<0 or (duration==0 and q[i]!=q[j]):
            raise ValueError('Invalid edge duration')
        return t[j]-t[i]-duration,rail_prefix[j]-rail_prefix[i]-abs(q[j][0]-q[i][0]),i,j,duration
    def inspect(row):
        saving,rail_saved,i,j,duration=row
        evidence=verify_edge(q[i],q[j],duration,tools[i])
        row=dict(first_node=i,last_node=j,duration_s=duration,
            projected_time_saving_s=saving,projected_rail_saving_m=rail_saved,
            evidence=evidence)
        tested.append(row)
        if evidence.get('valid')is True:
            edges[i,j]=dict(duration_s=duration,rail_travel_m=abs(q[j][0]-q[i][0]),
                source='new_actual_geometric_shortcut',evidence=evidence)
        return evidence
    if proposal_order=='counterexample_rail':
        # Refine an obstructed long connection around the nearest retained
        # safe state, rather than repeat many nearly identical long chords.
        # All selected waypoints come from the supplied ordered baseline.
        scales=[max(v[k]for v in q)-min(v[k]for v in q)or 1. for k in range(len(q[0]))]
        queue=[];queued=set()
        def enqueue(i,j):
            pending=[(i,j)]
            while pending:
                a,b=pending.pop()
                if b-a<2 or (a,b)in queued:continue
                queued.add((a,b));row=proposal(a,b)
                if row[0]>1e-9:
                    heappush(queue,(-row[1],-row[0],row))
                else:
                    k=(a+b)//2;pending.extend(((a,k),(k,b)))
        anchors=sorted(protect)
        internal=[]
        for a,b in zip(anchors,anchors[1:]):
            enqueue(a,b)
            # Long internal sweeps can return to park between two nearby
            # tasks. Keep the short approach and withdrawal on either side.
            if b-a<3 or len(set(tools[a:b+1]))!=1:continue
            pivot=max(range(a,b),key=lambda k:t[k+1]-t[k])
            peak=t[pivot+1]-t[pivot]
            for factor in (.5,.25,.125):
                left,right=pivot,pivot+1
                while left>a and t[left]-t[left-1]>=factor*peak:left-=1
                while right<b and t[right+1]-t[right]>=factor*peak:right+=1
                if right-left<2 or (left,right) in queued:continue
                if not any(min(q[k][axis] for k in range(left,right+1))<min(q[left][axis],q[right][axis])-1e-8 or
                           max(q[k][axis] for k in range(left,right+1))>max(q[left][axis],q[right][axis])+1e-8
                           for axis in range(len(q[0]))):continue
                row=proposal(left,right)
                if row[0]>1e-9:
                    queued.add((left,right))
                    internal.append(row)
        # Give high relative savings a turn before repeated subdivisions
        # of one obstructed endpoint pair exhaust the verification budget.
        internal.sort(key=lambda row:row[0]**2/(row[0]+row[4]),reverse=True)
        for row in internal:
            if len(tested)>=maximum_new_edges:break
            _,_,i,j,_=row
            if any(a<=i and j<=b and b>a+1 for a,b in edges):continue
            evidence=inspect(row)
            if evidence.get('status')in('budget_pending','not_fully_observed'):
                queue.clear()
                break
        while queue and len(tested)<maximum_new_edges:
            _,_,row=heappop(queue);evidence=inspect(row)
            if evidence.get('valid')is True:continue
            if evidence.get('status')in('budget_pending','not_fully_observed'):break
            _,_,i,j,_=row
            fraction=evidence.get('failure_fraction')
            if fraction is None and evidence.get('required_samples',0)>1 and 'failed_sample_index'in evidence:
                fraction=evidence['failed_sample_index']/(evidence['required_samples']-1)
            if fraction is not None and isfinite(fraction)and 0<=fraction<=1:
                witness=[a+(b-a)*fraction for a,b in zip(q[i],q[j])]
                k=min(range(i+1,j),key=lambda index:(
                    sum(((x-y)/scale)**2 for x,y,scale in zip(q[index],witness,scales)),index))
                reason='nearest_retained_state_to_actual_counterexample'
            else:
                k=max(i+1,min(j-1,bisect_left(t,(t[i]+t[j])/2,i+1,j)))
                reason='temporal_midpoint_without_localized_counterexample'
            splits.append(dict(first_node=i,last_node=j,retained_split_node=k,
                               failure_fraction=fraction,reason=reason))
            enqueue(i,k);enqueue(k,j)
    else:
        proposals=[]
        for i in range(n-2):
            for j in range(i+2,n):
                if protected_prefix[j]-protected_prefix[i+1]:continue
                row=proposal(i,j)
                if row[0]>1e-9:proposals.append(row)
        proposals.sort(reverse=True)
        if proposal_order=='span_stratified':
            groups={}
            for row in proposals:groups.setdefault(row[3]-row[2],[]).append(row)
            proposals=[]
            while any(groups.values()):
                for span in sorted(groups):
                    if groups[span]:proposals.append(groups[span].pop(0))
        elif proposal_order=='rail_detour':
            proposals.sort(key=lambda row:(row[1],row[0],-(row[3]-row[2])),reverse=True)
        elif proposal_order!='maximum_time_saving':
            raise ValueError('Unknown shortcut proposal order')
        for row in proposals[:maximum_new_edges]:inspect(row)
    # DAG shortest path: time, then rail distance, then retained node count.
    best={0:(0.,0.,0)};parent={}
    outgoing={}
    for (i,j),edge in edges.items():outgoing.setdefault(i,[]).append((j,edge))
    for i in range(n):
        if i not in best:continue
        for j,e in outgoing.get(i,[]):
            score=(best[i][0]+e['duration_s'],
                best[i][1]+e['rail_travel_m'],best[i][2]+1)
            if j not in best or score<best[j]:best[j]=score;parent[j]=i
    selected=[n-1]
    while selected[-1]:selected.append(parent[selected[-1]])
    selected.reverse();new=deepcopy(path);new['q7']=[q[i]for i in selected];new['time_s']=[0.]
    for i,j in zip(selected,selected[1:]):new['time_s'].append(new['time_s'][-1]+edges[i,j]['duration_s'])
    new['tool_symbols']=[tools[i]for i in selected];new['glue_on']=[False]*len(selected)
    new['nozzle_selection_events']=[]
    for k in range(1,len(selected)):
        if new['tool_symbols'][k]!=new['tool_symbols'][k-1]:
            new['nozzle_selection_events'].append(dict(time_s=new['time_s'][k],q7=new['q7'][k],
                from_tool=new['tool_symbols'][k-1],to_tool=new['tool_symbols'][k],gun_on=False))
    changed=len(selected)!=n
    new['proposal_id']='verified_shortcut:'+str(path.get('proposal_id','air'))
    new.update(accepted=False,joint_verified=False,current_connection_verified=False,
        candidate_kind='monotone_verified_air_shortcut',original_air_path_id=path.get('proposal_id'),
        source_node_indices=selected,source_slices=[],static_geometry_path_reused=False,
        body_self_verified=False,static_component=None)
    return dict(schema='verified_air_shortcut/v1',changed=changed,path=new,
        before=path_metrics(q,t),after=path_metrics(new['q7'],new['time_s']),
        tested_edges=tested,selected_edges=[dict(first_node=i,last_node=j,**edges[i,j])
            for i,j in zip(selected,selected[1:])],peer_reverification_required=changed,
        processing_geometry_changed=False,proposal_order=proposal_order,
        counterexample_splits=splits)
