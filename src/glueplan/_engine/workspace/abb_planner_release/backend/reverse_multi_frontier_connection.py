"""Reverse expansion from real target-component tails to initial fronts.

Uses the existing local predictor and full directed edge callback. A meeting
is only completed after actual directed initial/connector/tail revalidation.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from time import perf_counter
import numpy as np
from multi_frontier_connection import local_predictions
from contact_learning_feedback import action_snapshot,observed_action

FRONTIER_SERVICE_POLICY='unfinished_edge_then_alternating_component_rejoin_and_lineage/v4'
COLLISION_FEEDBACK_POLICY='observed_collision_and_bounded_free_progress/v2'


def kernel_request_sha256(request):
    return sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def append_initial_frontiers(request,additional_initial_frontiers):
    """Prepare a pure-data append; the driver alone chooses its activation boundary."""
    updated=deepcopy(request);fronts=updated['initial_frontier_targets'];known={tuple(f['q7'])for f in fronts}
    for f in additional_initial_frontiers:
        if f['frontier_id']!='initial_frontier:'+str(len(fronts))or tuple(f['q7'])in known:
            raise ValueError('Additional initial fronts must append unique exact states with stable identities')
        prefix=f['registered_initial_path']
        if prefix['q7'][0]!=request['registered_initial_q7']or prefix['q7'][-1]!=f['q7']:
            raise ValueError('Additional initial front lost its original registered prefix')
        fronts.append(deepcopy(f));known.add(tuple(f['q7']))
    return updated


def connect_reverse_frontiers(request,*,preferred_frontier_pair,observe,edge_check,contact_models,contact_value,tcp_at,budget_available,on_record=lambda _:None,resume_state=None,additional_initial_frontiers=(),maximum_selection_rounds=None,action_ranker=None):
    started=perf_counter();res=np.asarray(request['axis_resolution']);limits=np.asarray(request['axis_limits']);speeds=np.asarray(request['axis_speeds'])
    if request.get('frontier_service_policy_id')!=FRONTIER_SERVICE_POLICY:raise ValueError('Frontier service policy changed')
    if request.get('collision_feedback_policy_id')!=COLLISION_FEEDBACK_POLICY:raise ValueError('Collision feedback policy changed')
    request_sha=kernel_request_sha256(request)
    if resume_state is not None:
        if(resume_state.get('schema')!='reverse_multifront_search_state/v2'or resume_state['request_sha256']!=request_sha
            or resume_state.get('frontier_service_policy_id')!=FRONTIER_SERVICE_POLICY):
            raise ValueError('Reverse search checkpoint does not match the exact original request')
    request=deepcopy(request);fronts=request['initial_frontier_targets'];seeds=request['seed_frontiers']
    pending_fronts=deepcopy(list(additional_initial_frontiers))
    extended_request=append_initial_frontiers(request,pending_fronts)if pending_fronts else None
    F=FT=fc=None;axis_scale=tcp_scale=min_cost=cost_scale=None;normalization=None
    def refresh_scoring():
        nonlocal F,FT,fc,axis_scale,tcp_scale,min_cost,cost_scale,normalization
        F=np.asarray([f['q7']for f in fronts]);FT=np.asarray([tcp_at(q)for q in F]);fc=np.asarray([f['initial_path_cost_s']for f in fronts])
        raw_metrics=[]
        for seed in seeds:
            q=np.asarray(seed['q7']);axis=np.max(abs(F-q)/speeds,axis=1)
            tcp=np.linalg.norm(FT-np.asarray(tcp_at(q)),axis=1)/request['air_speed_m_s']
            raw_metrics.extend((float(axis[i]),float(tcp[i]),float(fc[i]+seed['tail_path_cost_s']))for i in range(len(fronts)))
        axis_scale=max(1e-6,float(np.median([x[0]for x in raw_metrics])))
        tcp_scale=max(1e-6,float(np.median([x[1]for x in raw_metrics])))
        min_cost=min(x[2]for x in raw_metrics)
        cost_scale=max(.05,axis_scale,float(np.median([x[2]-min_cost for x in raw_metrics])))
        normalization=dict(axis_time_scale_s=axis_scale,TCP_time_scale_s=tcp_scale,
            relative_total_graph_path_scale_s=cost_scale,minimum_initial_plus_tail_cost_s=min_cost,
            population='all finite actual initial-prefix, target-tail and pending bridge pairs',
            known_execution_cost_separated_from_pending_bridge_metrics=True,
            weights=dict(axis=.5,TCP=.5,actual_path_cost=.15,lineage_visits=.2,actual_failed_frontier_revisits=.2),
            units='dimensionless after separate robust time normalization')
    refresh_scoring()
    frontier_failures=Counter()
    nodes={};open_ids=set();visits=Counter();expanded=set();expansions=[];new_edges=[];near_skips=[];attempted=set();rejected_seeds=[];join_attempts=[]
    history=list(request['retained_contact_models'])
    ranking_batches=0;ranking_inferences=0;ranking_models=set();preferred_pair_serviced=False;new_frontier_selections=0
    def order_actions(predictions,batch,record,node,target):
        nonlocal ranking_batches,ranking_inferences
        if action_ranker is None:return predictions
        ordered,audit=action_ranker(request,node['q7'],target.tolist(),predictions)
        if audit is not None:
            ranking_batches+=1;ranking_inferences+=audit['inference_calls'];ranking_models.add(audit['model_sha256'])
            detail=dict(batch=batch,search_side='reverse',source_node_id=node['node_id'],source_q7=node['q7'],target_q7=target.tolist(),**audit)
            record.setdefault('neural_action_rankings',[]).append(detail)
            on_record(dict(stage='neural_action_batch_ordered',**detail))
        return ordered
    seed_index=0;active=None;lineage_services=Counter();new_direct_failures=[]
    if resume_state is not None:
        state=deepcopy(resume_state)
        nodes={n['node_id']:n for n in state['nodes']};open_ids=set(state['open_ids'])
        visits=Counter(state['visits']);expanded=set(state['expanded']);frontier_failures=Counter(state['frontier_failures'])
        expansions=state['expansions'];new_edges=state['new_edges'];near_skips=state['near_skips']
        attempted={(tuple(a),tuple(b))for a,b in state['attempted']}
        rejected_seeds=state['rejected_seeds'];join_attempts=state['join_attempts'];history=state['history']
        seed_index=state['seed_index'];active=state['active'];lineage_services=Counter(state['lineage_services'])
        # Uncapped calls retain the original call-boundary lineage policy.
        # A capped service resumes its one exact active round before yielding.
        if active is not None and maximum_selection_rounds is None:
            node=nodes[active['node_id']]
            if 'suspended_active'in node:raise ValueError('Active frontier already suspended')
            node['suspended_active']=active;open_ids.add(active['node_id']);active=None
    def is_pending(proof):
        return proof.get('reason')=='budget_pending' or (proof.get('witness')or{}).get('reason')=='budget_pending'
    def recheck(a,b,previous):
        if previous and is_pending(previous)and 'timing_certificate'in previous:
            return edge_check(a,b,preserved_duration_s=previous['duration_s'],
                source_timing_certificate=previous['timing_certificate'],source_fraction=1.,source_segment=[a,b])
        return edge_check(a,b)
    def checkpoint():
        return dict(schema='reverse_multifront_search_state/v2',request_sha256=request_sha,
            nodes=[{k:v for k,v in n.items()if n['parent_id']is None or k!='target_tail_reference'}for n in nodes.values()],
            open_ids=sorted(open_ids),visits=dict(visits),expanded=sorted(expanded),
            frontier_failures=dict(frontier_failures),expansions=expansions,new_edges=new_edges,near_skips=near_skips,
            attempted=[[list(a),list(b)]for a,b in sorted(attempted)],rejected_seeds=rejected_seeds,
            join_attempts=join_attempts,history=history,seed_index=seed_index,active=active,
            lineage_services=dict(lineage_services),frontier_service_policy_id=FRONTIER_SERVICE_POLICY)
    def validate_suspended_action(nid,saved):
        # Reuse the existing exact node/record identity before either ranking
        # or restoring. A removed frontier is not an executable saved target.
        ri,gi=saved['record_index'],saved['goal_index']
        if (saved['node_id']!=nid or not 0<=ri<len(expansions)
                or expansions[ri]['node_id']!=nid):
            raise ValueError('Suspended frontier lost its exact action record')
        if (not 0<=gi<len(fronts)
                or expansions[ri]['chosen_initial_frontier']!=fronts[gi]['frontier_id']):
            raise ValueError('Suspended frontier lost its original available target')
        repair_id=saved.get('repair_source_node_id')
        if repair_id is not None:
            repair=nodes.get(repair_id)
            if (repair is None or repair['parent_id']!=nid or repair['seed_id']!=nodes[nid]['seed_id']
                    or repair['parent_edge']['kind']!='reverse_safe_prefix_approach'
                    or repair['parent_edge']['receipt'].get('valid')is not True):
                raise ValueError('Repair source lost its independently qualified prefix')

    def pending_direct_priority(nid,saved):
        # Only an existing, independently retained continuous prefix may
        # receive completion priority. Budget exhaustion is not a collision.
        if saved.get('phase')!='direct':return None
        validate_suspended_action(nid,saved)
        proof=expansions[saved['record_index']].get('direct_to_initial_frontier',{})
        prefix=proof.get('continuous_safe_prefix')or{}
        retained=prefix.get('verified_sampled_path')or{}
        retained_proof=retained.get('receipt')or{}
        witness=proof.get('witness')or{}
        n=proof.get('subdivisions');safe=proof.get('sampled_source_contiguous_prefix_end_index')
        if (proof.get('reason')!='budget_pending'
            or prefix.get('complete_sampled_prefix_retained')is not True
            or retained_proof.get('valid')is not True
            or retained_proof.get('only_contiguous_valid_source_samples')is not True
            or witness.get('observation_id')is not None or witness.get('pair')
            or proof.get('confirmed_collision_witness')
            or type(n)is not int or type(safe)is not int or not 0<safe<n):return None
        return(n-safe,lineage_services[nodes[nid]['seed_id']],saved['record_index'],nid)

    def score(q,g,lineage,forced_index=None):
        axis=np.max(abs(F-q)/speeds,axis=1);tcp=np.linalg.norm(FT-np.asarray(tcp_at(q)),axis=1)/request['air_speed_m_s'];paths=(fc+g-min_cost)/cost_scale
        repeat=np.asarray([frontier_failures[f['frontier_id']]for f in fronts])
        values=.5*axis/axis_scale+.5*tcp/tcp_scale+.15*paths+.2*visits[lineage]+.2*repeat;index=int(np.argmin(values))if forced_index is None else forced_index
        return dict(axis_time_s=float(axis[index]),TCP_time_s=float(tcp[index]),normalized_axis=float(axis[index]/axis_scale),normalized_TCP=float(tcp[index]/tcp_scale),
            normalized_total_graph_path_cost=float(paths[index]),lineage_visits=visits[lineage],
            actual_failed_frontier_revisits=int(repeat[index]),score=float(values[index]),goal_frontier_id=fronts[index]['frontier_id'],goal_index=index,
            all_frontier_terms=[dict(frontier_id=f['frontier_id'],axis_time_s=float(axis[i]),TCP_time_s=float(tcp[i]),
                known_initial_prefix_s=float(fc[i]),known_target_tail_s=float(g),
                axis_term=float(.5*axis[i]/axis_scale),TCP_term=float(.5*tcp[i]/tcp_scale),
                known_execution_cost_term=float(.15*paths[i]),lineage_revisit_term=float(.2*visits[lineage]),
                actual_failed_frontier_revisit_term=float(.2*repeat[i]),total=float(values[i]),selected=bool(i==index))for i,f in enumerate(fronts)])
    def nearest(q):return min((float(np.linalg.norm((q-np.asarray(v['q7']))/res)),k)for k,v in nodes.items())
    def global_frontier_gap():
        # Exactly the current safe search graph, against all original fronts.
        # Include explicit retained command samples, not just tree endpoints.
        points={tuple(n['q7'])for n in nodes.values()}
        for e in new_edges:points.update(tuple(q)for q in e['q7'])
        return dict(axis_time_s=min(float(np.min(np.max(abs(F-np.asarray(q))/speeds,axis=1)))for q in points),
            TCP_time_s=min(float(np.min(np.linalg.norm(FT-np.asarray(tcp_at(q)),axis=1)))/request['air_speed_m_s']for q in points),
            safe_graph_points=len(points),original_initial_frontiers=len(fronts))
    def model_key(m):return(tuple(m['pair']),m.get('body_shift_m',0.),tuple(m['reference_q7']),tuple(m['local_point_a']),tuple(m['normal_world']))
    def extend(bank,made):
        keys={model_key(m)for m in bank}
        for m in made:
            if model_key(m)not in keys:bank.append(m);keys.add(model_key(m))
    def add(parent,q,proof,kind,goal):
        samples=proof.get('sampled_q7');times=proof.get('sampled_time_s')
        if samples is None:samples=[parent['q7'],list(q)];times=[0.,proof['duration_s']]
        assert samples[0]==parent['q7']and samples[-1]==list(q)
        nid='reverse_frontier:'+str(len(new_edges));e=dict(source_node_id=parent['node_id'],target_node_id=nid,q7=samples,time_s=times,
            receipt=proof,kind=kind,robot_id=request['robot_id'],tool_symbols=[request['tool_symbol']]*len(samples),chosen_initial_frontier=goal['frontier_id'])
        new_edges.append(e);nodes[nid]=dict(node_id=nid,q7=list(q),g_s=parent['g_s']+proof['duration_s'],seed_id=parent['seed_id'],parent_id=parent['node_id'],parent_edge=e)
        open_ids.add(nid);return nid
    finish_budget_pending=False
    def finish(node,goal,direct):
        nonlocal finish_budget_pending
        finish_budget_pending=False
        chain=[];current=node
        while current['parent_id']is not None:chain.append(current['parent_edge']);current=nodes[current['parent_id']]
        chain.reverse();search=chain+[dict(q7=direct.get('sampled_q7')or[node['q7'],goal['q7']],
            time_s=direct.get('sampled_time_s')or[0.,direct['duration_s']],receipt=direct)]
        attempt=dict(seed_id=node['seed_id'],node_id=node['node_id'],initial_frontier_id=goal['frontier_id'],directed_reverse_connector_checks=[],whole_path_checks=[])
        join_attempts.append(attempt);connector=[];connector_proofs=[]
        # The search direction points away from the process component. Execute
        # the opposite direction only after independent full edge checks.
        for edge_index,e in enumerate(reversed(search)):
            for sample_index in reversed(range(len(e['q7'])-1)):
                a,b=e['q7'][sample_index+1],e['q7'][sample_index]
                duration=e['time_s'][sample_index+1]-e['time_s'][sample_index]
                certificate=dict(schema='reversed_verified_source_segment_duration/v1',duration_s=duration,
                    source_segment=e['q7'][sample_index:sample_index+2],source_time_s=e['time_s'][sample_index:sample_index+2],
                    source_certificate=e['receipt']['timing_certificate'],geometry_acceptance_inherited=False)
                proof=edge_check(a,b,preserved_duration_s=duration,source_timing_certificate=certificate,
                    source_fraction=1.,source_segment=[a,b])
                index=len(connector);attempt['directed_reverse_connector_checks'].append(dict(index=index,
                    source_edge_index=edge_index,source_sample_index=sample_index,q7=[a,b],proof=proof))
                if not proof['valid']:
                    finish_budget_pending=is_pending(proof)
                    attempt.update(status='reverse_connector_pending_or_rejected',failed_stage_index=index);return None
                connector.append([a,b]);connector_proofs.append(proof)
        prefix=goal['registered_initial_path'];tail=current['target_tail_reference']
        parts=[('actual_initial_prefix',prefix,None),
            ('independently_reversed_connector',dict(q7=[connector[0][0]]+[e[1]for e in connector]),connector_proofs),
            ('actual_target_tail',tail,None)]
        qs=[list(request['registered_initial_q7'])];ts=[0.];receipts=[];stages=[]
        for label,path,prior_proofs in parts:
            points=path['q7']
            assert points[0]==qs[-1],(label,points[0],qs[-1])
            for i,(a,b)in enumerate(zip(points,points[1:])):
                if prior_proofs is None:
                    retained_time=dict(stage=label,source_segment_index=i,source_segment_q7=[a,b],
                        source_time_s=path['time_s'][i:i+2],source_slice=path['source_slices'][i])
                    proof=edge_check(a,b,retained_timing_request=retained_time)
                else:
                    prior=prior_proofs[i]
                    proof=edge_check(a,b,preserved_duration_s=prior['duration_s'],source_timing_certificate=prior['timing_certificate'],
                        source_fraction=1.,source_segment=[a,b])
                attempt['whole_path_checks'].append(dict(stage=label,index=i,valid=proof['valid'],witness=proof.get('witness'),reason=proof.get('reason')))
                if not proof['valid']:
                    finish_budget_pending=is_pending(proof)
                    attempt.update(status='full_directed_chain_pending_or_rejected',failed_stage=label,failed_stage_index=i);return None
                qs.append(b);ts.append(ts[-1]+proof['duration_s']);receipts.append(proof);stages.append(label)
        assert qs[0]==request['registered_initial_q7']and qs[-1]==request['original_target_q7']
        attempt['status']='full_directed_initial_connector_target_chain_verified'
        return dict(q7=qs,time_s=ts,edge_receipts=receipts,edge_stages=stages,tool_symbols=[request['tool_symbol']]*len(qs),glue_on=[False]*len(qs),
            initial_frontier_id=goal['frontier_id'],target_seed_id=node['seed_id'],original_registered_initial_path_reference=prefix,original_target_tail_reference=tail,
            search_direction='target-component toward initial fronts',actual_execution_direction='registered initial to unchanged original target',
            reverse_geometry_not_inherited=True,all_selected_air_timing_qualified_and_geometry_rechecked_in_same_physical_port=True,current_joint_verified=False)
    solution=[];termination='finite_frontier_expansion_limit';call_expansion_start=len(expansions);selection_rounds=int(active is not None)
    def next_prediction():
        active.update(prediction_index=active['prediction_index']+1,revision=0,
            action_models=[],action_lookahead_points=[],item_index=None,candidate=None,phase='actions')
    while True:
        if not budget_available():termination='query_wall_or_surface_budget_pending';break
        if seed_index<len(seeds):
            seed=seeds[seed_index];observation=observe(seed['q7'])
            if is_pending(observation):termination='query_wall_or_surface_budget_pending';break
            seed_index+=1
            if not observation['valid']:
                rejected_seeds.append(dict(seed_id=seed['seed_id'],observation=observation));continue
            nid=seed['seed_id'];nodes[nid]=dict(node_id=nid,q7=seed['q7'],g_s=seed['tail_path_cost_s'],seed_id=nid,parent_id=None,parent_edge=None,target_tail_reference=seed['target_tail_path'])
            open_ids.add(nid);continue
        if active is None:
            if pending_fronts:
                previous_sha=request_sha;prior_count=len(fronts);added_ids=[f['frontier_id']for f in pending_fronts]
                request=extended_request;fronts=request['initial_frontier_targets'];pending_fronts=[]
                request_sha=kernel_request_sha256(request);refresh_scoring()
                on_record(dict(stage='initial_frontiers_appended',prior_initial_frontier_count=prior_count,
                    current_initial_frontier_count=len(fronts),added_frontier_ids=added_ids,
                    previous_kernel_request_sha256=previous_sha,updated_kernel_request_sha256=request_sha,
                    reference_set_extension_only=True,geometry_progress_claimed=False,
                    original_target_seeds_preserved=True))
                if not budget_available():termination='query_wall_or_surface_budget_pending';break
            preferred_index=None
            if preferred_frontier_pair is not None and not preferred_pair_serviced:
                p=preferred_frontier_pair;n=nodes[p['node_id']]
                preferred_index=next(i for i,f in enumerate(fronts)if f['frontier_id']==p['frontier_id'])
                if n['q7']!=p['process_q7']or fronts[preferred_index]['q7']!=p['initial_q7']:
                    raise ValueError('Component rejoin lost its exact checked endpoint binding')
                if any('suspended_active'in nodes[k]for k in open_ids):preferred_index=None
            if not open_ids and preferred_index is None:termination='finite_queued_frontiers_exhausted';break
            if len(expansions)-call_expansion_start>=int(request['maximum_frontier_expansions']):break
            # An unfinished action completes before the next selection yields.
            # This call-only cap never changes the frozen request or tree.
            if maximum_selection_rounds is not None and selection_rounds>=int(maximum_selection_rounds):break
            # Component selection/fairness remains outside this kernel. Within
            # the selected component, finish a retained budget-only edge first.
            pending=[];forced_goal_index=None
            for k in open_ids:
                if 'suspended_active'not in nodes[k]:continue
                priority=pending_direct_priority(k,nodes[k]['suspended_active'])
                if priority is not None:pending.append((priority,k))
            if pending:
                nid=min(pending)[1]
            elif preferred_index is not None:
                nid=preferred_frontier_pair['node_id'];forced_goal_index=preferred_index
                preferred_pair_serviced=True
            else:
                # No qualifying positive prefix: retain the original lineage
                # service/score order and its exact suspended-action handling.
                by_lineage={}
                ranks={}
                for k in open_ids:
                    seed=nodes[k]['seed_id'];by_lineage.setdefault(seed,[]).append(k)
                    ranks[k]=(score(np.asarray(nodes[k]['q7']),nodes[k]['g_s'],seed)['score'],k)
                lineage=min(by_lineage,key=lambda seed:(lineage_services[seed],
                    min(ranks[k]for k in by_lineage[seed])))
                candidates=by_lineage[lineage]
                unfinished=[k for k in candidates if 'suspended_active'in nodes[k]]
                for k in unfinished:validate_suspended_action(k,nodes[k]['suspended_active'])
                nid=(min(unfinished,key=lambda k:(nodes[k]['suspended_active']['record_index'],k))
                     if unfinished else min(candidates,key=ranks.__getitem__))
            open_ids.discard(nid);node=nodes[nid];lineage_services[node['seed_id']]+=1;selection_rounds+=1;new_frontier_selections+=1
            if 'suspended_active'in node:
                active=node.pop('suspended_active')
                validate_suspended_action(nid,active)
                on_record(dict(stage='reverse_frontier_action_resumed',node_id=nid,seed_id=node['seed_id'],
                    phase=active['phase'],record_index=active['record_index'],
                    lineage_service_count=lineage_services[node['seed_id']],frontier_service_policy_id=FRONTIER_SERVICE_POLICY))
            else:
                expanded.add(nid)
                rank=score(np.asarray(node['q7']),node['g_s'],node['seed_id'],forced_goal_index);visits[node['seed_id']]+=1
                goal=fronts[rank['goal_index']]
                record=dict(expansion_index=len(expansions),node_id=nid,parent_id=node['parent_id'],seed_id=node['seed_id'],q7=node['q7'],tail_path_cost_s=node['g_s'],selection_score=rank,chosen_initial_frontier=goal['frontier_id'],selection_policy='nearest_untried_component_rejoin'if forced_goal_index is not None else'lineage_expansion',actions=[])
                expansions.append(record);on_record(dict(stage='reverse_frontier_selected',**{k:v for k,v in record.items()if k!='actions'},
                    lineage_service_count=lineage_services[node['seed_id']],frontier_service_policy_id=FRONTIER_SERVICE_POLICY))
                active=dict(node_id=nid,goal_index=rank['goal_index'],record_index=len(expansions)-1,phase='direct',local=[])
        node=nodes[active.get('repair_source_node_id',active['node_id'])];q=np.asarray(node['q7']);goal=fronts[active['goal_index']];target=np.asarray(goal['q7'])
        record=expansions[active['record_index']];phase=active['phase']
        if phase=='direct':
            direct=recheck(node['q7'],target.tolist(),record.get('direct_to_initial_frontier'));record['direct_to_initial_frontier']=direct
            if is_pending(direct):termination='query_wall_or_surface_budget_pending';break
            witness=direct.get('witness')or{}
            if not direct['valid']and witness.get('observation_id')is not None and witness.get('valid')is False:
                frontier_failures[goal['frontier_id']]+=1
                new_direct_failures.append(dict(expansion_index=record['expansion_index'],frontier_id=goal['frontier_id'],witness=deepcopy(witness)))
            if direct['valid']:active['phase']='finish';continue
            if not witness:active=None;continue
            active['phase']='diagnostics';continue
        if phase=='finish':
            found=finish(node,goal,record['direct_to_initial_frontier'])
            if found:solution=[found];termination='complete_directed_registered_initial_to_original_target_verified';break
            if finish_budget_pending:termination='query_wall_or_surface_budget_pending';break
            active=None;continue
        if phase=='diagnostics':
            extend(active['local'],contact_models(record['direct_to_initial_frontier']['witness']))
            if not budget_available():termination='query_wall_or_surface_budget_pending';break
            active['phase']='prefix';continue
        if phase=='prefix':
            prefix=record['direct_to_initial_frontier'].get('continuous_safe_prefix')
            if prefix is not None:
                point=np.asarray(prefix['q7']);distance,_=nearest(point)
                if max(abs(point-q)/res)>=1 and distance>=.5:
                    proof=edge_check(node['q7'],point.tolist(),preserved_duration_s=prefix['preserved_duration_s'],source_timing_certificate=prefix['source_timing_certificate'],source_fraction=prefix['alpha'],source_segment=[prefix['parent_source_q7'],prefix['parent_target_q7']])
                    if is_pending(proof):termination='query_wall_or_surface_budget_pending';break
                    item=dict(kind='reverse_safe_prefix_approach',proof=proof,q7=point.tolist())
                    if proof['valid']:
                        item['new_node_id']=add(node,point,proof,item['kind'],goal)
                        active['repair_source_node_id']=item['new_node_id']
                        record['repair_source']=dict(node_id=item['new_node_id'],q7=point.tolist(),
                            actual_prefix_proof=deepcopy(proof),original_action_node_id=active['node_id'])
                    record['actions'].append(item)
            active['phase']='predict';continue
        if phase=='predict':
            bank=history+active['local'];predictions,selection=local_predictions(request,q,target,limits,bank,contact_value)
            record['base_model_selection']=dict(bank_count=len(bank),representatives=selection.get('retained_history_representative_count'),active_models=len(selection['active']),scope=[node['node_id'],goal['frontier_id']])
            predictions.sort(key=lambda x:(score(np.asarray(x['q7']),node['g_s'],node['seed_id'])['score'],x['kind']))
            predictions=order_actions(predictions,'original_local_predictions',record,node,target)
            active.update(bank=bank,predictions=predictions,prediction_index=0,revision=0,action_models=[],action_lookahead_points=[],item_index=None,candidate=None,phase='actions')
            active['orthogonal_fallback']=dict(before=global_frontier_gap(),base_kinds=[p['kind']for p in predictions],prepared=False)
            continue
        if phase=='action_diagnostics':
            item=record['actions'][active['item_index']];w=item['proof']['witness']
            extend(active['action_models'],contact_models(w))
            if not budget_available():termination='query_wall_or_surface_budget_pending';break
            active['action_lookahead_points']=[dict(kind='current_action_rejected_segment_end',q7=active['candidate']['q7']),dict(kind='current_action_actual_witness',q7=w['q7'])]
            active.update(revision=1,candidate=None,item_index=None,phase='actions');continue
        if phase!='actions':raise ValueError('Unknown reverse search checkpoint phase')
        if active['prediction_index']>=len(active['predictions']):
            gate=active.get('orthogonal_fallback')
            if gate is not None and not gate['prepared']:
                gate['prepared']=True;after=global_frontier_gap();gate['after_original_actions']=after
                required={'goal_projection','tangent_positive','tangent_negative'}
                checked={a['kind']for a in record['actions']if a.get('proof')and not is_pending(a['proof'])}
                gate['original_three_actually_checked']=set(gate['base_kinds'])==required and required<=checked
                before=gate['before'];gate['global_gap_improved']=any(after[key]<before[key]for key in('axis_time_s','TCP_time_s'))
                gate['added_kinds']=[]
                if gate['original_three_actually_checked']and not gate['global_gap_improved']:
                    references=[dict(reference_id=f['frontier_id'],q7=f['q7'],source=f.get('frontier_source'))for f in fronts]
                    made,_=local_predictions(request,q,target,limits,active['bank'],contact_value,known_direction_references=references)
                    extra=[p for p in made if p.get('direction_reference')]
                    extra.sort(key=lambda p:(score(np.asarray(p['q7']),node['g_s'],node['seed_id'])['score'],p['kind']))
                    extra=order_actions(extra,'triggered_orthogonal_fallback',record,node,target)
                    assert len(extra)<=2
                    active['predictions'].extend(extra);gate['added_kinds']=[p['kind']for p in extra]
                record['orthogonal_fallback']=deepcopy(gate)
                on_record(dict(stage='reverse_orthogonal_fallback_decided',node_id=node['node_id'],**deepcopy(gate)))
                if gate['added_kinds']:continue
            active=None;continue
        prediction=active['predictions'][active['prediction_index']];kind=prediction['kind']
        if active['candidate'] is None:
            if active['action_models']:
                bank=active['bank'];made,_=local_predictions(request,q,target,limits,bank+active['action_models'],contact_value,only_kind=kind,
                    current_action_model_indices=range(len(bank),len(bank)+len(active['action_models'])),current_action_lookahead_points=active['action_lookahead_points'],
                    saved_direction_reference=prediction.get('direction_reference'))
                if not made:next_prediction();continue
                candidate=made[0]
            else:candidate=prediction
            point=np.asarray(candidate['q7']);distance,close=nearest(point)
            item=dict(kind=kind,revision=active['revision'],prediction=candidate,nearest_existing_node=close,nearest_existing_distance=distance,
                scoped_action_model_count=len(active['action_models']),constraint_scope=[node['node_id'],goal['frontier_id'],kind])
            record['actions'].append(item);active.update(candidate=candidate,item_index=len(record['actions'])-1)
            signature=(tuple(q),tuple(point))
            if not candidate['eligible']:item['status']='local_prediction_infeasible';next_prediction();continue
            if distance<.5:item['status']='near_existing_search_node_skipped_without_merging';near_skips.append(item);next_prediction();continue
            if signature in attempted:item['status']='unchanged_action_already_rejected';next_prediction();continue
        candidate=active['candidate'];item=record['actions'][active['item_index']]
        learning=action_snapshot(request,node['q7'],target.tolist(),candidate,
            search_side='reverse',node_id=node['node_id'],revision=active['revision'])
        proof=recheck(node['q7'],candidate['q7'],item.get('proof'));item['proof']=proof
        on_record(observed_action(learning,proof,pending=is_pending(proof)))
        if is_pending(proof):
            item['status']='budget_pending';termination='query_wall_or_surface_budget_pending';break
        attempted.add((tuple(q),tuple(candidate['q7'])))
        on_record(dict(stage='reverse_frontier_action_checked',node_id=node['node_id'],seed_id=node['seed_id'],goal=goal['frontier_id'],kind=kind,revision=active['revision'],valid=proof['valid'],pair=(proof.get('witness')or{}).get('pair')))
        if proof['valid']:
            item.update(status='complete_new_safe_edge',new_node_id=add(node,np.asarray(candidate['q7']),proof,kind,goal));next_prediction();continue
        item['status']='actual_local_action_rejected';w=proof.get('witness')
        if w and w.get('pair')and active['revision']==0:active['phase']='action_diagnostics';continue
        next_prediction()
    return dict(schema='bounded_reverse_multifront_component_connection/v1',status='complete'if solution else'pending',completed_paths=solution,normalization=normalization,
        seed_frontier_count=len(nodes)-len(new_edges),requested_seed_count=len(seeds),rejected_seeds=rejected_seeds,expanded_frontier_count=len(expansions),
        distinct_seed_lineages_expanded=len({x['seed_id']for x in expansions}),distinct_initial_frontier_targets_used=len({x['chosen_initial_frontier']for x in expansions}),
        expansions=expansions,all_frontiers=list(nodes.values()),new_tree_edges=new_edges,join_attempts=join_attempts,near_repeat_search_skips=near_skips,
        near_states_never_merged_as_verified_connections=True,failed_models_are_frontier_action_local=True,termination_reason=termination,
        wall_s=perf_counter()-started,proven_unreachable=False,accepted=False,current_joint_verified=False,search_orientation='target component toward multiple exact initial fronts',
        new_direct_failures=new_direct_failures,resumed=resume_state is not None,selection_rounds_this_call=selection_rounds,
        preferred_pair_serviced=preferred_pair_serviced,new_frontier_selections_this_call=new_frontier_selections,
        frontier_service_policy_id=FRONTIER_SERVICE_POLICY,lineage_service_counts=dict(lineage_services),
        suspended_frontier_count=sum('suspended_active'in n for n in nodes.values()),
        learned_controller_called=ranking_inferences>0,
        neural_action_ranking=dict(batch_count=ranking_batches,inference_calls=ranking_inferences,model_sha256s=sorted(ranking_models),
            actual_new_batches_only=True,pending_lists_reordered=False),
        finish_resume_policy='recheck_finish_from_start_using_exact_callback_cache',
        updated_kernel_request=request,pending_initial_frontiers=pending_fronts,
        resume_state=checkpoint()if not solution else None)
