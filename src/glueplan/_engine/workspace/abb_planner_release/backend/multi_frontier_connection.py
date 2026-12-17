"""Finite best-first connection over actual safe frontiers.

Old geometry is not inferred from proximity. A new node requires a complete
edge oracle. Failure models belong to their frontier and repair action.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from time import perf_counter
import numpy as np
from scipy.optimize import minimize,Bounds,LinearConstraint
from lookahead_contact_activation import select_contact_constraints
from contact_learning_feedback import action_snapshot,observed_action


def local_predictions(request,q,goal,limits,models,contact_value,*,only_kind=None,current_action_model_indices=(),current_action_lookahead_points=(),known_direction_references=(),saved_direction_reference=None):
    res=np.asarray(request['axis_resolution']);radius=8.*res
    selected=select_contact_constraints(models,q,goal,limits,res,contact_value,
        raw_required_m=request['proposal_required_separation_m'],history_plane_policy='nearest_per_entity_feature_shift',
        current_action_model_indices=current_action_model_indices,current_action_lookahead_points=current_action_lookahead_points)
    if not selected['A']:
        # No locally supported contact plane is a free-space proposal case,
        # never a clearance verdict. Keep the existing goal action identity
        # so a real rejection can use the original contact-feedback revision.
        if only_kind not in (None,'goal_projection'):return [],selected
        toward=(goal-q)/radius;desired=toward/max(1.,float(np.linalg.norm(toward))/.7)
        lo=np.maximum(-1.,(limits[:,0]-q)/radius);hi=np.minimum(1.,(limits[:,1]-q)/radius)
        step=np.clip(desired,lo,hi);point=np.clip(q+radius*step,limits[:,0],limits[:,1])
        return [dict(kind='goal_projection',q7=point.tolist(),solver_success=True,
            solver_message='Closed-form box projection with no active local contact constraints',
            predicted_constraint_margin_m=None,normalized_motion=float(np.linalg.norm((point-q)/res)),
            eligible=bool(np.isfinite(point).all()),active_models=0,selected_constraint_jacobians=[],
            proposal_source='bounded_goal_progress_without_active_local_contact_model',
            geometry_acceptance_claimed=False)],selected
    A=np.asarray(selected['A']);rhs=np.asarray(selected['rhs']);toward=(goal-q)/radius
    desired=toward/max(1.,float(np.linalg.norm(toward))/.7)
    binding=A[rhs>=-.001]
    if not len(binding):binding=A[[int(np.argmax(rhs))]]
    J=binding/np.maximum(np.linalg.norm(binding,axis=1,keepdims=True),1e-12)
    _,singular,Vt=np.linalg.svd(J,full_matrices=True);rank=int(np.sum(singular>max(1e-8,float(singular[0])*.05)))
    null=Vt[rank:].T;tangent=null@(null.T@toward)if null.shape[1]else np.zeros_like(q)
    directions=[('goal_projection',desired)]
    if null.shape[1]:
        norm=float(np.linalg.norm(tangent))
        if norm>1e-6:tangent/=norm
        else:
            i=max((abs(float(null[:,i]@toward)),i)for i in range(null.shape[1]))[1]
            tangent=null[:,i]/np.linalg.norm(null[:,i])
        directions.extend([('tangent_positive',.5*tangent),('tangent_negative',-.5*tangent)])
    # Explicit opt-in after the caller has exhausted the original three actions.
    # References only choose a direction; the same QP and real edge oracle still
    # determine a feasible proposal and, separately, a verified motion.
    direction_metadata={};orthogonal_kinds=('contact_orthogonal_positive','contact_orthogonal_negative')
    if only_kind in orthogonal_kinds and saved_direction_reference is None:
        raise ValueError('An orthogonal action revision requires its saved direction reference')
    if known_direction_references or saved_direction_reference is not None:
        binding={key:request[key]for key in('robot_id','tool_symbol','profile_id','physical_scene','axis_speeds','axis_resolution')}
        binding.update(source_q7=q.tolist(),goal_q7=goal.tolist(),axis_limits=limits.tolist(),radius=radius.tolist())
        if saved_direction_reference is not None:
            state=saved_direction_reference
            if state['schema']!='contact_orthogonal_direction/v1'or state['binding']!=binding:
                raise ValueError('Saved orthogonal action does not match the current physical endpoint binding')
            kind=state['kind'];wanted=np.asarray(state['wanted_normalized_delta'],float)
            if kind not in orthogonal_kinds or wanted.shape!=q.shape or not np.all(np.isfinite(wanted)):
                raise ValueError('Invalid saved orthogonal action direction')
            if only_kind is not None and kind!=only_kind:raise ValueError('Saved orthogonal action kind changed')
            directions.append((kind,wanted));direction_metadata[kind]=state
        elif null.shape[1]>1:
            candidates=[];ids=set()
            for reference in known_direction_references:
                ref_id=reference['reference_id'];point=np.asarray(reference['q7'],float)
                if ref_id in ids:raise ValueError('Duplicate known direction reference identity')
                ids.add(ref_id)
                if point.shape!=q.shape or not np.all(np.isfinite(point))or np.any(point<limits[:,0])or np.any(point>limits[:,1]):
                    raise ValueError('Known direction reference lies outside the current axis domain')
                projected=null@(null.T@((point-q)/radius));orthogonal=projected-tangent*float(tangent@projected)
                length=float(np.linalg.norm(orthogonal))
                if length>1e-6:candidates.append((length,ref_id,orthogonal/length,reference,float(np.linalg.norm(projected))))
            if candidates:
                length,ref_id,unit,reference,projected_norm=min(candidates,key=lambda row:(-row[0],row[1]))
                for kind,sign in zip(orthogonal_kinds,(1.,-1.)):
                    wanted=sign*.5*unit;directions.append((kind,wanted))
                    direction_metadata[kind]=dict(schema='contact_orthogonal_direction/v1',kind=kind,sign=sign,binding=binding,
                        reference_id=ref_id,reference_q7=list(reference['q7']),reference_source=reference.get('source'),
                        selection_policy='largest_contact_null_projection_orthogonal_to_current_goal_tangent_then_reference_id',
                        unoccupied_projection_norm=length,full_null_projection_norm=projected_norm,
                        goal_tangent_normalized=tangent.tolist(),unsigned_orthogonal_unit=unit.tolist(),wanted_normalized_delta=wanted.tolist(),
                        geometry_acceptance_claimed=False)
    lo=np.maximum(-1.,(limits[:,0]-q)/radius);hi=np.minimum(1.,(limits[:,1]-q)/radius);predictions=[]
    for kind,wanted in directions:
        if only_kind is not None and kind!=only_kind:continue
        solution=minimize(lambda z:.5*float((z-wanted)@(z-wanted)),np.zeros_like(q),jac=lambda z:z-wanted,
            method='SLSQP',bounds=Bounds(lo,hi),constraints=[LinearConstraint(A,rhs,np.full(len(rhs),np.inf))],
            options=dict(maxiter=80,ftol=1e-12,disp=False))
        point=np.clip(q+solution.x*radius,limits[:,0],limits[:,1]);margin=float(np.min(A@solution.x-rhs))
        predictions.append(dict(kind=kind,q7=point.tolist(),solver_success=bool(solution.success),solver_message=str(solution.message),
            predicted_constraint_margin_m=margin,normalized_motion=float(np.linalg.norm((point-q)/res)),
            eligible=bool(solution.success and margin>=-1e-7),active_models=len(selected['active']),
            selected_constraint_jacobians=selected['linear']))
        if kind in direction_metadata:predictions[-1]['direction_reference']=direction_metadata[kind]
        if current_action_model_indices:
            predictions[-1]['current_action_constraint_feedback']=dict(policy='union_with_historical_representatives_for_this_revision_only',
                required_model_indices=list(current_action_model_indices),support_not_expanded=True,
                model_audit=[row for row in selected['audit']if row['model_index']in current_action_model_indices],
                finite_failed_action_lookahead=list(current_action_lookahead_points),geometry_acceptance_claimed=False)
    return predictions,selected


def connect_multiple_frontiers(request,*,observe,edge_check,contact_models,contact_value,tcp_at,budget_available,on_record=lambda _:None,resume_state=None,maximum_selection_rounds=None,action_ranker=None):
    """Grow actual initial-side edges; only whole-prefix checks create a front.

    A pending edge keeps its exact endpoints, timing receipt and observed
    prefix. Rechecking uses the caller's exact cache, not a skipped sample set.
    This kernel never grants a complete initial/process connection.
    """
    started=perf_counter();res=np.asarray(request['axis_resolution']);limits=np.asarray(request['axis_limits'])
    speeds=np.asarray(request['axis_speeds']);goal=np.asarray(request['target_q7']);goaltcp=np.asarray(tcp_at(goal))
    request_sha=sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    seeds=request['seed_frontiers'];goal_metrics=[]
    for s in seeds:
        q=np.asarray(s['q7']);goal_metrics.append((float(max(abs(goal-q)/speeds)),float(np.linalg.norm(np.asarray(tcp_at(q))-goaltcp))/request['air_speed_m_s']))
    axis_scale=max(1e-6,float(np.median([x[0]for x in goal_metrics])))
    tcp_scale=max(1e-6,float(np.median([x[1]for x in goal_metrics])))
    min_cost=min(s['initial_path_cost_s']for s in seeds)
    cost_scale=max(.05,float(np.median([s['initial_path_cost_s']-min_cost for s in seeds])))
    normalization=dict(axis_time_scale_s=axis_scale,TCP_time_scale_s=tcp_scale,relative_initial_path_cost_scale_s=cost_scale,
        minimum_seed_path_cost_s=min_cost,axis_weight=.5,TCP_weight=.5,path_cost_weight=.15,lineage_visit_weight=.2,
        units='all scores dimensionless; each raw time normalized by its seed-derived scale')
    nodes={};open_ids=set();expanded=set();visits=Counter();expansions=[];new_edges=[];near_skips=[];attempted=set()
    seed_index=0;seed_work=None;active=None;qualification=None;qualified_fronts={};rejected_seeds=[]
    historical=list(request['retained_contact_models'])
    ranking_batches=0;ranking_inferences=0;ranking_models=set()
    def order_actions(predictions,batch,record,node,target):
        nonlocal ranking_batches,ranking_inferences
        if action_ranker is None:return predictions
        ordered,audit=action_ranker(request,node['q7'],target.tolist(),predictions)
        if audit is not None:
            ranking_batches+=1;ranking_inferences+=audit['inference_calls'];ranking_models.add(audit['model_sha256'])
            detail=dict(batch=batch,search_side='initial',source_node_id=node['node_id'],source_q7=node['q7'],target_q7=target.tolist(),**audit)
            record.setdefault('neural_action_rankings',[]).append(detail)
            on_record(dict(stage='neural_action_batch_ordered',**detail))
        return ordered
    if resume_state is not None:
        if resume_state['schema']!='initial_multifront_search_state/v1'or resume_state['request_sha256']!=request_sha:
            raise ValueError('Initial-side checkpoint does not match the original physical request')
        saved=deepcopy(resume_state);nodes={n['node_id']:n for n in saved['nodes']};open_ids=set(saved['open_ids'])
        expanded=set(saved['expanded']);visits=Counter(saved['visits']);expansions=saved['expansions'];new_edges=saved['new_edges']
        near_skips=saved['near_skips'];attempted={(tuple(a),tuple(b))for a,b in saved['attempted']}
        seed_index=saved['seed_index'];seed_work=saved['seed_work'];active=saved['active'];qualification=saved['qualification']
        qualified_fronts=saved['qualified_fronts'];rejected_seeds=saved['rejected_seeds']
    def pending(proof):return proof.get('reason')=='budget_pending'or(proof.get('witness')or{}).get('reason')=='budget_pending'
    def recheck(a,b,previous):
        if previous and pending(previous)and 'timing_certificate'in previous:
            return edge_check(a,b,preserved_duration_s=previous['duration_s'],source_timing_certificate=previous['timing_certificate'],source_fraction=1.,source_segment=[a,b])
        return edge_check(a,b)
    def checkpoint():
        return dict(schema='initial_multifront_search_state/v1',request_sha256=request_sha,
            nodes=[{k:v for k,v in n.items()if k!='seed_reference'}for n in nodes.values()],open_ids=sorted(open_ids),
            expanded=sorted(expanded),visits=dict(visits),expansions=expansions,new_edges=new_edges,near_skips=near_skips,
            attempted=[[list(a),list(b)]for a,b in sorted(attempted)],seed_index=seed_index,seed_work=seed_work,active=active,
            qualification=qualification,qualified_fronts=qualified_fronts,rejected_seeds=rejected_seeds)
    def metrics(q,g,lineage):
        axis=float(max(abs(goal-q)/speeds));tcp=float(np.linalg.norm(np.asarray(tcp_at(q))-goaltcp))/request['air_speed_m_s']
        values=dict(axis_time_s=axis,TCP_time_s=tcp,normalized_axis=axis/axis_scale,normalized_TCP=tcp/tcp_scale,
            normalized_path_cost=(g-min_cost)/cost_scale,lineage_visits=visits[lineage])
        values['score']=.5*values['normalized_axis']+.5*values['normalized_TCP']+.15*values['normalized_path_cost']+.2*visits[lineage]
        return values
    def nearest(q):return min((float(np.linalg.norm((q-np.asarray(v['q7']))/res)),k)for k,v in nodes.items())
    def key_model(m):return(tuple(m['pair']),m.get('body_shift_m',0.),tuple(m['reference_q7']),tuple(m['local_point_a']),tuple(m['normal_world']))
    def extend(bank,made):
        keys={key_model(m)for m in bank}
        for m in made:
            if key_model(m)not in keys:bank.append(m);keys.add(key_model(m))
    def checked_path(path,work):
        # The cursor is between complete actual directed segments. A partial
        # segment retains its real proof and is rebound through the same oracle.
        while work['segment_index']<len(path['q7'])-1:
            if not budget_available():return 'pending'
            i=work['segment_index'];a,b=path['q7'][i:i+2]
            timing_certificate=path['source_slices'][i].get('current_timing_certificate')
            if timing_certificate is not None:
                proof=edge_check(a,b,preserved_duration_s=timing_certificate['duration_s'],source_timing_certificate=timing_certificate,source_fraction=1.,source_segment=[a,b])
            else:
                prior=work.get('pending_proof')
                if prior and pending(prior)and 'timing_certificate'in prior:
                    proof=recheck(a,b,prior)
                else:
                    timing=dict(stage='actual_initial_prefix',source_segment_index=i,source_segment_q7=[a,b],source_time_s=path['time_s'][i:i+2],source_slice=path['source_slices'][i])
                    proof=edge_check(a,b,retained_timing_request=timing)
            work['pending_proof']=proof
            if pending(proof):return 'pending'
            if not proof['valid']:return 'rejected'
            work['proofs'].append(proof);work['segment_index']+=1;work['pending_proof']=None
        return 'complete'
    def materialize(points,proofs):
        out=dict(q7=[deepcopy(points[0])],time_s=[0.],source_slices=[],edge_receipts=list(proofs))
        for proof_index,(a,b,proof)in enumerate(zip(points,points[1:],proofs)):
            samples=proof.get('sampled_q7')or[a,b];times=proof.get('sampled_time_s')or[0.,proof['duration_s']]
            assert samples[0]==out['q7'][-1]and samples[-1]==b
            offset=out['time_s'][-1]
            for j in range(len(samples)-1):
                parent_certificate=proof['timing_certificate'];duration=times[j+1]-times[j]
                if (len(samples)==2 and parent_certificate.get('duration_s')==duration
                        and parent_certificate.get('source_segment')==samples[j:j+2]
                        and parent_certificate.get('source_time_s')==times[j:j+2]):
                    certificate=parent_certificate
                else:
                    certificate=dict(schema='verified_initial_prefix_source_segment_duration/v1',duration_s=duration,
                        source_segment=samples[j:j+2],source_time_s=times[j:j+2],source_certificate=parent_certificate,geometry_acceptance_inherited=False)
                out['q7'].append(deepcopy(samples[j+1]));out['time_s'].append(offset+times[j+1])
                out['source_slices'].append(dict(actual_initial_side_edge_receipt_index=proof_index,parent_sample_index=j,current_timing_certificate=certificate))
        out['tool_symbols']=[request['tool_symbol']]*len(out['q7']);out['glue_on']=[False]*len(out['q7'])
        return out
    def node_path(node):
        chain=[];cur=node
        while cur['parent_id']is not None:chain.append(cur['parent_edge']);cur=nodes[cur['parent_id']]
        path=deepcopy(qualified_fronts[cur['node_id']]['registered_initial_path'])
        for edge in reversed(chain):
            assert path['q7'][-1]==edge['q7'][0]
            extra=materialize([edge['q7'][0],edge['q7'][-1]],[edge['receipt']]);offset=path['time_s'][-1]
            path['q7'].extend(extra['q7'][1:]);path['time_s'].extend(offset+t for t in extra['time_s'][1:])
            receipt_offset=len(path['edge_receipts'])
            for source in extra['source_slices']:source['actual_initial_side_edge_receipt_index']+=receipt_offset
            path['source_slices'].extend(extra['source_slices']);path['edge_receipts'].extend(extra['edge_receipts'])
        return path
    def add_child(parent,q,proof,kind):
        samples=proof.get('sampled_q7')or[parent['q7'],list(q)];times=proof.get('sampled_time_s')or[0.,proof['duration_s']]
        assert samples[0]==parent['q7']and samples[-1]==list(q)
        nid='initial_growth:'+str(len(new_edges));edge=dict(source_node_id=parent['node_id'],target_node_id=nid,q7=samples,time_s=times,
            receipt=proof,kind=kind,robot_id=request['robot_id'],tool_symbols=[request['tool_symbol']]*len(samples))
        new_edges.append(edge);nodes[nid]=dict(node_id=nid,q7=list(q),g_s=parent['g_s']+proof['duration_s'],seed_id=parent['seed_id'],parent_id=parent['node_id'],parent_edge=edge)
        open_ids.add(nid);return nid
    def retain_pending_direct_prefix(node,record,direct):
        nonlocal qualification
        prefix=direct.get('continuous_safe_prefix')or{};path=prefix.get('verified_sampled_path')or{};proof=path.get('receipt')or{}
        if (prefix.get('complete_sampled_prefix_retained')is not True or prefix.get('requires_complete_resampling')is not False
                or proof.get('valid')is not True or proof.get('only_contiguous_valid_source_samples')is not True):return
        samples=path['q7'];times=path['time_s'];end=len(samples)-1
        if (not end or samples[0]!=node['q7']or times[0]!=0. or proof['sampled_q7']!=samples
                or proof['sampled_time_s']!=times or proof['subdivisions']!=end or len(proof['observations'])!=len(samples)):return
        previous=active.get('retained_direct_prefix');start=0;parent=node
        if previous is not None:
            if previous['parent_subdivisions']!=direct['subdivisions']or previous['parent_duration_s']!=direct['duration_s']:
                raise ValueError('Retained direct prefix changed its original sampling or timing')
            start=previous['source_sample_index'];parent=nodes[previous['node_id']]
            if end<=start:return
            if samples[start]!=parent['q7']or times[start]!=previous['source_time_s']:
                raise ValueError('Retained direct prefix lost its exact adjoining sample')
        kept=deepcopy(proof)
        if start:
            # A contiguous subset of the actual already-passed source samples,
            # not a clearance prediction or an acceptance of the pending edge.
            duration=times[-1]-times[start];count=end-start
            kept.update(duration_s=duration,subdivisions=count,sampled_q7=deepcopy(samples[start:]),
                sampled_time_s=[t-times[start]for t in times[start:]],
                observations=[dict(ref,alpha=i/count)for i,ref in enumerate(proof['observations'][start:])],
                timing_certificate=dict(schema='verified_initial_prefix_source_segment_duration/v1',duration_s=duration,
                    source_segment=[samples[start],samples[-1]],source_time_s=[times[start],times[-1]],
                    source_certificate=proof['timing_certificate'],geometry_acceptance_inherited=False),
                actual_parent_prefix_sample_indices=[start,end])
        nid=add_child(parent,samples[-1],kept,'pending_direct_verified_prefix')
        active['retained_direct_prefix']=dict(node_id=nid,source_sample_index=end,source_time_s=times[-1],
            parent_duration_s=direct['duration_s'],parent_subdivisions=direct['subdivisions'])
        record['actions'].append(dict(kind='pending_direct_verified_prefix',new_node_id=nid,
            source_sample_indices=[start,end],proof=kept))
        full=node_path(nodes[nid])
        if parent['node_id']in qualified_fronts:
            # The parent has a whole current-scene Q0 chain; this suffix carries
            # every actual required sample and its original receipt references.
            assert full['q7'][0]==request['registered_initial_q7']and full['q7'][-1]==samples[-1]
            qualified_fronts[nid]=dict(q7=samples[-1],initial_path_cost_s=full['time_s'][-1],registered_initial_path=full,
                frontier_source=dict(initial_side_node_id=nid,whole_prefix_currently_rechecked=True))
        else:qualification=dict(node_id=nid,path=full,segment_index=0,proofs=[],pending_proof=None)
        on_record(dict(stage='pending_direct_prefix_retained',node_id=nid,parent_node_id=parent['node_id'],
            source_sample_indices=[start,end],new_sampled_segments=end-start,
            whole_initial_prefix_available=nid in qualified_fronts,original_direct_still_pending=True))
    def next_prediction():
        active.update(prediction_index=active['prediction_index']+1,revision=0,action_models=[],item_index=None,candidate=None,phase='actions')
    selections=int(active is not None or qualification is not None);termination='finite_frontier_expansion_limit';seed_prepared_this_round=False
    cap=int(request['maximum_frontier_expansions'])if maximum_selection_rounds is None else min(int(request['maximum_frontier_expansions']),int(maximum_selection_rounds))
    while True:
        if not budget_available():termination='query_wall_or_surface_budget_pending';break
        if qualification is not None:
            outcome=checked_path(qualification['path'],qualification)
            if outcome=='pending':termination='query_wall_or_surface_budget_pending';break
            nid=qualification['node_id']
            if outcome=='complete':
                path=materialize(qualification['path']['q7'],qualification['proofs'])
                assert path['q7'][0]==request['registered_initial_q7']and path['q7'][-1]==nodes[nid]['q7']
                qualified_fronts[nid]=dict(q7=nodes[nid]['q7'],initial_path_cost_s=path['time_s'][-1],registered_initial_path=path,
                    frontier_source=dict(initial_side_node_id=nid,whole_prefix_currently_rechecked=True))
                on_record(dict(stage='initial_side_whole_prefix_verified',node_id=nid,segments=len(path['q7'])-1))
                if nodes[nid]['q7']==request['target_q7']:
                    qualification=None;termination='actual_target_reached_pending_reverse_finish';break
            else:on_record(dict(stage='initial_side_whole_prefix_rejected',node_id=nid,proof=qualification['pending_proof']))
            qualification=None;continue
        if active is None:
            if selections>=cap:break
            if seed_index<len(seeds)and not seed_prepared_this_round:
                seed=seeds[seed_index];path=seed['initial_path_reference']
                assert path['q7'][0]==request['registered_initial_q7']and path['q7'][-1]==seed['q7']
                if seed_work is None:seed_work=dict(segment_index=0,proofs=[],pending_proof=None,point_receipt=None)
                if seed_work['point_receipt']is None:
                    receipt=observe(request['registered_initial_q7']);seed_work['point_receipt']=receipt
                    if pending(receipt):seed_work['point_receipt']=None;termination='query_wall_or_surface_budget_pending';break
                    if not receipt['valid']:
                        rejected_seeds.append(dict(seed_id=seed['seed_id'],observation=receipt));seed_index+=1;seed_work=None;seed_prepared_this_round=True;continue
                outcome=checked_path(path,seed_work)
                if outcome=='pending':termination='query_wall_or_surface_budget_pending';break
                if outcome=='complete':
                    nid=seed['seed_id'];qualified=materialize(path['q7'],seed_work['proofs'])
                    nodes[nid]=dict(node_id=nid,q7=seed['q7'],g_s=qualified['time_s'][-1],seed_id=nid,parent_id=None,parent_edge=None);open_ids.add(nid)
                    qualified_fronts[nid]=dict(q7=seed['q7'],initial_path_cost_s=qualified['time_s'][-1],registered_initial_path=qualified,
                        frontier_source=dict(initial_side_seed_id=nid,whole_prefix_currently_rechecked=True))
                else:rejected_seeds.append(dict(seed_id=seed['seed_id'],proof=seed_work['pending_proof']))
                seed_index+=1;seed_work=None;seed_prepared_this_round=True;continue
            if not open_ids:
                if seed_index<len(seeds):seed_prepared_this_round=False;continue
                termination='finite_queued_frontiers_exhausted';break
            nid=min(open_ids,key=lambda x:(metrics(np.asarray(nodes[x]['q7']),nodes[x]['g_s'],nodes[x]['seed_id'])['score'],x))
            open_ids.remove(nid);node=nodes[nid];expanded.add(nid);visits[node['seed_id']]+=1;selections+=1;seed_prepared_this_round=False
            rec=dict(expansion_index=len(expansions),node_id=nid,parent_id=node['parent_id'],seed_id=node['seed_id'],q7=node['q7'],selection_score=metrics(np.asarray(node['q7']),node['g_s'],node['seed_id']),actions=[])
            expansions.append(rec);active=dict(node_id=nid,record_index=len(expansions)-1,phase='direct',local=[])
            on_record(dict(stage='initial_side_frontier_selected',**{k:v for k,v in rec.items()if k!='actions'}))
        node=nodes[active['node_id']];q=np.asarray(node['q7']);record=expansions[active['record_index']];phase=active['phase']
        if phase=='direct':
            proof=recheck(node['q7'],goal.tolist(),record.get('direct_to_target'));record['direct_to_target']=proof
            if pending(proof):
                retain_pending_direct_prefix(node,record,proof)
                termination='query_wall_or_surface_budget_pending';break
            if proof['valid']:
                nid=add_child(node,goal,proof,'initial_side_direct_to_target');qualification=dict(node_id=nid,path=node_path(nodes[nid]),segment_index=0,proofs=[],pending_proof=None)
                active=None;continue
            if not proof.get('witness'):active=None;continue
            active['phase']='diagnostics';continue
        if phase=='diagnostics':
            extend(active['local'],contact_models(record['direct_to_target']['witness']))
            if not budget_available():termination='query_wall_or_surface_budget_pending';break
            active['phase']='prefix';continue
        if phase=='prefix':
            prefix=record['direct_to_target'].get('continuous_safe_prefix')
            if prefix is not None:
                point=np.asarray(prefix['q7']);separation,_=nearest(point)
                if max(abs(point-q)/res)>=1 and separation>=.5:
                    proof=edge_check(node['q7'],point.tolist(),preserved_duration_s=prefix['preserved_duration_s'],source_timing_certificate=prefix['source_timing_certificate'],source_fraction=prefix['alpha'],source_segment=[prefix['parent_source_q7'],prefix['parent_target_q7']])
                    active['prefix_proof']=proof
                    if pending(proof):termination='query_wall_or_surface_budget_pending';break
                    item=dict(kind='safe_prefix_approach',proof=proof,q7=point.tolist());record['actions'].append(item)
                    if proof['valid']:
                        nid=add_child(node,point,proof,item['kind']);item['new_node_id']=nid
                        qualification=dict(node_id=nid,path=node_path(nodes[nid]),segment_index=0,proofs=[],pending_proof=None)
            active['phase']='predict';continue
        if phase=='predict':
            bank=historical+active['local'];predictions,selection=local_predictions(request,q,goal,limits,bank,contact_value)
            predictions.sort(key=lambda x:(metrics(np.asarray(x['q7']),node['g_s'],node['seed_id'])['score'],x['kind']))
            predictions=order_actions(predictions,'original_local_predictions',record,node,goal)
            record['base_model_selection']=dict(bank_count=len(bank),active_models=len(selection['active']),scope='only this initial-side frontier-to-target repair')
            active.update(bank=bank,predictions=predictions,prediction_index=0,revision=0,action_models=[],item_index=None,candidate=None,phase='actions');continue
        if phase=='action_diagnostics':
            item=record['actions'][active['item_index']];extend(active['action_models'],contact_models(item['proof']['witness']))
            if not budget_available():termination='query_wall_or_surface_budget_pending';break
            active.update(revision=1,candidate=None,item_index=None,phase='actions');continue
        if phase!='actions':raise ValueError('Unknown initial-side checkpoint phase')
        if active['prediction_index']>=len(active['predictions']):active=None;continue
        prediction=active['predictions'][active['prediction_index']];kind=prediction['kind']
        if active['candidate']is None:
            if active['action_models']:
                made,_=local_predictions(request,q,goal,limits,active['bank']+active['action_models'],contact_value,only_kind=kind)
                if not made:next_prediction();continue
                candidate=made[0]
            else:candidate=prediction
            point=np.asarray(candidate['q7']);separation,close=nearest(point)
            item=dict(kind=kind,revision=active['revision'],prediction=candidate,nearest_existing_node=close,nearest_existing_distance=separation,scoped_action_model_count=len(active['action_models']))
            record['actions'].append(item);active.update(candidate=candidate,item_index=len(record['actions'])-1)
            if not candidate['eligible']:item['status']='local_prediction_infeasible';next_prediction();continue
            if separation<.5:item['status']='near_existing_search_node_skipped_without_merging';near_skips.append(item);next_prediction();continue
            if(tuple(q),tuple(point))in attempted:item['status']='unchanged_action_already_rejected';next_prediction();continue
        candidate=active['candidate'];item=record['actions'][active['item_index']]
        learning=action_snapshot(request,node['q7'],goal.tolist(),candidate,
            search_side='initial',node_id=node['node_id'],revision=active['revision'])
        proof=recheck(node['q7'],candidate['q7'],item.get('proof'));item['proof']=proof
        on_record(observed_action(learning,proof,pending=pending(proof)))
        if pending(proof):item['status']='budget_pending';termination='query_wall_or_surface_budget_pending';break
        attempted.add((tuple(q),tuple(candidate['q7'])))
        on_record(dict(stage='initial_side_frontier_action_checked',node_id=node['node_id'],kind=kind,revision=active['revision'],valid=proof['valid'],pair=(proof.get('witness')or{}).get('pair')))
        if proof['valid']:
            nid=add_child(node,np.asarray(candidate['q7']),proof,kind);item.update(status='complete_new_safe_edge',new_node_id=nid)
            qualification=dict(node_id=nid,path=node_path(nodes[nid]),segment_index=0,proofs=[],pending_proof=None);next_prediction();continue
        item['status']='actual_local_action_rejected';w=proof.get('witness')
        if w and w.get('pair')and active['revision']==0:active['phase']='action_diagnostics';continue
        next_prediction()
    return dict(schema='bounded_multifront_component_connection/v1',status='pending',completed_paths=[],normalization=normalization,
        seed_frontier_count=len(seeds),expanded_frontier_count=len(expansions),expansions=expansions,all_frontiers=list(nodes.values()),new_tree_edges=new_edges,
        qualified_initial_frontiers=list(qualified_fronts.values()),rejected_seeds=rejected_seeds,selection_rounds_this_call=selections,
        near_repeat_search_skips=near_skips,termination_reason=termination,wall_s=perf_counter()-started,proven_unreachable=False,accepted=False,
        current_joint_verified=False,learned_controller_called=ranking_inferences>0,
        neural_action_ranking=dict(batch_count=ranking_batches,inference_calls=ranking_inferences,model_sha256s=sorted(ranking_models),
            actual_new_batches_only=True,pending_lists_reordered=False),
        edge_resume_policy='same directed timing and exact callback cache; no skipped required samples',resume_state=checkpoint())
