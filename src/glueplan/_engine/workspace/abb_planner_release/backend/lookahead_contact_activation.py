"""Finite local-pose lookahead; no geometry acceptance or infinite plane."""
import numpy as np

def select_contact_constraints(bank,frontier,goal,limits,resolution,contact_value,*,raw_required_m,history_plane_policy='all_local',current_action_model_indices=(),current_action_lookahead_points=(),current_witness_model_indices=()):
    """Current-witness indices require caller-authenticated scene/tool pair contacts.

    Only their exact reference pose and negative gap may bypass the 6mm band;
    the original local support and relative-sensitivity checks still apply.
    """
    q=np.asarray(frontier,float);goal=np.asarray(goal,float);limits=np.asarray(limits,float)
    resolution=np.asarray(resolution,float);radius=8.*resolution
    toward=(goal-q)/radius;desired=toward/max(1.,float(np.linalg.norm(toward))/.7)
    goal_point=np.clip(q+radius*desired,limits[:,0],limits[:,1]);eligible=[];audit=[]
    # Keep original observation indices and scalar distance tie-breaking.
    # A single batched support test also supplies the complete audit below.
    ratios=[]
    if len(bank):
        refs=np.asarray([m['reference_q7'] for m in bank],float)
        ratios=np.max(np.abs(q-refs)/(2.*radius),axis=1).tolist()
    groups={};supported=[];distances={}
    for index,ratio in enumerate(ratios):
        if ratio>1.:continue
        m=bank[index]
        key=(m['pair'][0],m.get('body_feature_id',m['pair'][1]),float(m.get('body_shift_m',0.)))
        distances[index]=float(np.linalg.norm((q-refs[index])/resolution))
        rank=(distances[index],-index,index)
        groups.setdefault(key,[]).append(rank);supported.append(index)
    if history_plane_policy=='nearest_per_entity_feature_shift':
        retained={min(values)[2]for values in groups.values()}
    elif history_plane_policy=='all_local':retained=set(supported)
    else:raise ValueError('Unknown historical plane selection policy')
    required_indices=set(current_action_model_indices)
    supported_required=required_indices.intersection(supported)
    witness_indices=set(current_witness_model_indices)
    supported_witness={index for index in witness_indices.intersection(supported)
        if np.array_equal(np.asarray(bank[index]['reference_q7']),q)
        and (bank[index].get('source')=='actual_current_FCL_contact_object_order'
            or(bank[index].get('source')=='actual_current_FCL_contact_with_positive_pair_orientation'
                and bank[index].get('positive_orientation_distance_m',0.)>1e-9))
        and bank[index].get('actual_pair_distance_m',float('inf'))<=0.
        and bank[index].get('actual_penetration_depth_m',0.)>0.}
    # Preserve historical representatives; an actual failure of this one action
    # adds its own supported local plane instead of being silently discarded.
    retained.update(supported_required)
    retained.update(supported_witness)
    for index,m in enumerate(bank):
        ratio=ratios[index]
        row=dict(model_index=index,pair=m['pair'],body_shift_m=m.get('body_shift_m',0.),
            current_q_support_ratio=ratio,activated=False,activation_reasons=[],current_action_required=index in required_indices,
            current_witness_requested=index in witness_indices,current_witness_eligible=index in supported_witness)
        audit.append(row)
        if ratio>1.:
            row['excluded_reason']='outside_original_local_q_support';continue
        key=(m['pair'][0],m.get('body_feature_id',m['pair'][1]),float(m.get('body_shift_m',0.)))
        row.update(history_group=list(key),history_group_size=len(groups[key]),
            normalized_reference_q_distance=distances[index],
            retained_group_representative=index in retained,history_plane_policy=history_plane_policy)
        if index not in retained:
            row['excluded_reason']='farther_historical_linearization_of_same_entity_feature_shift';continue
        gap=float(contact_value(m,q));gradient=[]
        for axis in range(len(q)):
            h=resolution[axis]/4.;lo=q.copy();hi=q.copy()
            lo[axis]=max(limits[axis,0],q[axis]-h);hi[axis]=min(limits[axis,1],q[axis]+h)
            gradient.append(0. if hi[axis]==lo[axis]else(contact_value(m,hi)-contact_value(m,lo))/(hi[axis]-lo[axis]))
        gradient=np.asarray(gradient);sensitivity=float(np.linalg.norm(gradient*radius))
        row.update(current_gap_m=gap,would_old_6mm_gate_reject=abs(gap)>.006,scaled_gradient_norm=sensitivity)
        if sensitivity<1e-10:
            row['excluded_reason']='zero_relative_sensitivity';continue
        eligible.append((m,gap,gradient,row))
    def trace(m,point):
        ref=np.asarray(m['reference_q7'])
        max_ratio=max(float(np.max(abs(q-ref)/(2.*radius))),float(np.max(abs(point-ref)/(2.*radius))))
        if max_ratio>1.:return dict(inside_local_q_support=False,maximum_q_support_ratio=max_ratio,enters_contact_band=False)
        gaps=[float(contact_value(m,q+(point-q)*alpha))for alpha in(0.,.25,.5,.75,1.)]
        crosses=any(a*b<=0. for a,b in zip(gaps,gaps[1:]))
        # The plane is used only from its observed positive side, or inside
        # its original local band. A remote negative-side plane is not a wall.
        enters=(gaps[0]>=0. or abs(gaps[0])<=.006)and(min(abs(x)for x in gaps)<=.006 or crosses)
        return dict(inside_local_q_support=True,maximum_q_support_ratio=max_ratio,
            sampled_gaps_m=gaps,minimum_absolute_gap_m=min(abs(x)for x in gaps),
            crosses_plane=crosses,enters_contact_band=bool(enters))
    seed=[]
    for m,gap,gradient,row in eligible:
        goal_trace=trace(m,goal_point);row['goal_lookahead']=goal_trace
        if abs(gap)<=.006 or goal_trace['enters_contact_band']:seed.append(gradient*radius)
    trials=[('goal_trust_step',goal_point)]
    if seed:
        J=np.asarray(seed);J=J/np.maximum(np.linalg.norm(J,axis=1,keepdims=True),1e-12)
        _,singular,Vt=np.linalg.svd(J,full_matrices=True)
        rank=int(np.sum(singular>max(1e-8,float(singular[0])*.05)));null=Vt[rank:].T
        tangent=null@(null.T@toward)if null.shape[1]else np.zeros_like(q)
        if np.linalg.norm(tangent)>1e-6:tangent/=np.linalg.norm(tangent)
        elif null.shape[1]:
            chosen=max((abs(float(null[:,i]@toward)),i)for i in range(null.shape[1]))[1]
            tangent=null[:,chosen]/np.linalg.norm(null[:,chosen])
        if np.linalg.norm(tangent)>1e-6:
            for sign in(1.,-1.):
                trials.append(('positive_tangent_trust_step'if sign>0 else'negative_tangent_trust_step',
                    np.clip(q+sign*.5*radius*tangent,limits[:,0],limits[:,1])))
    A=[];rhs=[];linear=[];selected=[]
    for m,gap,gradient,row in eligible:
        reasons=[]
        if abs(gap)<=.006:reasons.append('current_local_contact_band')
        current_penetration=bool(row['current_witness_eligible']and gap<0.)
        if current_penetration:reasons.append('current_actual_penetration_witness')
        forecasts=[]
        scoped_trials=trials+[(p['kind'],np.asarray(p['q7'],float))for p in current_action_lookahead_points]if row['model_index']in supported_required else trials
        for kind,point in scoped_trials:
            result=trace(m,point);forecasts.append(dict(kind=kind,**result))
            if result['enters_contact_band']:reasons.append(kind+'_enters_local_contact_band')
        row['finite_candidate_forecasts']=forecasts;row['activation_reasons']=reasons
        if not reasons:
            row['excluded_reason']='finite_local_candidates_do_not_enter_contact_band';continue
        row['activated']=True;row['activated_by_current_witness']=current_penetration
        row['activated_only_by_lookahead']=abs(gap)>.006 and not current_penetration
        required=max(float(m['required_local_separation_m']),float(raw_required_m))
        A.append((gradient*radius).tolist());rhs.append(required-gap);selected.append(m)
        linear.append(dict(pair=m['pair'],body_shift_m=m.get('body_shift_m',0.),gap_m=gap,
            required_m=required,gradient=gradient.tolist(),activation_reasons=reasons,
            activated_only_by_lookahead=row['activated_only_by_lookahead'],activated_by_current_witness=current_penetration))
    return dict(active=selected,A=A,rhs=rhs,linear=linear,audit=audit,bank_model_count=len(bank),locally_supported_before_grouping=len(supported),history_group_count=len(groups),retained_history_representative_count=len(retained),
        finite_lookahead_points=[dict(kind=kind,q7=point.tolist())for kind,point in trials],
        lookahead_only_active_count=sum(bool(row.get('activated_only_by_lookahead'))for row in audit),
        current_action_model_indices=sorted(required_indices),supported_current_action_model_indices=sorted(supported_required),
        current_witness_model_indices=sorted(witness_indices),supported_current_witness_model_indices=sorted(supported_witness),
        geometry_acceptance_claimed=False,local_q_support_was_not_expanded=True)
