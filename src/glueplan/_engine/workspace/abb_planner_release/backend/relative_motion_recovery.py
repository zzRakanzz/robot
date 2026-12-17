"""Current-contact proposals from TRAIN relative shapes; no route-specific answers."""
import math
import numpy as np
from air_entry_path import prepare_air_entry_path


def propose_entry_recovery(bank, start_m, goal_m, *, contact_models, physical_scene,
                           robot_id, tool_symbol, cluster_sizes, kinematic_model, spacing_m=.005):
    """Rank learned shapes by fixed TRAIN mass, oriented by the closest actual pair.

    No acceptance is inferred. Current endpoint IK, full rigid-body checks,
    initial connection, exit and common-clock verification remain mandatory.
    """
    prototypes=bank.bank['prototypes']
    if (len(cluster_sizes)!=len(prototypes) or
            any(type(n) is not int or n<1 for n in cluster_sizes)):
        raise ValueError('Positive TRAIN counts must match the frozen shape bank')
    matching=[]
    for model in contact_models:
        if (model.get('physical_scene')!=physical_scene or model.get('robot_id')!=robot_id
                or model.get('tool_symbol')!=tool_symbol):
            continue
        gap=model.get('actual_pair_distance_m');normal=np.asarray(model.get('normal_world'),float)
        if (isinstance(gap,(int,float)) and math.isfinite(gap)
                and normal.shape==(3,) and np.isfinite(normal).all()
                and np.linalg.norm(normal)>1e-9 and model.get('diagnostic_reference')):
            matching.append(model)
    if not matching:
        return dict(status='needs_current_contact_direction',candidates=[],physical_acceptance_claimed=False)
    limiting=min(matching,key=lambda m:m['actual_pair_distance_m'])
    start=np.asarray(start_m,float);goal=np.asarray(goal_m,float)
    direction=contact_motion_direction(limiting,kinematic_model)
    if direction['status']!='mapped_contact_motion':
        return dict(status=direction['status'],candidates=[],direction_source=direction,
                    no_absolute_human_pose_used=True,new_neural_training=False,physical_acceptance_claimed=False)
    decoded=bank.decode(start_m,goal_m,bend_direction=direction['tcp_direction_world'],
                        bend_scale_m=float(np.linalg.norm(goal-start)))
    if not decoded['candidates']:return decoded
    order=sorted(range(len(prototypes)),key=lambda i:(-cluster_sizes[i],prototypes[i]['prototype_id']))
    candidates=[]
    for i in order:
        candidate=decoded['candidates'][i]
        path=prepare_air_entry_path(candidate['points_m'],origin_point_m=list(start_m),
                                   target_point_m=list(goal_m),spacing_m=spacing_m)
        candidates.append(dict(prototype_id=candidate['prototype_id'],train_mass=cluster_sizes[i],
                               air_entry_path=path,physical_acceptance_claimed=False))
    return dict(status='relative_recovery_proposals',bank_identity=bank.identity,candidates=candidates,
        ranking='fixed_TRAIN_mass_before_new_geometry',direction_source=dict(
            pair=limiting['pair'],normal_world=limiting['normal_world'],
            measured_pair_distance_m=limiting['actual_pair_distance_m'],
            diagnostic_reference=limiting['diagnostic_reference'],physical_scene=physical_scene,
            kinematic_mapping=direction),
        no_absolute_human_pose_used=True,new_neural_training=False,physical_acceptance_claimed=False)


def entry_recovery_models(attempt):
    """Use the latest actual contact feedback within this entry's own lineage."""
    work=attempt.get('entry_continuation')or{}
    hard=work.get('hard_predecessor_step')or{}
    repair=(hard.get('point_projection_recovery')or{}).get('result',{}).get('contact_guided_repair')
    sources=[hard.get('feedback')]
    sources.extend(row.get('contact_guided_repair') for row in attempt.get('entry_contact_repairs',[]))
    sources.extend([(work.get('last_point_failure')or{}).get('contact_guided_repair'),repair])
    for source in reversed(sources):
        if (source or{}).get('models'):return source['models']
        for step in reversed((source or{}).get('iterations',[])):
            models=(step.get('feedback')or{}).get('models',[])
            if models:return models
    return []


def contact_motion_direction(model,kinematic_model):
    """Map a measured part-pair gap to motion of the virtual spray endpoint.

    A surface normal is a direction for the measured part, not necessarily for
    the endpoint. Differentiate the saved local gap at its own observed state,
    then map a bounded, increasing-gap joint direction through the endpoint
    Jacobian. This proposes a bend only; it neither commands these joints nor
    accepts a state without renewed full geometry checks.
    """
    q=np.asarray(model['reference_q7'],float)
    steps=np.asarray(kinematic_model['axis_step_limits'],float)
    bounds=np.asarray(kinematic_model['bounds'],float)
    if(q.ndim!=1 or steps.shape!=q.shape or bounds.shape!=(len(q),2)
            or not np.isfinite(q).all() or not np.isfinite(steps).all()
            or not np.isfinite(bounds).all() or np.any(steps<=0.)
            or np.any(bounds[:,0]>=bounds[:,1]) or np.any(q<bounds[:,0])
            or np.any(q>bounds[:,1])):
        raise ValueError('Finite current robot limits and observed joint state are required')
    value=kinematic_model['model_value'];gradient=np.empty(len(q))
    for i in range(len(q)):
        minus=q.copy();plus=q.copy();h=steps[i]*2e-5
        minus[i]=max(bounds[i,0],q[i]-h);plus[i]=min(bounds[i,1],q[i]+h)
        gradient[i]=(value(model,plus)-value(model,minus))/(plus[i]-minus[i])
    if not np.isfinite(gradient).all():raise ValueError('Nonfinite measured gap derivative')
    info=dict(schema='measured_pair_to_endpoint_direction/v1',pair=model['pair'],
              contact_kind='self' if model.get('local_point_b') is not None else 'body',
              reference_q7=q.tolist(),gradient=gradient.tolist(),
              diagnostic_reference=model['diagnostic_reference'],
              physical_scene=model['physical_scene'],new_geometry_queries=0,
              physical_acceptance_claimed=False)
    scaled=steps*gradient;size=float(np.linalg.norm(scaled))
    if size<=1e-12:
        return dict(info,status='needs_joint_configuration_or_contact_model_review',
                    reason='observed_pair_has_no_local_increasing_gap_direction')
    dq=steps*scaled/size
    # Bound-respecting tangent direction at an active joint limit.
    dq=np.clip(q+dq,bounds[:,0],bounds[:,1])-q
    predicted=float(gradient@dq)
    if predicted<=1e-12:
        return dict(info,status='needs_joint_configuration_or_contact_model_review',
                    reason='joint_limits_remove_local_increasing_gap_direction')
    point,jacobian=kinematic_model['point_and_jacobian'](q)
    jacobian=np.asarray(jacobian,float)
    if jacobian.shape!=(3,len(q)) or not np.isfinite(jacobian).all():
        raise ValueError('Finite current virtual-endpoint Jacobian is required')
    delta=jacobian@dq;length=float(np.linalg.norm(delta))
    details=dict(joint_direction=dq.tolist(),predicted_gap_increase_m=predicted,
                 endpoint_delta_m=delta.tolist(),endpoint_delta_norm_m=length)
    if length<=1e-8:
        return dict(info,**details,status='needs_joint_posture_recovery',
                    reason='increasing_pair_gap_is_endpoint_nullspace_motion')
    return dict(info,**details,status='mapped_contact_motion',tcp_direction_world=(delta/length).tolist())
