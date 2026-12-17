"""Recheck prior joint motions against current curves and physical geometry.

The input carries no acceptance. A passed process still needs independent
entry/exit connections and a common-clock check before execution allocation.
"""
from copy import deepcopy
from math import ceil
from pathlib import Path
from source_contract import input_backend
from time import perf_counter
import json
from shared_route_common_time import fingerprint

RESUMABLE_STATUSES = {'query_or_wall_budget_pending', 'atomic_query_finished_after_wall_budget'}


def proposal_attempt_history(attempts):
    """Budget exhaustion defers this exact proposal; it does not eliminate it."""
    latest={r['proposal_key']:r for r in attempts}
    tried={key for key,row in latest.items()if row['status']not in RESUMABLE_STATUSES}
    return latest,tried


def proposal_priority(proposal,key,latest):
    """A stalled resume yields to untried or advancing alternatives."""
    previous=latest.get(key,{})
    stalled=previous.get('status')in RESUMABLE_STATUSES and previous.get('consecutive_no_new_observations',0)>0
    return int(stalled),proposal['task_id'],proposal['mode_id']


def apply_elapsed_budget(receipt,time_limit_s):
    """An observed geometric counterexample remains a counterexample."""
    exceeded=receipt['wall_s']>time_limit_s
    receipt['budget_exceeded']=exceeded
    if exceeded and receipt['status']in {'pending','query_or_wall_budget_pending','sampled_body_self_pass'}:
        receipt.update(status='atomic_query_finished_after_wall_budget',passed=False)
    return receipt


def recheck_process(station,mode,curve,source,folder,*,max_queries=600,time_limit_s=60.,resume_receipt=None):
    import numpy as np
    from cross_side_constraint import resolve_policy,evaluate_owner
    robot,tool=mode['robot_id'],mode['tool_symbol'];arm=source.arm(robot,tool)
    profile=station.scenario.profile.to_dict();p=profile['robots'][robot]
    owner=evaluate_owner(curve.source_points_m.tolist(),robot,
        [p['world_from_base_zero_m'][i][3]for i in range(3)],resolve_policy(station.config.get('paper_execution_ownership_policy')))
    path=mode['process'];q=np.asarray(path['q7'],float);ts=np.asarray(path['time_s'],float);us=np.asarray(path['source_u'],float)
    if (q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or len(ts)!=len(q) or len(us)!=len(q)
        or not np.isfinite(q).all() or not np.isfinite(ts).all() or not np.isfinite(us).all()
        or ts[0]!=0 or np.any(np.diff(ts)<=0) or us[0]!=0 or us[-1]!=1 or np.any(np.diff(us)<0)):
        raise ValueError('Proposal must contain an ordered whole-source q7/time curve')
    receipt=dict(schema='current_process_proposal_recheck/v1',task_id=mode['task_id'],robot_id=robot,
        source_mode_id=mode['mode_id'],physical_components=station.paper_physical_components,
        planning_profile_id=profile['profile_id'],base_frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],
            e1_world_displacement_per_m=v['e1_world_displacement_per_m'])for r,v in profile['robots'].items()},
        reference_revision=curve.reference_revision,owner=owner,geometry_queries=0,passed=False,
        complete_route_verified=False,joint_verified=False,status='pending',command_digest=fingerprint(path),
        motion_constraint_failure=None)
    started=perf_counter();states=[];seen=set();errors=[];original_errors=[]
    lo,hi=station.scenario.profile.rail_interval(robot)
    for qa,qb,ta,tb,ua,ub in zip(q,q[1:],ts,ts[1:],us,us[1:]):
        count=max(1,ceil((tb-ta)/.025),ceil(abs(qb[0]-qa[0])/.004),*(ceil(abs(a-b)/.01)for a,b in zip(qa[1:],qb[1:])))
        for i in range(count+1):
            values=qa+(qb-qa)*i/count;u=ua+(ub-ua)*i/count;key=tuple(values)
            # The same pose at distinct source progress still needs tracking.
            tcp,axis,outlet=arm.process_point(values)
            errors.append(float(np.linalg.norm(tcp-curve.eval(u))))
            original_errors.append(float(np.linalg.norm(tcp-curve.original(u))))
            valid=lo<=values[0]<=hi and bool(np.all(values[1:]>=arm.limits_rad[:,0])and np.all(values[1:]<=arm.limits_rad[:,1]))
            if not(owner['allowed']and valid and errors[-1]<=.0015 and original_errors[-1]<=.0015):
                receipt.update(status='current_curve_or_motion_constraint_failed',failure_q7=values.tolist(),failure_source_u=float(u),
                    motion_constraint_failure='rail_interval' if not lo<=values[0]<=hi else None)
                break
            if key not in seen:
                seen.add(key);states.append(dict(q7=values.tolist(),source_u=float(u),virtual_tcp_m=tcp.tolist()))
        if receipt['status']!='pending':break
    receipt.update(maximum_curve_error_m=max(errors,default=None),maximum_original_error_m=max(original_errors,default=None))
    observations=[];folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    retained={};resume_file=None
    if resume_receipt is not None:
        resume_file=Path(resume_receipt)
        if resume_file.exists():
            previous=json.loads(resume_file.read_text(encoding='utf-8'))
            context=('task_id','robot_id','physical_components','planning_profile_id','base_frames','reference_revision','command_digest')
            if previous.get('status')in RESUMABLE_STATUSES and all(previous.get(k)==receipt.get(k)for k in context):
                old_file=Path(previous['observation_file'])
                if old_file.exists():
                    with old_file.open(encoding='utf-8')as stream:
                        for line in stream:
                            row=json.loads(line);answer=row['observation'];q7=tuple(row['q7'])
                            if (answer.get('valid')is True and answer.get('robot_id')==robot and
                                answer.get('tool_symbol')==tool and tuple(answer.get('q7',[]))==q7):
                                retained[q7]=answer
    receipt.update(reused_observations=0,resume_source_receipt=str(resume_file)if retained else None)
    if receipt['status']=='pending':
        with (folder/'observations.jsonl').open('w',encoding='utf-8')as stream:
            for state in states:
                key=tuple(state['q7'])
                if key in retained:
                    answer=retained[key];receipt['reused_observations']+=1
                else:
                    if receipt['geometry_queries']>=max_queries or perf_counter()-started>=time_limit_s:
                        receipt['status']='query_or_wall_budget_pending';break
                    answer=source.check_static(robot,tool,state['q7']);receipt['geometry_queries']+=1
                observations.append(answer)
                stream.write(json.dumps(dict(state,observation=answer),ensure_ascii=False,separators=(',',':'))+'\n');stream.flush()
                if not answer['valid']:
                    receipt.update(status='actual_body_or_self_collision',failure=answer);break
            else:receipt.update(status='sampled_body_self_pass',passed=True)
    receipt.update(wall_s=perf_counter()-started,sample_count=len(states),checked_state_count=len(observations),observation_file=str(folder/'observations.jsonl'))
    if observations:
        receipt.update(minimum_body_m=min(x['lower_bound_m']for r in observations for x in r['body_scenarios']),
            minimum_self_m=min(r['self_lower_bound_m']for r in observations))
    apply_elapsed_budget(receipt,time_limit_s)
    (folder/'result.json').write_text(json.dumps(receipt,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
    return receipt


def refresh_available_proposals(station,wanted,old,reference,source,output,progress,*,max_tasks,max_queries,time_limit_s):
    from reference_curves import ReferenceCurve
    from paper_cold_modes import _read,_save,provider_path
    from route_reuse_components import task_reference
    resources=(input_backend()/'paper_algorithm_inputs')
    proposals=[]
    for name in ('reachable_route_library.json','alternative_process_modes.json','owner_transfer_modes.json',
                 'generated_process_modes.json','periodic_process_modes.json','unverified_process_proposals.json'):
        provider=_read(resources/name)if(resources/name).exists()else{}
        for mode in provider.get('modes',[]):
            if mode['task_id']in wanted:proposals.append(mode)
    attempts=list(old.get('retained_proposal_attempts',[]));latest,tried=proposal_attempt_history(attempts)
    modes={m['mode_id']:m for m in old.get('modes',[])};paths={p['air_path_id']:p for p in old.get('paths',[])}
    refs=dict(old.get('source_task_references',{}));attempted=[];generated=[];fresh=0
    began=perf_counter();proposal_results=[]
    keyed=[(fingerprint(dict(robot=m['robot_id'],tool=m['tool_symbol'],process=m['process'],
        physical=station.paper_physical_components,reference=reference['curves'][m['task_id']]['reference_revision'])),m)for m in proposals]
    for key,proposal in sorted(keyed,key=lambda item:proposal_priority(item[1],item[0],latest)):
        task=proposal['task_id']
        if task in attempted:continue
        if key in tried:continue
        remaining_queries=max_queries-fresh
        remaining_wall=time_limit_s-(perf_counter()-began)
        if remaining_queries<=0 or remaining_wall<=0:break
        curve=ReferenceCurve.from_dict(reference['curves'][task])
        progress(dict(stage='changed_scene_proposal_recheck',completed=len(attempted),total=max_tasks,
            message=f'按当前胶路与车身复核已有运动候选：{task}'))
        attempt_folder=output/'proposal_refresh'/str(len(attempted)+1)
        receipt=recheck_process(station,proposal,curve,source,attempt_folder,
            max_queries=remaining_queries,time_limit_s=remaining_wall,
            resume_receipt=latest.get(key,{}).get('receipt_file'))
        attempted.append(task);fresh+=receipt['geometry_queries'];refs[task]=task_reference(station.seams[task])
        proposal_results.append(dict(task_id=task,source_mode_id=proposal['mode_id'],proposal_key=key,
            status=receipt['status'],motion_constraint_failure=receipt['motion_constraint_failure'],
            maximum_curve_error_m=receipt.get('maximum_curve_error_m'),
            maximum_original_error_m=receipt.get('maximum_original_error_m'),
            geometry_queries=receipt['geometry_queries'],wall_s=receipt['wall_s'],
            budget_exceeded=receipt.get('budget_exceeded',False),receipt_file=str(attempt_folder/'result.json')))
        attempts.append(dict(proposal_key=key,task_id=task,status=receipt['status'],
            receipt_file=str(attempt_folder/'result.json'),not_an_unreachable_certificate=True,
            new_observation_count=receipt['geometry_queries'],checked_state_count=receipt['checked_state_count'],
            consecutive_no_new_observations=(latest.get(key,{}).get('consecutive_no_new_observations',0)+1
                if receipt['status']in RESUMABLE_STATUSES and receipt['geometry_queries']==0 else 0)))
        if receipt['passed']:
            process=deepcopy(proposal['process']);process['reference_revision']=curve.reference_revision
            component=dict(time_invariant_body_self_available=True,current_required_sampling_complete=True,
                physical_scene=fingerprint(station.paper_physical_components),source='current_process_proposal_recheck',
                observation_file=receipt['observation_file'],minimum_body_m=receipt['minimum_body_m'],minimum_self_m=receipt['minimum_self_m'],
                reference_revision=curve.reference_revision,command_digest=receipt['command_digest'])
            mode=dict(mode_id='refreshed:'+key,task_id=task,robot_id=proposal['robot_id'],tool_symbol=proposal['tool_symbol'],
                process=process,static_component=component,body_self_verified=True,complete_route_verified=False)
            modes[mode['mode_id']]=mode;generated.append(task)
            path_id='process_air:'+mode['mode_id']
            paths[path_id]=dict(air_path_id=path_id,robot_id=mode['robot_id'],tool_symbol=mode['tool_symbol'],
                **process,tool_symbols=[mode['tool_symbol']]*len(process['q7']),static_component=component,
                glue_on=False,current_numeric_pass=True,current_connection_verified=False)
        if len(attempted)>=max_tasks:break
    if not attempted:return None
    profile=station.scenario.profile.to_dict()
    provider=dict(old,schema='user_entry_mode_feedback/v1',profile_id=profile['profile_id'],
        physical_components=station.paper_physical_components,source_task_references=refs,
        base_frames={r:dict(world_from_base_zero_m=p['world_from_base_zero_m'],e1_world_displacement_per_m=p['e1_world_displacement_per_m'])
            for r,p in profile['robots'].items()},modes=list(modes.values()),paths=list(paths.values()),
        retained_proposal_attempts=attempts,joint_evidence_inherited=False)
    _save(provider_path(station),provider)
    result=dict(status='current_scene_prior_motion_rechecked',attempted_task_ids=attempted,
        generated_mode_count=len(generated),connected_mode_count=0,completed_task_ids=[],
        process_rechecked_task_ids=generated,geometry_queries=fresh,current_joint_verified=False,
        proposal_results=proposal_results,wall_s=perf_counter()-began,
        scope='whole process only; entry and exit remain independent planning requirements')
    _save(output/'result.json',result)
    return result
