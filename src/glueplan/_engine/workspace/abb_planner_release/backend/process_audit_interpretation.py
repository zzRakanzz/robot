"""1.2.11 interpretation correction over immutable 1.2.10 numerical evidence."""
from copy import deepcopy
from pathlib import Path
import csv,json
import process_audit_legacy as legacy

canonical=legacy.canonical

def catalog_projection(state,max_anomalies_per_seam=32):
    out=legacy.catalog_projection(state,max_anomalies_per_seam)
    out['interpretation_schema']='fixed_source_tool_interpretation/v1'
    out['interpretation_id']=state['interpretation_id']
    out['tool_reference_policy']=deepcopy(state['tool_reference_policy'])
    out['legacy_provenance']=deepcopy(state['legacy_provenance'])
    summary=out['summary'];summary.update(tool_reference_pending=161,
        conditional_hypothesis_failure=sum(s['conditional_hypothesis_failure'] for s in state['seams'].values()),
        necessary_infeasible=0,proven_process_infeasible=0,robot_ik_unreachable_proven=0,
        reference_definition_or_alignment_pending=161,pending_optimization=161,unassessed=0,
        eligible_for_assignment=161,eligible_complete=0,process_standoff_verified=0)
    for sid,seam in state['seams'].items():
        s=out['seams'][sid]
        s.update(process_status='tool_reference_pending',tool_reference_status='unverified',
            tool_reference_pending=True,conditional_hypothesis_failure=seam['conditional_hypothesis_failure'],
            proven_process_infeasible=False,necessary_infeasible=False,current_constraints_infeasible=False,
            robot_ik_unreachable_proven=False,eligible_for_assignment=True,planning_eligible=True,
            eligible_complete=False,execution_eligible=False,actual_process_cost_s=None,
            actual_process_cost_status='unknown_until_correct_tool_mapping_and_complete_audit',
            primary_process_label='源TCP与实体喷口定义待核',unreachable_kind=None,
            certificate_refs=[],certificate_total=0,conditional_certificate_total=seam['conditional_certificate_total'])
        anomalies=[]
        for p in seam['points']:
            if not p['conditional_hypothesis_failure']:continue
            anomalies.append(dict(sample_id=p['sample_id'],source_point_id=p.get('source_point_id'),
                source_parameter=p.get('source_parameter'),xyz_m=p['source_xyz_m'],
                code='legacy_50mm_hypothesis_deviation',conditional_hypothesis=True,
                necessary_infeasible=False,proven_process_infeasible=False,
                actual_standoff_mm=None,legacy_assumed_standoff_mm=p.get('legacy_assumed_standoff_mm'),
                evidence_scope='conditional_legacy_unverified_TCP_to_outlet_and_spray_axis',
                reason='旧50mm解释下的数值诊断；不评价固定现场CAD/RAPID是否可加工。'))
        s['anomalies']=anomalies[:max_anomalies_per_seam];s['anomaly_total']=len(anomalies)
    out['formal_processing_enabled']=False
    out['formal_processing_message']='源TCP到实体喷口映射待核，尚无正确映射下的完整加工准入。'
    return out

def correct_state(old,policy,provenance):
    state=deepcopy(old)
    state['schema_version']=4
    state['interpretation_schema']='fixed_source_tool_interpretation/v1'
    state['interpretation_id']=canonical(dict(policy=policy,old_state_sha256=provenance['state']['sha256']))
    state['tool_reference_policy']=deepcopy(policy);state['legacy_provenance']=deepcopy(provenance)
    for sid,s in state['seams'].items():
        conditional=bool(s.get('current_configuration_unreachable') or s.get('certificate_total'))
        s.update(tool_reference_status='unverified',tool_reference_pending=True,
            process_standoff_status='tool_reference_pending',source_nominal_standoff_status='conditional_legacy_only',
            conditional_hypothesis_failure=conditional,proven_process_infeasible=False,
            process_standoff_verified=False,planning_eligible=True,eligible_complete=False,execution_eligible=False,
            actual_process_cost_s=None,actual_process_cost_status='unassessed_not_zero',
            current_configuration_unreachable=False,current_constraints_infeasible=False,
            robot_ik_unreachable_proven=False,reference_definition_or_alignment_pending=True,
            optimization_status='awaiting_source_tool_reference_definition',unreachable_kind=None,
            conditional_certificate_total=s.get('certificate_total',0),certificate_total=0,certificate_refs=[])
        for i,p in enumerate(s['points']):
            cert=p.pop('certificate',None)
            p['legacy_point_index']=i
            p['conditional_hypothesis_failure']=bool(cert)
            p['legacy_nominal_passed']=p.get('nominal_passed');p['nominal_passed']=None
            p['legacy_assumed_standoff_mm']=p.get('actual_standoff_mm');p['actual_standoff_mm']=None
            p['conditional_observed_failure_kinds']=p.get('observed_failure_kinds',[]);p['observed_failure_kinds']=[]
            p['proven_process_infeasible']=False;p['robot_ik_unreachable_proven']=False
            p['evidence_scope']='conditional_legacy_unverified_TCP_to_outlet_and_spray_axis'
            if cert:p['conditional_certificate']={k:cert[k] for k in ('schema','kind','source_distance_lower_bound_m','necessary_maximum_distance_m','margin_m')}
    state['groups']=dict(confirmed_bad=[],pending_optimization=list(state['active_task_ids']),unassessed=[],verified=[])
    state.update(formal_processing_enabled=False,all_active_process_verified=False,has_process_verified_subset=False,
        proven_process_infeasible_count=0,conditional_hypothesis_failure_count=158,tool_reference_pending_count=161)
    state['legacy_unreachable_boolean_semantics']='No hard infeasibility is inferred from the unverified legacy tool interpretation.'
    return state

def filter_packages(packages,state,purpose='complete_process'):
    if purpose not in ('planning_proposal','complete_process'):raise ValueError('Unknown allocation purpose')
    kept=[];rejected=[]
    for source in packages:
        ids=source['seam_ids']
        if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(state['seams']):raise ValueError('Unknown/deferred task')
        if purpose=='complete_process':
            rejected.append(dict(package_id=source['package_id'],reason='tool_reference_pending',not_process_verified_seams=ids));continue
        p=deepcopy(source);p.update(planning_eligible=True,actual_process_cost_s=None,
            process_standoff_verified=False,eligible_complete=False,reference_only_geometry_proof=True,
            allocation_purpose=purpose,route_geometry_verified=bool(source.get('verified')))
        kept.append(p)
    return dict(schema='process_filtered_allocation_input/v1',purpose=purpose,packages=kept,rejected_packages=rejected,
        retained_packages=len(kept),input_packages=len(packages),formal_processing_enabled=False)

def selection_execution_gate(state,seam_ids,common_clock_ref):
    if not seam_ids or not set(seam_ids)<=set(state['seams']):raise ValueError('Unknown task selection')
    return dict(allowed=False,seam_ids=list(seam_ids),reason='tool_reference_pending_and_no_complete_process_admission')

def export_csv(state,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    outputs={
      '胶路工艺状态.csv':(['seam_id','route_geometry_verified','process_status','tool_reference_pending','conditional_hypothesis_failure','proven_process_infeasible','robot_ik_unreachable_proven','planning_eligible','execution_eligible','actual_process_cost_s','cost_status'],
        [[sid,s['route_geometry_verified'],'tool_reference_pending',True,s['conditional_hypothesis_failure'],False,False,True,False,'','unknown_not_zero'] for sid,s in state['seams'].items()]),
      '原胶路逐采样工艺异常.csv':(['seam_id','sample_id','source_point_id','source_parameter_json','source_x_m','source_y_m','source_z_m','tool_reference_status','conditional_hypothesis_failure','legacy_assumed_standoff_mm','actual_verified_standoff_mm','proven_process_infeasible','evidence_scope','legacy_point_index'],
        [[sid,p['sample_id'],p.get('source_point_id') or '',json.dumps(p.get('source_parameter'),ensure_ascii=False),*p['source_xyz_m'],'unverified',p['conditional_hypothesis_failure'],p.get('legacy_assumed_standoff_mm'),'','false',p['evidence_scope'],p['legacy_point_index']] for sid,s in state['seams'].items() for p in s['points']]),
      '工艺审计事件.csv':(['sequence','event_domain','event_code','seam_id','outcome','sim_time_s','physical_step'],
        [[i,'interpretation_audit','TOOL_REFERENCE_PENDING',sid,'original_task_retained','',''] for i,sid in enumerate(state['active_task_ids'])])}
    qa={}
    for name,(headers,rows) in outputs.items():
        path=directory/name
        with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(headers);w.writerows(rows)
        with path.open(encoding='utf-8-sig',newline='') as f:check=list(csv.reader(f))
        if any(len(r)!=len(headers) for r in check):raise ValueError('CSV width mismatch')
        qa[name]=dict(rows=len(rows),columns=len(headers))
    return qa
