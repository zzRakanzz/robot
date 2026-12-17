"""Original-task process state, proof-aware exclusion and pure package filtering.

Route collision evidence, process quality and finite-search outcomes are distinct.
No task/point ID is rewritten and no old route is declared process-executable.
"""
from copy import deepcopy
from pathlib import Path
import argparse, csv, hashlib, json, math
from datetime import datetime, timezone
from functools import lru_cache

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUTPUT=HERE/'原RAPID工艺审计状态_20261117'
POLICY=dict(schema='original_RAPID_process_policy/v1',process_reference='source_command',
    nominal_standoff_m=.05,nominal_standoff_source='user_nominal',
    standoff_tolerance_m=.001,standoff_tolerance_source='simulation_assumption_not_measured_equipment_standard',
    source_TCP_position_tolerance_m=.0015,source_spray_axis_tolerance_deg=3.,
    continuous_source_interval_must_be_complete=True,
    minimum_car_self_clearance_m=.001,minimum_robot_pair_clearance_m=.007,
    finite_search_failure_is_global_unreachable=False,
    process_verification_required_before_GLUE_ON=True)
FAILURES={'physical_target_off_surface','jet_miss','occluded','tool_body_collision','ik_limit','entry_exit_blocked'}


def require(v,message):
    if not v:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def ref(path):
    p=Path(path).resolve();require(p.is_relative_to(ROOT) and p.is_file(),'Evidence outside workspace')
    return dict(path=p.relative_to(ROOT).as_posix(),sha256=digest(p))
def resolve(reference):
    p=(ROOT/reference['path']).resolve();require(p.is_relative_to(ROOT) and p.is_file() and digest(p)==reference['sha256'],'Evidence SHA/path mismatch')
    return p
@lru_cache(maxsize=8192)
def _checked_reference(path,sha256):
    return resolve(dict(path=path,sha256=sha256))
def check_ref(reference):return _checked_reference(reference['path'],reference['sha256'])
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def necessary_off_surface_certificate(point_record,source_distance_lower_m,scope,proof_refs):
    """If H=T+(d-50mm)a, dist(P,CAD) <= pos_tol + hit_tol is necessary."""
    threshold=POLICY['source_TCP_position_tolerance_m']+POLICY['standoff_tolerance_m']
    require(math.isfinite(source_distance_lower_m) and source_distance_lower_m>threshold,'No exclusion proof from this distance')
    require(bool(proof_refs),'A certificate requires actual evidence files')
    for proof in proof_refs:check_ref(proof)
    return dict(schema='process_necessary_geometric_exclusion/v1',proved=True,
        kind='physical_target_off_surface',seam_id=point_record['seam_id'],sample_id=point_record['sample_id'],
        source_point_id=point_record.get('source_point_id'),source_parameter=point_record.get('source_parameter'),
        current_configuration_only=True,source_distance_lower_bound_m=source_distance_lower_m,
        necessary_maximum_distance_m=threshold,margin_m=source_distance_lower_m-threshold,
        position_tolerance_m=POLICY['source_TCP_position_tolerance_m'],first_hit_tolerance_m=POLICY['standoff_tolerance_m'],
        virtual_extension_m=.05,
        equation='H = T + (d - 0.05) a; ||H - P|| <= ||T - P|| + |d - 0.05| <= 0.0015 + 0.001',
        proof_domain='All robot, rail, joint, outlet and orientation choices satisfying this same source-TCP tolerance and 50mm virtual extension in the registered CAD configuration.',
        excluded_scope=scope,proof_refs=proof_refs,
        not_a_claim_of='Global impossibility after changing workobject calibration, source targets, CAD or process tolerance.')


def build_state(geometry_result,observations=(),audit_ref=None):
    _checked_reference.cache_clear()
    source=read(ROOT/'realistic_station_20261104/source/source_station.json')
    config_path=HERE/'source_consistent_3200_config_v2.json';cfg=read(config_path)
    geometry=read(geometry_result);require(geometry.get('passed') is True,'Old geometry result not passed')
    require(geometry['configuration_sha256']==digest(config_path),'Geometry uses another configuration')
    meta=read(ROOT/'abb_planner_release/backend/cross_side_data/metadata.json')
    deferred=set(meta['deferred']);segments={s['segment_id']:s for s in source['segments']};active=set(segments)-deferred
    require(len(active)==161 and len(segments)==164,'Original task set changed')
    binding=dict(source_manifest_sha256=digest(ROOT/'realistic_station_20261104/source/source_station.json'),
        route_configuration_sha256=digest(config_path),pose_fingerprint=cfg['pose_fingerprint'],
        simulation_contract_sha256=cfg['simulation_contract_sha256'],
        rail_bounds_m=cfg['rail_bounds_m'],parks=cfg['parks'],process_policy_sha256=canonical(POLICY))
    configuration_id=canonical(binding)
    owners={sid:r for r,ids in geometry['seams_by_robot'].items() for sid in ids}
    states={}
    for sid in sorted(active):
        states[sid]=dict(seam_id=sid,source_robot_id=segments[sid]['source_robot_id'],
            original_task_retained=True,current_configuration_id=configuration_id,
            route_geometry_verified=sid in geometry['seams'],route_geometry_evidence=ref(geometry_result) if sid in geometry['seams'] else None,
            old_assigned_robot_id=owners.get(sid),process_standoff_verified=False,
            process_standoff_status='unassessed',source_nominal_standoff_status='unassessed',
            eligible_complete=False,planning_eligible=True,execution_eligible=False,
            optimization_status='not_started',unreachable_kind=None,current_configuration_unreachable=False,
            current_constraints_infeasible=False,reference_definition_or_alignment_pending=False,
            robot_ik_unreachable_proven=False,
            observed_failure_kinds=[],evidence_scope='no_process_audit_yet',
            searched_modes=[],proof_refs=[],certificate_refs=[],audited_points=0,failed_points=0,
            audit_coverage='not_audited',points=[],original_RAPID_XYZ_modified=False)
    sample_ids={sid:set() for sid in states}
    for entry in observations:
        sid=entry['seam_id'];require(sid in states,'Unknown/deferred seam in active process audit')
        current=states[sid];point=deepcopy(entry)
        require(point.get('sample_id') is not None,'Audit sample identity is required')
        require(len(point['source_xyz_m'])==3 and all(math.isfinite(x) for x in point['source_xyz_m']),'Finite original source coordinates required')
        require(point['sample_id'] not in sample_ids[sid],'Repeated audit sample identity')
        sample_ids[sid].add(point['sample_id'])
        for proof in point.get('proof_refs',[]):check_ref(proof)
        require(set(point.get('observed_failure_kinds',[]))<=FAILURES,'Unknown failure kind')
        current['points'].append(point);current['audited_points']+=1
        current['observed_failure_kinds']=sorted(set(current['observed_failure_kinds'])|set(point.get('observed_failure_kinds',[])))
        if point.get('nominal_passed') is False:current['failed_points']+=1
        current['evidence_scope']=point.get('evidence_scope','sampled_source_target')
        current['audit_coverage']='partial'
        current['source_nominal_standoff_status']='sample_failure' if current['failed_points'] else 'sample_pass_only' if all(p.get('nominal_passed') is True for p in current['points']) else 'pending_measurement'
        if not current['current_configuration_unreachable']:
            current['process_standoff_status']='pending_optimization' if current['failed_points'] else 'unassessed'
            current['optimization_status']='finite_search_failed' if point.get('finite_search_failed') else 'search_pending' if current['failed_points'] else 'not_started'
        current['searched_modes']+=point.get('searched_modes',[])
        current['proof_refs']+=point.get('proof_refs',[])
        certificate=point.get('certificate')
        if certificate is not None:
            require(certificate.get('schema')=='process_necessary_geometric_exclusion/v1' and certificate.get('proved') is True,
                'A known mathematical certificate is required, not a finite-search failure boolean')
            require(certificate['kind']=='physical_target_off_surface','No other global-in-configuration certificate verifier is registered')
            require(certificate.get('current_configuration_only') is True,'Exclusion must state configuration scope')
            require(certificate['seam_id']==sid and certificate['sample_id']==point['sample_id'],'Certificate applies to another source target')
            require(certificate.get('proof_refs'),'Certificate has no inspectable evidence')
            for proof in certificate['proof_refs']:check_ref(proof)
            # Only a concrete, independently supplied certificate may reject the whole task.
            if certificate['kind']=='physical_target_off_surface':
                require(certificate['source_distance_lower_bound_m']>POLICY['source_TCP_position_tolerance_m']+POLICY['standoff_tolerance_m'],
                    'Off-surface exclusion threshold is not proved')
            current.update(process_standoff_status='reference_definition_or_alignment_pending',
                current_configuration_unreachable=True,unreachable_kind=certificate['kind'],
                current_constraints_infeasible=True,reference_definition_or_alignment_pending=True,
                robot_ik_unreachable_proven=False,
                planning_eligible=False,eligible_complete=False,execution_eligible=False,
                optimization_status='blocked_by_geometric_certificate')
            current['certificate_refs'].append(certificate)
    groups=dict(confirmed_bad=[],pending_optimization=[],unassessed=[],verified=[])
    for sid,s in states.items():
        group='confirmed_bad' if s['current_configuration_unreachable'] else 'pending_optimization' if s['process_standoff_status']=='pending_optimization' else 'verified' if s['process_standoff_verified'] else 'unassessed'
        groups[group].append(sid)
    return dict(schema='original_RAPID_process_state/v1',schema_version=3,
        process_reference='source_command',created_utc=datetime.now(timezone.utc).isoformat(),
        current_configuration_id=configuration_id,current_configuration=binding,process_policy=POLICY,
        active_task_ids=sorted(active),deferred_source_task_ids=sorted(deferred),
        original_source_task_count=164,active_task_count=161,source_tasks_added=0,
        route_geometry_verified_count=sum(s['route_geometry_verified'] for s in states.values()),
        process_standoff_verified_count=sum(s['process_standoff_verified'] for s in states.values()),
        groups=groups,seams=states,source_audit_ref=audit_ref,
        all_active_process_verified=bool(states) and all(s['eligible_complete'] for s in states.values()),
        has_process_verified_subset=any(s['eligible_complete'] for s in states.values()),
        formal_processing_enabled=False,selected_execution_gate_required=True,
        legacy_unreachable_boolean_semantics='Current registered process constraints only; not globally physically or robot-IK unreachable.',
        old_route_geometry_is_not_process_verification=True)


def filter_packages(packages,state,purpose='complete_process'):
    require(purpose in ('complete_process','planning_proposal'),'Explicit allocation purpose required')
    kept=[];rejected=[]
    for source in packages:
        p=deepcopy(source);ids=p['seam_ids']
        require(ids and len(ids)==len(set(ids)) and set(ids)<=set(state['seams']),'Invalid original package scope')
        bad=[sid for sid in ids if state['seams'][sid]['current_configuration_unreachable']]
        not_verified=[sid for sid in ids if not state['seams'][sid]['eligible_complete']]
        allowed=not bad and (purpose=='planning_proposal' or not not_verified)
        if not allowed:
            rejected.append(dict(package_id=p['package_id'],entire_package_rejected=True,
                confirmed_bad_seams=bad,not_process_verified_seams=not_verified,
                reason='Original continuous seams are indivisible; cannot delete failed points or silently splice a certified package.',
                original_geometry_verification_retained=bool(source.get('verified'))))
            continue
        p['route_geometry_verified']=bool(p.get('verified'))
        p['process_standoff_verified']=not not_verified
        p['eligible_complete']=not not_verified
        p['allocation_purpose']=purpose
        p['current_configuration_id']=state['current_configuration_id']
        p['verified']=bool(p['route_geometry_verified'] and p['process_standoff_verified'])
        p['reference_only_geometry_proof']=not p['process_standoff_verified']
        kept.append(p)
    return dict(schema='process_filtered_allocation_input/v1',purpose=purpose,
        current_configuration_id=state['current_configuration_id'],packages=kept,rejected_packages=rejected,
        input_packages=len(packages),retained_packages=len(kept),
        formal_processing_enabled=False,selected_execution_gate_required=True,
        never_relabel_geometry_as_process_verified=True)


def selection_execution_gate(state,seam_ids,common_clock_ref):
    """Enable only a selected fully-audited subset bound to the same executed commands."""
    ids=list(seam_ids)
    require(ids and len(ids)==len(set(ids)) and set(ids)<=set(state['seams']),'Unknown or duplicated execution subset')
    missing=[sid for sid in ids if not state['seams'][sid]['eligible_complete']]
    if missing:return dict(allowed=False,seam_ids=ids,not_process_verified=missing,reason='Selected complete process trajectory evidence is absent')
    clock=read(check_ref(common_clock_ref))
    require(clock.get('passed') is True,'Joint time table did not pass')
    require(set(ids)<=set(clock['seams']),'Selected tasks are outside the verified joint time table')
    require(clock['configuration_sha256']==state['current_configuration']['route_configuration_sha256'],'Time table scene binding differs')
    for sid in ids:
        s=state['seams'][sid]
        require(s['route_geometry_verified'],'Selected task has no complete route geometry proof')
        binding=s.get('complete_process_admission')
        require(binding and binding['joint_result_sha256']==common_clock_ref['sha256'],'Process admission does not bind this actual time table')
        require(binding['commands_sha256']==clock['commands_sha256'],'Process and playback command arrays differ')
    return dict(allowed=True,seam_ids=ids,selected_task_count=len(ids),original_active_count=161,
        complete_process_coverage=f'{len(ids)}/161',common_clock_ref=common_clock_ref,
        process_reference='source_command',remaining_original_tasks_retained=True)


def ui_payload(state):
    failures=[]
    for seam in state['seams'].values():
        for point in seam['points']:
            if point.get('nominal_passed') is False:
                failures.append(dict(seam_id=seam['seam_id'],sample_id=point['sample_id'],
                    source_point_id=point.get('source_point_id'),source_parameter=point.get('source_parameter'),
                    point_m=point['source_xyz_m'],unreachable_kind=seam['unreachable_kind'],
                    current_configuration_unreachable=seam['current_configuration_unreachable']))
    return dict(schema='process_status_catalog_extension/v1',process_reference='source_command',
        current_configuration_id=state['current_configuration_id'],process_policy=state['process_policy'],
        source_geometry_unchanged=True,active_task_ids=state['active_task_ids'],
        route_geometry_verified_count=state['route_geometry_verified_count'],
        process_standoff_verified_count=state['process_standoff_verified_count'],
        process_status_by_seam=state['seams'],process_groups=state['groups'],process_exception_points=failures,
        formal_processing_enabled=state['formal_processing_enabled'],
        reference_replay=dict(allowed=True,label='原RAPID路线几何对照回放',
            GLUE_ON_allowed=False,process_trails_allowed=False,task_complete_allowed=False,
            explanation='Geometric reference playback does not certify coating standoff or mark any process task complete.'))


def catalog_projection(state,max_anomalies_per_seam=32):
    """Compact UI contract. Full original samples and evidence remain in the state file."""
    require(max_anomalies_per_seam>=1,'A positive marker budget is required')
    seams={}
    for sid,s in state['seams'].items():
        anomalies=[]
        for p in s['points']:
            if p.get('nominal_passed') is not False:continue
            kinds=p.get('observed_failure_kinds',[])
            cert=p.get('certificate')
            anomalies.append(dict(sample_id=p['sample_id'],source_point_id=p.get('source_point_id'),
                source_parameter=p.get('source_parameter'),xyz_m=p['source_xyz_m'],
                code=cert['kind'] if cert else kinds[0] if kinds else 'process_observation_failed',
                actual_standoff_mm=p.get('actual_standoff_mm'),nearest_surface_mm=p.get('nearest_surface_mm'),
                reason=p.get('reason',''),evidence_scope=p.get('evidence_scope','sampled_nominal_mode'),
                necessary_infeasible=cert is not None,proof_refs=p.get('proof_refs',[])[:1]+p.get('proof_refs',[])[-2:],
                complete_proof_refs_retained_in_state=True))
        certificates=s['certificate_refs']
        strongest=max(certificates,key=lambda c:c['source_distance_lower_bound_m']) if certificates else None
        certificate_preview=[]
        if strongest:
            certificate_preview=[{k:strongest.get(k) for k in ('schema','kind','seam_id','sample_id','source_distance_lower_bound_m','necessary_maximum_distance_m','current_configuration_only')}]
            certificate_preview[0]['proof_refs']=strongest['proof_refs'][-3:]
        seams[sid]=dict(route_geometry_verified=s['route_geometry_verified'],
            process_standoff_verified=s['process_standoff_verified'],process_status=s['process_standoff_status'],
            eligible_for_assignment=s['planning_eligible'],eligible_complete=s['eligible_complete'],
            execution_eligible=s['execution_eligible'],optimization_status=s['optimization_status'],
            unreachable_kind=s['unreachable_kind'],evidence_scope=s['evidence_scope'],
            finite_failed=s['optimization_status']=='finite_search_failed',
            necessary_infeasible=s['current_configuration_unreachable'],
            current_constraints_infeasible=s.get('current_constraints_infeasible',s['current_configuration_unreachable']),
            reference_definition_or_alignment_pending=s.get('reference_definition_or_alignment_pending',s['current_configuration_unreachable']),
            robot_ik_unreachable_proven=False,
            primary_process_label='工艺基准或当前约束不满足' if s['current_configuration_unreachable'] else '工艺待优化或待验证',
            point_counts=dict(audited=s['audited_points'],failed=s['failed_points'],
                source_nodes_not_deleted=True),
            anomalies=anomalies[:max_anomalies_per_seam],anomaly_total=len(anomalies),
            marker_limit=max_anomalies_per_seam,full_point_list_retained=True,
            searched_modes=s['searched_modes'],certificate_refs=certificate_preview,
            certificate_total=s.get('certificate_total',len(certificates)),all_certificates_retained_in_state=True)
    return dict(schema='process_audit_catalog/v1',process_reference='source_command',
        current_configuration_id=state['current_configuration_id'],source_refs=state['current_configuration'],
        audit_ref=state['source_audit_ref'],tolerance_assumptions=state['process_policy'],
        source_geometry_unchanged=True,summary=dict(original_active_tasks=161,
            route_geometry_verified=state['route_geometry_verified_count'],
            process_standoff_verified=state['process_standoff_verified_count'],
            necessary_infeasible=len(state['groups']['confirmed_bad']),
            pending_optimization=len(state['groups']['pending_optimization']),
            unassessed=len(state['groups']['unassessed']),
            eligible_for_assignment=sum(s['planning_eligible'] for s in state['seams'].values()),
            eligible_complete=sum(s['eligible_complete'] for s in state['seams'].values()),
            robot_ik_unreachable_proven=0,
            reference_definition_or_alignment_pending=len(state['groups']['confirmed_bad'])),
        seams=seams,formal_processing_enabled=state['formal_processing_enabled'],
        sampling_scope=state.get('sampling_scope',dict(sampling='partial_independent_samples',all_original_nodes_complete=False,dense_5mm_sampling_complete=False,assigned_trajectory_process_audit_complete=False)),
        reference_replay=ui_payload(state)['reference_replay'])


def export_csv(state,directory):
    directory.mkdir(parents=True,exist_ok=True)
    headers=['schema_version','current_configuration_id','seam_id','source_robot_id','old_assigned_robot_id',
        'route_geometry_verified','process_standoff_verified','process_standoff_status','eligible_complete',
        'planning_eligible','execution_eligible','optimization_status','unreachable_kind','current_configuration_unreachable',
        'evidence_scope','audit_coverage','audited_points','failed_points','searched_modes_count','nominal_standoff_mm',
        'standoff_tolerance_mm','tolerance_source','source_position_tolerance_mm','source_axis_tolerance_deg']
    rows=[]
    for s in state['seams'].values():
        values=dict(s,schema_version=3,searched_modes_count=len(s['searched_modes']),nominal_standoff_mm=50.,standoff_tolerance_mm=1.,
            tolerance_source=POLICY['standoff_tolerance_source'],source_position_tolerance_mm=1.5,source_axis_tolerance_deg=3.)
        rows.append([values.get(k,state.get(k,'')) if values.get(k,state.get(k,'')) is not None else '' for k in headers])
    p=directory/'胶路工艺状态.csv'
    with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    event_headers=['sequence','event_domain','audit_time_utc','sim_time_s','physical_step','event_code','seam_id','sample_id','source_point_id','outcome','reason']
    events=[];timestamp=state['created_utc']
    def event(code,sid='',sample='',point='',outcome='',reason=''):
        events.append([len(events),'audit',timestamp,'','',code,sid,sample,point,outcome,reason])
    event('PROCESS_AUDIT_STATE_BUILT',outcome='snapshot')
    for s in state['seams'].values():
        for point in s['points']:
            outcome='failed' if point.get('nominal_passed') is False else 'sample_pass' if point.get('nominal_passed') is True else 'pending_measurement'
            event('PROCESS_POINT_FAIL' if outcome=='failed' else 'PROCESS_POINT_SAMPLE_PASS' if outcome=='sample_pass' else 'PROCESS_POINT_PENDING',s['seam_id'],point['sample_id'],point.get('source_point_id') or '',outcome,','.join(point.get('observed_failure_kinds',[])))
        if s['current_configuration_unreachable']:
            event('PROCESS_CONSTRAINT_CERTIFIED_INFEASIBLE',s['seam_id'],outcome='current_configuration_only',reason=s['unreachable_kind'])
            event('ALLOCATION_TASK_EXCLUDED',s['seam_id'],outcome='complete_continuous_seam',reason=s['unreachable_kind'])
    with (directory/'工艺审计事件.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(event_headers);w.writerows(events)
    point_headers=['schema_version','current_configuration_id','seam_id','sample_id','source_point_id',
        'source_segment_index','source_segment_u','source_x_m','source_y_m','source_z_m',
        'nominal_passed','actual_standoff_mm','nearest_surface_mm','unreachable_kind','necessary_infeasible',
        'evidence_scope','reason','proof_refs_json','certificate_json']
    point_rows=[]
    for s in state['seams'].values():
        for pt in s['points']:
            xyz=pt['source_xyz_m'];sp=pt.get('source_parameter') or {};certificate=pt.get('certificate')
            point_rows.append([3,state['current_configuration_id'],s['seam_id'],pt['sample_id'],pt.get('source_point_id') or '',
                sp.get('segment_index',''),sp.get('u',''),*xyz,pt.get('nominal_passed',''),
                pt.get('actual_standoff_mm',''),pt.get('nearest_surface_mm',''),
                certificate['kind'] if certificate else '',bool(certificate),pt.get('evidence_scope',''),pt.get('reason',''),
                json.dumps(pt.get('proof_refs',[]),ensure_ascii=False),json.dumps(certificate,ensure_ascii=False)])
    point_path=directory/'原胶路逐采样工艺异常.csv'
    with point_path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(point_headers);w.writerows(point_rows)
    for path,width in [(p,len(headers)),(directory/'工艺审计事件.csv',len(event_headers)),(point_path,len(point_headers))]:
        with path.open(encoding='utf-8-sig',newline='') as f:data=list(csv.reader(f))
        require(all(len(r)==width for r in data),'CSV row width changed')
    return dict(seam_columns=len(headers),seam_rows=len(rows),event_columns=len(event_headers),event_rows=len(events),
        point_columns=len(point_headers),point_rows=len(point_rows),
        event_time_semantics='One real audit snapshot time with monotonic sequence. No simulated motion/physical step or gun IO invented.')


def known_two_point_observations():
    """Two finished independent all-triangle audits. Does not imply full task-set coverage."""
    folder=HERE/'R11_R21显示错位_独立坐标诊断_20261117'
    nearest_path=folder/'R11_R21源线_FK_原始车身三角面最近距离.json'
    ray_path=folder/'R11_R21实际喷射轴_首个车身三角交点.json'
    raw_path=folder/'原RAPID原文与显示胶线坐标复读.json'
    nearest=read(nearest_path);ray=read(ray_path)
    require(nearest['passed'] and set(nearest['all_source_triangles_scanned'])=={'frame','chassis','doors'},'Incomplete triangle domain')
    proofs=[ref(nearest_path),ref(ray_path),ref(raw_path),ref(HERE/'audit_source_tcp_car_surface.py')]+nearest['source_mesh_inputs']
    rays={(r['robot_id'],r['seam_id']):r for r in ray['rays'] if r['display']=='native_and_fixed'}
    rows=[]
    for i,r in enumerate(nearest['rows']):
        sp=r['source_line_nearest_to_native_TCP'];distance=r['surface_queries']['source_line_nearest']['unsigned_distance_m']
        p=dict(seam_id=r['seam_id'],sample_id=f'independent_t154.58068385672624_{r["robot_id"]}',
            source_point_id=None,source_parameter=dict(segment_index=sp['segment'],u=sp['ratio']),
            source_xyz_m=sp['point_m'],nominal_passed=False,
            nearest_surface_mm=distance*1000,actual_standoff_mm=rays[(r['robot_id'],r['seam_id'])]['first_source_triangle_hit_mm'],
            observed_failure_kinds=['physical_target_off_surface'],
            evidence_scope='finished_independent_nearest_query_all_original_CAD_triangles_at_one_original_source_curve_sample',
            proof_refs=proofs,reason='Source point to all registered CAD triangles exceeds the 2.5 mm necessary bound; no RAPID point or frame was changed.',
            numerical_distance_guard_m=1e-6)
        p['certificate']=necessary_off_surface_certificate(p,max(0.,distance-1e-6),p['evidence_scope'],proofs)
        rows.append(p)
    return rows


def consume_point_audit(points_path):
    """Validate and normalize finished external point measurements; no guessed route passes."""
    doc=read(points_path)
    require(doc.get('schema')=='original_rapid_process_point_audit/v1','Unknown external point-audit schema')
    require(doc.get('process_reference')=='source_command','Derived targets cannot enter the original-task audit')
    policy_ref=doc['audit_policy'];policy=read(check_ref(policy_ref))
    require(policy['nominal_standoff_m']==.05 and policy['standoff_tolerance_m']==.001 and policy['tcp_position_tolerance_m']==.0015,
        'This state instance uses the registered main process policy, not a sensitivity assumption')
    world=doc['world_geometry'];world_refs=[]
    if 'path' in world:
        world_refs=[world];world=read(check_ref(world))
    require(world.get('mode',world.get('door_mode'))=='closed','Another door configuration cannot be merged')
    require(world['world_from_vehicle_npz']==[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],'External audit uses another CAD transform')
    require(world.get('door_group_transforms_applied',world.get('door_group_or_hinge_transforms_applied')) is False,'External audit and source CAD geometry differ')
    meshes=doc.get('geometry_inputs') or [dict(path=f'assets/car_welding/source_processed/{name}.npz',sha256=digest(ROOT/f'assets/car_welding/source_processed/{name}.npz')) for name in ('frame','chassis','doors')]
    require({p['path'] for p in meshes}=={f'assets/car_welding/source_processed/{name}.npz' for name in ('frame','chassis','doors')},'Complete source CAD domain required')
    proofs=[ref(points_path),policy_ref]+doc.get('inputs',[])+world.get('source_refs',world.get('loader_code_refs',[]))+meshes+world_refs+doc.get('geometry_index_refs',[])+doc.get('audit_code_refs',[])
    for key in ('source_manifest','configuration'):
        if key in doc:proofs.append(doc[key])
    for p in proofs:check_ref(p)
    source=read(ROOT/'realistic_station_20261104/source/source_station.json');segments={s['segment_id']:s for s in source['segments']}
    rows=[]
    for r in doc['points']:
        sid=r['seam_id'];require(sid in segments,'Unknown source seam')
        require(r.get('audit_policy_sha256')==policy_ref['sha256'],'Per-point process policy SHA differs')
        xyz=r['source_xyz_m'];nodes=segments[sid]['nodes'];sp=r.get('source_parameter')
        original_index=r.get('source_node_index')
        if original_index is not None:
            node=nodes[original_index];require(max(abs(a-b) for a,b in zip(xyz,node['xyz_m']))<=1e-9,'Original RAPID point moved')
            point_id=node['target_name']
            sp=dict(sp or {});sp.update(segment_index=min(original_index,len(nodes)-2),u=0. if original_index<len(nodes)-1 else 1.)
        else:
            require(sp is not None,'Interior samples must preserve original segment and parameter')
            n=sp['segment_index'];u=sp['u'];require(0<=n<len(nodes)-1 and 0<=u<=1,'Invalid original source parameter')
            expect=[(1-u)*a+u*b for a,b in zip(nodes[n]['xyz_m'],nodes[n+1]['xyz_m'])]
            require(max(abs(a-b) for a,b in zip(xyz,expect))<=1e-8,'Interior source point left the original RAPID polyline')
            point_id=None
        lower=r.get('nearest_surface_distance_lower_bound_m')
        necessary=lower is not None and lower>.0025
        if necessary:
            require(r['distance_semantics']=='global_nearest_over_all_current_world_frame_chassis_closed_doors_NPZ_triangles','Nearest-vertex or local face distance cannot prove exclusion')
            witness=r['nearest_surface_witness'];expected={mesh['path']:mesh['sha256'] for mesh in meshes}
            require(expected.get(witness['path'])==witness['sha256'],'Nearest-face witness comes from another CAD')
            require(math.isfinite(lower) and 0<=lower<=r['nearest_surface_distance_m'],'Invalid global distance lower bound')
        hit=r.get('actual_first_hit_distance_m');nominal=None;failure_kinds=[]
        if necessary:nominal=False;failure_kinds=['physical_target_off_surface']
        elif isinstance(hit,(int,float)) and math.isfinite(hit):
            nominal=abs(hit-.05)<=.001
            if not nominal:failure_kinds=['occluded' if hit<.049 else 'jet_miss']
        elif r.get('ray_status') in ('miss','no_hit_in_search_interval') or r.get('first_hit_status')=='no_hit_in_valid_standoff_interval':
            nominal=False;failure_kinds=['jet_miss']
        point=dict(seam_id=sid,sample_id=r['sample_id'],source_point_id=point_id,source_parameter=sp,
            source_xyz_m=xyz,nominal_passed=nominal,actual_standoff_mm=None if hit is None else hit*1000,
            nearest_surface_mm=None if r.get('nearest_surface_distance_m') is None else r['nearest_surface_distance_m']*1000,
            observed_failure_kinds=failure_kinds,evidence_scope='original_RAPID_source_target_in_registered_closed_CAD_configuration',
            proof_refs=proofs,reason=r.get('reason',''),raw_audit_sample=r,
            sampling_scope=doc.get('sampling',doc.get('batch_kind','partial')),
            first_hit_status=r.get('first_hit_status',r.get('ray_status')),
            global_first_hit_proven=r.get('global_first_hit_proven',False),
            robot_IK_global_unreachable_proven=False)
        if necessary:point['certificate']=necessary_off_surface_certificate(point,lower,point['evidence_scope'],proofs)
        rows.append(point)
    return rows


def consume_audit_batch(summary_path):
    summary=read(summary_path)
    require(summary.get('schema')=='original_rapid_process_audit_summary/v1' and summary.get('complete') is True,'Batch not sealed complete')
    require(summary.get('whole_161_audit_complete') is True and summary['audited_seams']==161,'Partial batch is not a full original-task snapshot')
    observations=[];ids=[]
    for row in summary['rows']:
        path=check_ref(row['points_file']);doc=read(path)
        require(row['complete'] and doc.get('complete') and doc['seam_id']==row['seam_id'],'Per-task audit did not close')
        require(doc['sampling']==summary['sampling'] and len(doc['points'])==row['points'],'Sampling or count mismatch')
        if summary['sampling']=='raw':
            require(doc['all_original_nodes_complete'] is True and len(doc['points'])==len(doc['source_segment']['nodes']),'Raw-node scope incomplete')
            require({p['source_node_index'] for p in doc['points']}==set(range(len(doc['source_segment']['nodes']))),'Missing or duplicated original nodes')
        observations+=consume_point_audit(path);ids.append(row['seam_id'])
    require(len(ids)==len(set(ids))==161 and len(observations)==summary['points'],'Batch total mismatch')
    return observations,summary


def attach_sampling_receipt(state,summary,summary_ref):
    require({r['seam_id'] for r in summary['rows']}==set(state['active_task_ids']),'Batch original task IDs differ')
    raw=summary['sampling']=='raw'
    state['sampling_scope']=dict(sampling=summary['sampling'],all_161_tasks_sampled=True,
        audited_points=summary['points'],all_original_nodes_complete=True,
        dense_5mm_sampling_complete=not raw,assigned_trajectory_process_audit_complete=False,
        three_shift_process_audit_complete=False,controller_zone_blending_reconstructed=False,
        source_receipt=summary_ref,
        explanation='All original nodes sampled is not full continuous-curve or actual assigned-command process acceptance.')
    for s in state['seams'].values():
        s['sampling_scope']=summary['sampling'];s['audit_coverage']='all_original_nodes_only' if raw else 'original_curve_5mm_samples_only'
        if not s['current_constraints_infeasible']:
            s['process_standoff_status']='pending_optimization' if s['failed_points'] else 'pending_trajectory_process_verification'
    state['groups']['unassessed']=[]
    state['groups']['pending_optimization']=[sid for sid,s in state['seams'].items() if not s['current_constraints_infeasible'] and not s['process_standoff_verified']]
    return state


def apply_independent_distance_QA(observations,summary_path,batch_summary_path):
    """Replace certificate lower bounds with independently recomputed full-domain bounds."""
    qa=read(summary_path);batch_name=Path(batch_summary_path).parent.name
    require(qa.get('schema')=='original_rapid_robust_nearest_QA_summary/v1' and qa.get('complete') is True,'Independent numerical QA is not sealed')
    require(qa.get('all_source_triangles_retained') is True,'Independent check dropped original triangles')
    run=next((r for r in qa['input_runs'] if r['run']['sha256']==digest(batch_summary_path)),None)
    require(run is not None and run['necessary_classification_flips']==0,'Independent QA does not bind this exact batch or changed its failure classification')
    check_ref(run['run']);check_ref(qa['independent_code'])
    lookup={}
    for sid in sorted({p['seam_id'] for p in observations}):
        task_file=Path(summary_path).parent/f'{batch_name}__{sid}.json';task=read(task_file)
        require(task['schema']=='original_rapid_robust_nearest_crosscheck/v1','Unknown independent point proof')
        check_ref(task['task']);check_ref(task['independent_code'])
        for point in task['points']:
            key=(sid,point['sample_id']);require(key not in lookup,'Repeated independent source sample')
            lookup[key]=(point,ref(task_file))
    require(len(lookup)==len(observations)==run['points'],'Independent QA coverage differs')
    for p in observations:
        check,point_ref=lookup[(p['seam_id'],p['sample_id'])]
        require(max(abs(a-b) for a,b in zip(p['source_xyz_m'],check['source_xyz_m']))<=1e-12,'Independent proof uses a different source target')
        lower=check['independent_global_lower_bound_m'];require(math.isfinite(lower) and lower>=0,'Independent lower bound invalid')
        p['independent_nearest']=check
        p['nearest_surface_mm']=check['independent_retained_distance_m']*1000
        p['nearest_distance_is_global_exact']=check['independent_global_exact']
        p['proof_refs']=list(p['proof_refs'])+[ref(summary_path),qa['independent_code'],point_ref]
        old_cert=p.pop('certificate',None)
        new_failure=lower>.0025
        require(new_failure==check['independent_necessary_failure'] and new_failure==bool(old_cert),'Necessary-condition status changed during projection')
        if new_failure:
            p['certificate']=necessary_off_surface_certificate(p,lower,p['evidence_scope'],p['proof_refs'])
            p['certificate']['distance_authority']='independent_longdouble_triangle_interior_and_closed_edge_full_domain_crosscheck'
            p['certificate']['superseded_original_lower_bound_m']=old_cert['source_distance_lower_bound_m']
        p['numerical_distance_guard_m']=qa['numerical_guard_m']
    return observations


def tolerance_sensitivity(observations):
    rows=[]
    for tolerance_mm in (1.,3.,5.,10.):
        cutoff=.0015+tolerance_mm/1000
        bad={o['seam_id'] for o in observations if o.get('certificate',{}).get('source_distance_lower_bound_m',0)>cutoff}
        rows.append(dict(standoff_tolerance_mm=tolerance_mm,assumption_source='simulation_assumption_not_measured_equipment_standard',
            source_position_tolerance_mm=1.5,necessary_surface_distance_bound_mm=cutoff*1000,
            certified_infeasible_in_observed_samples=len(bad),seam_ids=sorted(bad),
            observed_seam_count=len({o['seam_id'] for o in observations}),
            not_proof_of_other_seams_reachable=True))
    return dict(schema='process_tolerance_sensitivity/v1',process_reference='source_command',
        policy='Main screening remains 50mm +/-1mm; other thresholds are sensitivity assumptions only.',rows=rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--geometry-result',type=Path,default=HERE/'全部160波次_双组四枪对齐_独立复核/候选_000/result.json')
    parser.add_argument('--normalized-observations',type=Path);parser.add_argument('--point-audit',type=Path,action='append',default=[])
    parser.add_argument('--audit-batch',type=Path)
    parser.add_argument('--independent-distance-QA',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT/'两点已审_全量待接入')
    args=parser.parse_args()
    observations=read(args.normalized_observations) if args.normalized_observations else [] if args.audit_batch else known_two_point_observations()
    if isinstance(observations,dict):observations=observations['observations']
    for point_audit in args.point_audit:observations+=consume_point_audit(point_audit)
    batch_summary=None
    if args.audit_batch:
        extra,batch_summary=consume_audit_batch(args.audit_batch);observations+=extra
    if args.independent_distance_QA:
        require(args.audit_batch is not None,'Independent QA requires an exact source batch')
        observations=apply_independent_distance_QA(observations,args.independent_distance_QA,args.audit_batch)
    audit_refs=[ref(p) for p in args.point_audit]
    if args.normalized_observations:audit_refs.append(ref(args.normalized_observations))
    elif not args.audit_batch:audit_refs.append(ref(HERE/'R11_R21显示错位_独立坐标诊断_20261117/R11_R21源线_FK_原始车身三角面最近距离.json'))
    if args.audit_batch:audit_refs.append(ref(args.audit_batch))
    state=build_state(args.geometry_result,observations,audit_refs)
    if batch_summary:attach_sampling_receipt(state,batch_summary,ref(args.audit_batch))
    if args.independent_distance_QA:
        state['independent_distance_QA_ref']=ref(args.independent_distance_QA)
        state['sampling_scope']['independent_all_required_points_distance_QA_complete']=True
    save(args.output/'state.json',state);save(args.output/'catalog_process_audit.json',catalog_projection(state))
    save(args.output/'tolerance_sensitivity.json',tolerance_sensitivity(observations));qa=export_csv(state,args.output)
    save(args.output/'schema_and_QA.json',dict(module=ref(__file__),counts=catalog_projection(state)['summary'],csv=qa,
        original_IDs_retained=True,source_coordinates_not_rewritten=True,full_assigned_trajectory_process_audit_finished=False,
        sampling_scope=state.get('sampling_scope'),
        current_scope='All161 original nodes only, not full dense curve or assigned trajectory acceptance.' if args.audit_batch and batch_summary['sampling']=='raw' else 'Source sample observations only, not assigned trajectory acceptance.'))
    print(json.dumps(dict(output=str(args.output),counts=catalog_projection(state)['summary'],csv=qa),ensure_ascii=False))


if __name__=='__main__':main()
