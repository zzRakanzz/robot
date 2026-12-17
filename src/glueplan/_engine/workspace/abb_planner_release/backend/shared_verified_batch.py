"""Read-only admission of externally pinned, actually verified common clocks.

No planner, geometry query or source modification occurs here.  A sampled
certificate licenses simulation only, never a real controller or process.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from source_contract import input_backend
from uuid import uuid4

ROBOTS=('R11','R12','R21','R22')
DEFERRED=('G_R12_007','G_R12_008','G_R22_019')
DOMAIN='virtual_tcp_route_simulation'
INDEX_SHA256='1858aca24baf7867b1986d3a934a200cc73285733298f262cdbdab4ecb6ef8d3'

def digest(path):
    with Path(path).open('rb') as f:
        import hashlib
        return hashlib.file_digest(f,'sha256').hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')

def fingerprint(value): return sha256(canonical(value)).hexdigest()
def require(ok,message):
    if not ok: raise ValueError('已验共轨批次未准入：'+message)
def finite(v): return type(v) in (int,float) and isfinite(v)
def read(path): return json.loads(Path(path).read_text('utf-8-sig'))

def local_file(folder,record):
    p=(folder/record['file']).resolve()
    require(p.is_relative_to(folder.resolve()) and p.is_file(),'文件必须位于独立批次目录')
    require(digest(p)==record['sha256'],'文件摘要不匹配：'+record['file'])
    return p

def validate_batch(folder,manifest,scenario):
    """Validate a pinned packet, including single-arm and six-pair evidence."""
    require(manifest.get('schema')=='verified_shared_common_clock_package/v1','未知批次格式')
    require(manifest.get('profile_id')==scenario.profile.profile_id,'共轨起点或范围已改变')
    require(manifest.get('source_profile_id')==scenario.source_profile.profile_id,'源坐标关系已改变')
    require(manifest.get('active_task_total')==161 and manifest.get('deferred_count')==3,'活动任务范围已改变')
    docs={role:read(local_file(folder,record)) for role,record in manifest['files'].items()}
    required={'profile','clock','owner_map','single_admission','single_result','single_registration',
        'single_commands','single_archive_manifest','admission_audit','admission_registry',
        'pair_result','pair_audit','master_trial','clock_audit'}
    require(required<=set(docs),'缺少完整证据文件')
    require(docs['profile']==scenario.profile.to_dict(),'场景资料不匹配')
    clock=docs['clock']; unsigned=dict(clock); checksum=unsigned.pop('clock_sha256',None)
    require(checksum==fingerprint(unsigned)==manifest['clock_sha256'],'共同时间表语义摘要不匹配')
    for key in ('profile_id','assignment_id','command_clock_sha256'):
        require(clock.get(key)==manifest.get(key),'共同时间表身份不匹配：'+key)
    require(clock.get('schema')=='shared_route_master_common_clock/v1' and
        clock.get('all_original_boundaries_included') is True and clock.get('terminal_holds_included') is True,
        '共同时间表缺少原节点或终态保持')
    require(clock['rail_check']['kinematic_shared_rail_constraints_passed'] is True,'共轨占用约束未通过')
    require(finite(clock['Cmax_s']) and clock['Cmax_s']>0,'时间表时长无效')
    owners=docs['owner_map']; trial=docs['master_trial']; audit=docs['clock_audit']
    require(owners['profile_id']==manifest['profile_id'] and owners['assignment_id']==manifest['assignment_id']
        and owners['clock_sha256']==checksum and owners['clock_file_sha256']==manifest['files']['clock']['sha256']
        and owners['all_selected_owners_matched'] is True and owners['no_owner_string_parsing'] is True,'任务归属没有显式证据')
    selected=set(trial['selected_mode_ids'])|set(trial['selected_connection_ids'])
    require(set(owners['owners'])==set(owners['task_by_owner'])==selected,'选择项与归属映射不一致')
    require(audit['passed'] is True and audit['all_original_phase_events_bit_exact'] is True
        and audit['all_four_initials_bit_exact_to_actual_observations'] is True and audit['shared_rail_check_passed'] is True
        and audit['clock_file_sha256']==manifest['files']['clock']['sha256'] and audit['clock_semantic_sha256']==checksum,
        '原时钟独立核对未通过')
    admission=docs['single_admission']; single=docs['single_result']; reg=docs['single_registration']
    require(single.get('accepted') is True and single.get('candidate_complete_passed') is True
        and single.get('local_cycle_geometry_verified') is True and single.get('initial_cycle_accepted') is True,
        '单臂完整往返尚未通过')
    require(reg['profile']['profile_id']==manifest['profile_id'] and reg['source573']==manifest['source_manifest_sha256']
        and reg['thresholds_m']==dict(body=.001,self=.001,pair=.007),'单臂源资料或阈值改变')
    require(admission['source_manifest_sha256']==manifest['source_manifest_sha256'] and
        admission['profile']['profile_id']==manifest['profile_id'] and admission['task_id']==single['task_id']==reg['task_id'],
        '单臂证据任务或场景不匹配')
    require(admission['archive_manifest_sha256']==manifest['files']['single_archive_manifest']['sha256']
        and owners['source_admission_sha256']==manifest['files']['single_admission']['sha256'], '完整原档或准入封印不匹配')
    require(docs['admission_audit']['passed'] is True and docs['admission_audit']['registry']['sha256']==
        manifest['files']['admission_registry']['sha256'],'独立完整路线准入审核缺失')
    entry=docs['admission_registry']['entries'].get(admission['archive_manifest_sha256'])
    require(entry is not None and entry['task_id']==reg['task_id'] and
        entry['admission_sha256']==manifest['files']['single_admission']['sha256'],'准入审核登记未包含该完整路线')
    archived={r['path']:r['sha256'] for r in docs['single_archive_manifest']['files']}
    for role,name in (('single_result','result.json'),('single_registration','registration.json'),
                      ('single_commands','candidate_complete_commands.json')):
        require(archived[name]==manifest['files'][role]['sha256']==admission['full_import_provenance']['input_artifact_sha256'][name],
            '原始完整周期成员未绑定：'+name)
    # Actual admission records preserve three phase proofs, not a process-only success.
    segments=admission['segments']
    require(set(segments)=={'approach','process','exit'},'缺少完整进场、加工、退出')
    admitted_owners=set()
    joined_q=[];joined_t=[];phase_offset=0.
    for phase in ('approach','process','exit'):
        item=segments[phase]
        receipt=item['receipt_metadata']; owner=receipt['owner_id']; admitted_owners.add(owner)
        commands=item['commands'];command_sha=fingerprint(commands)
        require(command_sha==item['command_sha256']==receipt['command_sha256'],'原阶段指令摘要不符')
        require(receipt['status']=='passed' and receipt['single_arm_body_self_verified'] is True
            and receipt['body_offset_cases']==3 and receipt['profile_id']==manifest['profile_id']
            and receipt['source_manifest_sha256']==manifest['source_manifest_sha256']
            and receipt['scene_scope_sha256']==manifest['physical_scene_scope_sha256']
            and receipt['source_verifier_sha256']==manifest['single_verifier_sha256'], '完整阶段净距证据缺失')
        require(owners['owners'][owner]['robot_id']==reg['robot_id']
            and owners['owners'][owner]['task_id']==reg['task_id']
            and owners['owners'][owner]['command_phase']==phase,'阶段归属不匹配')
        start=0 if not joined_q else 1
        joined_q.extend(commands['q7'][start:])
        joined_t.extend(phase_offset+t for t in commands['time_s'][start:])
        phase_offset+=commands['time_s'][-1]
    require(joined_q==docs['single_commands']['q7'] and joined_t==docs['single_commands']['time_s'],
        '整段进场、加工、退出与原完整指令时钟不一致')
    require(set(o for o,x in owners['owners'].items() if x['task_id'] is not None)==admitted_owners,
        '批次存在未准入的任务路线')
    require(owners['task_ids']==manifest['task_ids']==[reg['task_id']],'任务集合不匹配')
    pair=docs['pair_result']; pa=docs['pair_audit']; rows=clock['rows']
    require(len(rows)>=2 and len(rows)==audit['clock_rows']==pa['input_samples'],'时间表采样数量不一致')
    for p in (pair,pa):
        require(p['profile_id']==manifest['profile_id'] and p['assignment_id']==manifest['assignment_id']
            and p['clock_sha256']==checksum,'六对核验属于其他时间表')
    require(pair.get('accepted') is True and pair.get('joint_verified') is True and pair['status']=='sampled_pass'
        and pair['all_six_pairs_at_all_samples'] is True and pair['threshold_m']==.007
        and pair['source_CAD'] is True and pair['failures']==[] and pair['within_wall_budget'] is True
        and pair['terminal_error'] is None and set(pair['terminal_audits'])=={
            'trace_close','pair_source_final_binding','pair_source_diagnostics','packet_unchanged','source_unchanged','worker_lock_release'}
        and all(isinstance(x,dict) and x.get('passed') is True for x in pair['terminal_audits'].values()),
        '全部六对净距复核未通过')
    require(pa['passed'] is True and pa['joint_pair_samples_verified'] is True and pa['source_final_audit_passed'] is True
        and pa['late_queries']==0 and pa['source_manifest_sha256']==manifest['source_manifest_sha256']
        and pa['original_evidence_sha256']['result.json']==manifest['files']['pair_result']['sha256']
        and pa['original_evidence_sha256']['pair_verification.json']==pair['full_report_file_sha256'],
        '六对独立审核或源文件终态不符')
    require(pair['checked_pairs']==pair['expected_pairs']==pa['checked_pairs']==6*len(rows)
        and pa['pair_counts']=={a+':'+b:len(rows) for a,b in combinations(ROBOTS,2)},'六对覆盖不完整')
    seen=set(); active=set(); previous=None; tools=scenario.profile.to_dict()['robots']
    for row in rows:
        require(finite(row['time_s']) and (previous is None or 0<row['time_s']-previous['time_s']<=.025+1e-12),'共同时间不连续')
        require(set(row['robots'])==set(ROBOTS),'缺少保持或活动机械臂')
        for rid,state in row['robots'].items():
            q=state['q7']; owner=state['owner_id']; mapping=owners['owners'].get(owner)
            require(type(q) is list and len(q)==7 and all(finite(v) for v in q) and type(state['glue_on']) is bool,'七轴/枪状态无效')
            terminal_hold=(row['time_s']==clock['Cmax_s'] and state['phase']=='hold' and not state['glue_on']
                and mapping is not None and mapping['command_phase']=='exit'
                and q==list(scenario.profile.initial_q7(rid)))
            require(mapping is not None and mapping['robot_id']==rid and
                (mapping['command_phase']==state['phase'] or terminal_hold), '时钟阶段归属不匹配')
            require(state['tool_symbol']==tools[rid]['source_initial_tool_symbol'],'工具状态改变')
            require(not state['glue_on'] or state['phase']=='process','非加工阶段不得开胶')
            require((mapping['task_id'] is None)==(state['phase']=='hold') or terminal_hold,'空保持不得分配伪任务')
            if mapping['task_id'] is not None: seen.add(mapping['task_id']); active.add(rid)
            if previous:
                old=previous['robots'][rid]['q7']
                require(abs(q[0]-old[0])<=.004+1e-12 and max(abs(a-b) for a,b in zip(q[1:],old[1:]))<=.01+1e-12,'原核验空间间隔改变')
        previous=row
    require(rows[0]['time_s']==0 and rows[-1]['time_s']==clock['Cmax_s'],'时轴端点不符')
    require(seen==set(manifest['task_ids']) and sorted(active)==manifest['active_robot_ids']==pa['active_robots'],'实际活动任务不符')
    for rid in ROBOTS:
        initial=list(scenario.profile.initial_q7(rid))
        require(rows[0]['robots'][rid]['q7']==rows[-1]['robots'][rid]['q7']==initial,'未从当前共轨初态完整返回')
        require(not rows[0]['robots'][rid]['glue_on'] and not rows[-1]['robots'][rid]['glue_on'],'首尾必须关胶')
    require(scenario.profile.check_trajectories({rid:dict(q7=[r['robots'][rid]['q7'] for r in rows],
        time_s=[r['time_s'] for r in rows]) for rid in ROBOTS},require_initial=True)['kinematic_shared_rail_constraints_passed'],
        '共轨端点、滑座间距或顺序改变')
    return docs

class VerifiedBatchStore:
    def __init__(self,scenario,root=None,*,expected_index_sha256=INDEX_SHA256):
        self.scenario=scenario; self.root=Path(root) if root else (input_backend()/'shared_verified_batches')
        self.index_pin=expected_index_sha256

    def load(self,batch_id):
        index_path=self.root/'index.json'
        require(digest(index_path)==self.index_pin,'批次索引未获外部登记')
        index=read(index_path); record=next((r for r in index['batches'] if r['batch_id']==batch_id),None)
        require(record is not None,'没有该已核验批次')
        path=local_file(self.root,record); manifest=read(path)
        require(fingerprint(manifest)==batch_id,'批次编号不符')
        return manifest,validate_batch(path.parent,manifest,self.scenario)

    def catalog(self):
        require(digest(self.root/'index.json')==self.index_pin,'批次索引未获外部登记')
        out=[]
        for record in read(self.root/'index.json')['batches']:
            manifest,docs=self.load(record['batch_id'])
            out.append(self.summary(record['batch_id'],manifest,docs))
        return out

    def summary(self,batch_id,manifest,docs):
        clock=docs['clock']; sid=self.scenario.scenario_id
        # Existing desktop IDs are 128-bit display handles; original research IDs remain separate.
        run=fingerprint(dict(batch=batch_id,scenario=sid,purpose='playback'))[:32]
        allocation=fingerprint(dict(batch=batch_id,scenario=sid,purpose='assignment'))[:32]
        assignments=[dict(seam_id=t,robot_id=next(v['robot_id'] for v in docs['owner_map']['owners'].values()
            if v['task_id']==t),status='certified',candidate_id=batch_id[:32],start_s=0.,end_s=clock['Cmax_s']) for t in manifest['task_ids']]
        return dict(action='shared_verified_plan',shared_verified_batch=True,batch_id=batch_id,
            run_id=run,allocation_run_id=allocation,scenario_id=sid,profile_id=manifest['profile_id'],
            source_profile_id=manifest['source_profile_id'],research_assignment_id=manifest['assignment_id'],
            assignment_algorithm_id=manifest['assignment_algorithm_id'],clock_sha256=manifest['clock_sha256'],
            command_clock_sha256=manifest['command_clock_sha256'],source_manifest_sha256=manifest['source_manifest_sha256'],
            execution_domain=DOMAIN,replay_ready=True,task_ids=manifest['task_ids'],covered_count=len(manifest['task_ids']),
            active_count=161,pending_count=161-len(manifest['task_ids']),deferred_count=3,
            active_robot_ids=manifest['active_robot_ids'],assignments=assignments,
            makespan_s=clock['Cmax_s'],minimum_interrobot_mm=1000*docs['pair_result']['minimum_lower_bound_m'],
            minimum_is_capped_lower_bound=True,sampled_joint_verified=True,continuous_time_collision_proof=False,
            physical_execution_authorized=False,rail_moving_time_s=docs['clock_audit']['rail_moving_time_s'])

    def playback(self,batch_id,station):
        manifest,docs=self.load(batch_id); summary=self.summary(batch_id,manifest,docs)
        from dynamic_playback import model_data
        clock=deepcopy(docs['clock']); model,robots=model_data(station,{s['tool_symbol'] for r in clock['rows'] for s in r['robots'].values()})
        profile=self.scenario.profile.to_dict()
        for rid,robot in robots.items():
            robot['park_tool_symbol']=profile['robots'][rid]['source_initial_tool_symbol']
            robot['station_park_q']=list(self.scenario.profile.initial_q7(rid))
        active_ids={s['segment_id'] for s in station.original_source['segments']}-set(DEFERRED)
        require(len(active_ids)==161 and set(manifest['task_ids'])<=active_ids,'源活动任务集改变')
        scope=dict(schema='verified_shared_common_clock_simulation/v1',enabled=True,execution_domain=DOMAIN,
            batch_id=batch_id,scenario_id=self.scenario.scenario_id,profile_id=manifest['profile_id'],
            clock_sha256=manifest['clock_sha256'],command_clock_sha256=manifest['command_clock_sha256'],
            verified_seam_ids=manifest['task_ids'],active_count=161,
            pending_seam_ids=sorted(active_ids-set(manifest['task_ids'])),deferred_count=3,
            GLUE_ON_allowed=True,process_trails_allowed=True,task_complete_allowed=True,
            simulation=True,process_qualified=False,process_enforced=False,real_gun_io_observed=False,
            virtual_extension_m=.05,virtual_extension_count=1,source_manifest_sha256=manifest['source_manifest_sha256'],
            sampled_joint_verified=True,continuous_time_collision_proof=False,physical_execution_authorized=False,
            pair_audit_sha256=manifest['files']['pair_audit']['sha256'],
            physical_scene_scope_sha256=manifest['physical_scene_scope_sha256'])
        scope['scope_sha256']=fingerprint(scope)
        return dict(**summary,id=summary['run_id'],playback_id=uuid4().hex,start_s=0.,duration_s=clock['Cmax_s'],
            schema_version=2,encoding='verified-common-clock-json',hold_previous=True,
            common_clock=clock,owner_task_map=docs['owner_map']['owners'],original_events=clock['original_events'],
            kinematics=model,robots=robots,trajectories=[],route_simulation=scope,
            process_audit=dict(route_simulation=scope),process_verified=False,
            event_state_source='original_common_clock_explicit_glue_and_tool',real_gun_io_observed=False)

    def export(self,batch_id):
        """Export original common-clock nodes and events, without resampling claims."""
        import csv,io
        manifest,docs=self.load(batch_id); summary=self.summary(batch_id,manifest,docs)
        clock=docs['clock']; mapping=docs['owner_map']['owners']
        fields=['schema_version','sequence','time_s','robot_id','seam_id','owner_id','phase','motion_mode',
            'simulated_gun_on','is_gluing','tool_symbol','E1_m',*[f'J{i}_rad' for i in range(1,7)],
            'batch_id','clock_sha256','state_source','real_gun_io_observed']
        rows=[]; grouped={r:[] for r in ROBOTS}
        for sequence,row in enumerate(clock['rows']):
            for rid,state in row['robots'].items():
                record=dict(schema_version=2,sequence=sequence,time_s=row['time_s'],robot_id=rid,
                    seam_id=mapping[state['owner_id']]['task_id'],owner_id=state['owner_id'],phase=state['phase'],
                    motion_mode='hold' if state['phase']=='hold' else 'glue_move' if state['glue_on'] else 'air_move',
                    simulated_gun_on=state['glue_on'],is_gluing=state['glue_on'] and state['phase']=='process',
                    tool_symbol=state['tool_symbol'],E1_m=state['q7'][0],
                    **{f'J{i}_rad':state['q7'][i] for i in range(1,7)},batch_id=batch_id,
                    clock_sha256=clock['clock_sha256'],state_source='verified_original_common_clock_command',
                    real_gun_io_observed=False)
                rows.append(record);grouped[rid].append(record)
        def csv_text(records):
            stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fields,lineterminator='\r\n')
            writer.writeheader();writer.writerows(records);return '\ufeff'+stream.getvalue()
        files=[dict(name='共同时间表全部原节点.csv',content=csv_text(rows)),
            *[dict(name=rid+'_共同钟原节点.csv',content=csv_text(grouped[rid])) for rid in ROBOTS]]
        for role,name in (('clock','共同时间表.json'),('owner_map','任务归属映射.json'),('pair_result','六对机器人核验结果.json'),
                          ('pair_audit','六对机器人独立核对.json'),('single_result','单臂完整周期结果.json')):
            files.append(dict(name=name,content=json.dumps(docs[role],ensure_ascii=False,allow_nan=False,indent=2)))
        files.append(dict(name='全部原始事件.json',content=json.dumps(clock['original_events'],ensure_ascii=False,allow_nan=False,indent=2)))
        files.append(dict(name='批次与字段说明.md',content='本批仅G_R21_050，R21活动，其他三臂保持。\n'
            'CSV保留共同时间表全部原节点，不声称每5mm重采样或真实物理观测。E1单位m，J1-J6单位rad；同一时刻四臂共用time_s。\n'
            'simulated_gun_on来自原显式glue_on；is_gluing还要求process阶段。hold与air_move分别为保持与关胶空程。\n'
            '全部原始事件.json保留原命令事件顺序和所有同位端点；播放/暂停/拖动观察记录属于桌面操作，不能冒充设备IO。\n'
            '六对机器人间距结果是采样净距下界，50mm封顶，并非精确最小距离；工艺和实体导轨结构未验收。\n'))
        return dict(**summary,files=files,export_scope='original_common_clock_and_original_events')
