"""Multi-cycle temporal packets; the qualified single-cycle loader stays intact.

Only exact source command/event transport plus an independently audited six-pair
result admits a new clock.  No inherited pair pass and no geometry computation.
"""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import shared_verified_batch as legacy
from shared_verified_batch import ROBOTS, fingerprint, digest, read, require, finite, local_file

LEGACY_MODULE_SHA256='f2ea0b2dd92afb4c6b3d6d0423efd517bc9a6fad14948fcad5a17c2353dbf60e'
INDEX_SHA256='59bd7f669c88192c6c060297c66021a4df15f28ecf8150c01ffce1d8528d0482'
RETIMING_MODULE_SHA256='015d85b84e0a517d46f5c3940b2822124ed7e0c7ef45bd43ccb7ca27adad94ff'

def validate_cycle(docs,manifest,record,profile,owners,registry):
    roles=record['roles']; a,s,r,c,arc=(docs[roles[k]] for k in ('admission','result','registration','commands','archive'))
    task=record['task_id'];rid=record['robot_id']
    require(task==a['task_id']==s['task_id']==r['task_id'] and rid==a['robot_id']==r['robot_id'],'完整周期任务归属不一致')
    require(s.get('accepted') is True and s.get('candidate_complete_passed') is True and
        s.get('local_cycle_geometry_verified') is True and s.get('initial_cycle_accepted') is True,'缺少实际完整周期通过结果')
    require(r['profile']==profile and a['profile']==profile and r['profile_id']==manifest['profile_id'], '完整周期场景改变')
    require(r['source573']==a['source_manifest_sha256']==manifest['source_manifest_sha256'] and
        r['thresholds_m']==dict(body=.001,self=.001,pair=.007),'完整周期源或阈值改变')
    archive_sha=manifest['files'][roles['archive']]['sha256']
    require(a['archive_manifest_sha256']==archive_sha,'原完整档案不匹配')
    entry=registry['entries'].get(archive_sha)
    require(entry and entry['task_id']==task and entry['admission_sha256']==manifest['files'][roles['admission']]['sha256'],
        '完整周期没有独立准入登记')
    archived={x['path']:x['sha256'] for x in arc['files']}
    for role,name in (('result','result.json'),('registration','registration.json'),('commands','candidate_complete_commands.json')):
        require(archived[name]==a['full_import_provenance']['input_artifact_sha256'][name]==manifest['files'][roles[role]]['sha256'],
            '完整原档成员不匹配：'+name)
    require(set(a['segments'])=={'approach','process','exit'},'完整周期缺少三个独立阶段')
    q=[];times=[];offset=0.;owned=set()
    for phase in ('approach','process','exit'):
        segment=a['segments'][phase];cmd=segment['commands'];receipt=segment['receipt_metadata'];owner=receipt['owner_id']
        owned.add(owner)
        require(fingerprint(cmd)==segment['command_sha256']==receipt['command_sha256'],'原阶段指令摘要改变')
        require(receipt['status']=='passed' and receipt['single_arm_body_self_verified'] is True and receipt['body_offset_cases']==3
            and receipt['profile_id']==manifest['profile_id'] and receipt['source_manifest_sha256']==manifest['source_manifest_sha256']
            and receipt['scene_scope_sha256']==manifest['physical_scene_scope_sha256']
            and receipt['source_verifier_sha256'] in manifest['single_verifier_sha256'],'阶段净距证据不匹配')
        require(owners.get(owner,{}).get('task_id')==task and owners[owner]['robot_id']==rid and owners[owner]['command_phase']==phase,
            '显式阶段归属不匹配')
        start=0 if not q else 1;q.extend(cmd['q7'][start:]);times.extend(offset+t for t in cmd['time_s'][start:])
        offset+=cmd['time_s'][-1]
    require(q==c['q7'] and times==c['time_s'] and c['robot_id']==rid,'原完整周期七轴或时钟改变')
    require(q[0]==q[-1]==profile['robots'][rid]['initial_q7'],'完整周期没有返回当前初态')
    return owned,s

def validate_multi_packet(folder,manifest,scenario):
    require(manifest.get('schema')=='verified_shared_temporal_multi_cycle_package/v2','未知多任务包')
    require(manifest['profile_id']==scenario.profile.profile_id and manifest['source_profile_id']==scenario.source_profile.profile_id,
        '当前共轨场景不匹配')
    require(manifest['active_task_total']==161 and manifest['deferred_count']==3,'活动任务范围改变')
    require(digest(Path(legacy.__file__))==LEGACY_MODULE_SHA256,'原单任务准入核被修改')
    docs={role:read(local_file(folder,record)) for role,record in manifest['files'].items()}
    required={'profile','clock','base_clock','owner_map','base_owner_map','base_trial','base_clock_audit',
        'admission_registry','pair_result','pair_registration','pair_audit','candidate_index','registered_clock'}
    require(required<=set(docs),'多任务包缺少原始证据')
    require(docs['profile']==scenario.profile.to_dict(),'共轨参数不匹配')
    clock=docs['clock'];base=docs['base_clock'];mapping=docs['owner_map'];base_map=docs['base_owner_map'];pa=docs['pair_audit'];pair=docs['pair_result']
    for value in (base,clock):
        unsigned=dict(value);signature=unsigned.pop('clock_sha256')
        require(fingerprint(unsigned)==signature,'时间表语义摘要改变')
    require(clock['schema']=='shared_route_initial_wait_common_clock/v1' and base['schema']=='shared_route_master_common_clock/v1',
        '本入口只允许整条路线的初始等待平移')
    for key in ('profile_id','assignment_id','clock_sha256','command_clock_sha256'):
        require(clock[key]==manifest[key],'selected clock身份不匹配：'+key)
    require(base_map['profile_id']==base['profile_id']==manifest['profile_id'] and
        base_map['assignment_id']==base['assignment_id'] and base_map['clock_sha256']==base['clock_sha256'] and
        base_map['clock_file_sha256']==manifest['files']['base_clock']['sha256'] and
        base_map['all_selected_owners_matched'] is True and base_map['no_owner_string_parsing'] is True,'原master归属映射不匹配')
    selected=set(docs['base_trial']['selected_mode_ids'])|set(docs['base_trial']['selected_connection_ids'])
    require(selected==set(base_map['owners'])==set(base_map['task_by_owner']),'原master选择集合不匹配')
    require(docs['base_clock_audit']['passed'] is True and docs['base_clock_audit']['all12_phase_commands_original_bit_exact'] is True
        and docs['base_clock_audit']['all_original_events_and_gun_states_preserved'] is True
        and docs['base_clock_audit']['source573']==manifest['source_manifest_sha256'],'四任务原时钟独立审核不完整')
    require(base_map['source_registry_sha256']==manifest['files']['admission_registry']['sha256'],'原准入registry不匹配')
    owned=set();results={};tasks=[];robots=[]
    for record in manifest['cycles']:
        task=record['task_id'];rid=record['robot_id'];require(task not in tasks and rid not in robots,'本版本要求一臂一条完整周期')
        tasks.append(task);robots.append(rid)
        cycle_owners,result=validate_cycle(docs,manifest,record,docs['profile'],base_map['owners'],docs['admission_registry'])
        require(not owned & cycle_owners,'阶段owner重复');owned|=cycle_owners;results[task]=result
    require(len(tasks)==4 and sorted(tasks)==manifest['task_ids']==base_map['task_ids'] and sorted(robots)==list(ROBOTS)
        and manifest['active_robot_ids']==list(ROBOTS),'四臂任务集合不匹配')
    require(owned==set(base_map['owners']),'存在未准入的master路线')
    require(mapping['schema']=='verified_temporal_explicit_owner_task_map/v1' and
        mapping['base_owner_map_sha256']==manifest['files']['base_owner_map']['sha256'] and
        mapping['clock_sha256']==clock['clock_sha256'] and mapping['assignment_id']==clock['assignment_id'] and
        mapping['profile_id']==manifest['profile_id'] and mapping['task_ids']==tasks,'selected clock映射绑定不匹配')
    for owner,value in base_map['owners'].items():require(mapping['owners'][owner]==value,'原owner映射改变')
    waits={}
    for e in clock['original_events']:
        if e.get('retiming_event') not in ('initial_wait_start','initial_wait_end'):continue
        rid=e['robot_id'];owner=e['owner_id']
        require(rid in ROBOTS and e['q7']==docs['profile']['robots'][rid]['initial_q7'] and e['glue_on'] is False and
            e['phase']=='hold' and e['tool_symbol']==docs['profile']['robots'][rid]['source_initial_tool_symbol'],'等待改变实际初态或枪状态')
        require(owner not in base_map['owners'],'等待不能覆盖原任务owner')
        record=dict(robot_id=rid,task_id=None,command_phase='hold',binding_source='explicit selected original_events initial_wait fields')
        require(owner not in waits or waits[owner]==record,'等待owner归属冲突');waits[owner]=record
    require(set(mapping['owners'])==owned|set(waits),'selected clock存在未登记owner')
    for owner,record in waits.items():require(mapping['owners'][owner]==record,'等待映射不是显式源事件')
    # Reproduce the actual registered retiming, including every original event,
    # right-continuous gun/tool state, intermediate sample and final hold.
    import shared_route_start_delay as retime
    require(digest(Path(retime.__file__))==RETIMING_MODULE_SHA256,'等待时钟运输模块改变')
    rebuilt=retime.apply_start_delays(base,scenario.profile,clock['retiming']['delays_s'],
        expected_source_clock_sha256=base['clock_sha256'],maximum_delay_s=clock['retiming']['maximum_registered_delay_s'])
    require(rebuilt==clock,'selected clock不等于原路线的登记等待平移')
    index=docs['candidate_index'];selected_index=pair['selected_candidate_index']
    require(type(selected_index) is int and 0<=selected_index<len(index['candidates']) and
        index['source_clock_sha256']==base['clock_sha256'] and index['source_clock_file_sha256']==manifest['files']['base_clock']['sha256'],
        '候选集合源绑定不匹配')
    candidate=index['candidates'][selected_index]
    require(candidate['sha256']==manifest['files']['registered_clock']['sha256'] and docs['registered_clock']==clock
        and candidate['retiming']==clock['retiming'],
        '实际selected clock不属于登记候选集合')
    require(pair['accepted'] is True and pair['joint_verified'] is True and pair['status']=='sampled_pass' and pair['source_CAD'] is True
        and pair['all_six_pairs_at_all_samples'] is True and pair['threshold_m']==.007 and pair['failures']==[]
        and pair['within_wall_budget'] is True and pair['terminal_error'] is None,'四机共同钟未实际通过')
    for key in ('profile_id','assignment_id','clock_sha256'):
        require(pair[key]==clock[key],'实际核验身份不匹配')
    registration=docs['pair_registration']; registered=registration['candidate_clocks'][selected_index]
    require(registration['profile_id']==clock['profile_id'] and registration['all_six_pairs'] is True
        and registered['clock_sha256']==clock['clock_sha256'] and registered['rows']==len(clock['rows'])
        and registered['Cmax_s']==clock['Cmax_s'],'实际所选候选未登记（顶层只描述首个候选）')
    require(set(pair['terminal_audits'])=={'trace_close','pair_source_final_binding','pair_source_diagnostics','packet_unchanged','source_unchanged','worker_lock_release'}
        and all(d.get('passed') is True for d in pair['terminal_audits'].values()),'实际核验终态不完整')
    require(pa['passed'] is True and pa['actual_terminal_accepted'] is True and pa['actual_terminal_joint_verified'] is True
        and pa['source_CAD'] is True and pa['source573_manifest_inventory_match'] is True and pa['late_records']==0
        and pa['q7_tool_phase_gun_time_bit_exact_reconstruction'] is True and pa['independent_shared_rail_exact_Fraction_checks'] is True
        and pa['all_original_event_boundaries_retained'] is True,'独立四机实际审核未通过')
    require(pa['selected_clock_sha256']==clock['clock_sha256'] and pa['selected_candidate_index']==selected_index
        and pa['source_four_task_clock_sha256']==base['clock_sha256'] and
        pa['source_four_task_clock_file_sha256']==manifest['files']['base_clock']['sha256'],'独立审核时钟源不匹配')
    for role,name in (('clock','selected_common_clock.json'),('pair_result','result.json'),('pair_registration','registration.json')):
        require(pa['source_files_sha256'][name]==manifest['files'][role]['sha256'],'实际终态文件未绑定独立审核')
    require(pa['source_files_sha256']['pair_verification.json']==pair['full_report_file_sha256'],'完整六对报告摘要不匹配')
    n=len(clock['rows']);require(pair['checked_pairs']==pair['expected_pairs']==pa['full_checked_pairs']==6*n and pa['full_samples']==n
        and pa['full_pair_counts']=={a+':'+b:n for a,b in combinations(ROBOTS,2)},'完整六对覆盖不齐')
    require(pa['task_ids']==manifest['task_ids'] and pa['all_four_robots_active'] is True and
        pa['continuous_time_collision_proof'] is False and pa['physical_execution_authorized'] is False,'审核范围不匹配')
    # Normalize only the in-memory display/export projection; all source receipts
    # stay byte-identical, including pending flags of the original master clock.
    docs['clock_audit']=dict(rail_moving_time_s=clock['rail_check']['total_rail_moving_time_s'])
    docs['single_result']=dict(schema='original_complete_cycle_result_collection/v1',cycles=results)
    return docs

class MultiVerifiedBatchStore(legacy.VerifiedBatchStore):
    def __init__(self,scenario,root=None,*,expected_index_sha256=INDEX_SHA256):
        super().__init__(scenario,root,expected_index_sha256=expected_index_sha256)

    def load(self,batch_id):
        require(digest(self.root/'index_multi_v002.json')==self.index_pin,'多任务批次索引未登记')
        record=next((r for r in read(self.root/'index_multi_v002.json')['batches'] if r['batch_id']==batch_id),None)
        require(record is not None,'没有该已验批次')
        path=local_file(self.root,record);manifest=read(path);require(fingerprint(manifest)==batch_id,'批次编号不符')
        if manifest['schema']=='verified_shared_common_clock_package/v1':
            return legacy.VerifiedBatchStore(self.scenario,self.root).load(batch_id)
        return manifest,validate_multi_packet(path.parent,manifest,self.scenario)

    def catalog(self):
        require(digest(self.root/'index_multi_v002.json')==self.index_pin,'多任务批次索引未登记')
        values=[self.summary(r['batch_id'],*self.load(r['batch_id'])) for r in read(self.root/'index_multi_v002.json')['batches']]
        return sorted(values,key=lambda b:(-b['covered_count'],b['batch_id']))

    def summary(self,batch_id,manifest,docs):
        out=super().summary(batch_id,manifest,docs)
        if manifest['schema']=='verified_shared_common_clock_package/v1':return out
        rt=docs['clock']['retiming']
        for job in out['assignments']:
            job['start_s']=rt['delays_s'][job['robot_id']];job['end_s']=rt['completion_times_s'][job['robot_id']]
        out.update(initial_delays_s=deepcopy(rt['delays_s']),initial_wait_retiming=True,
            motion_overlap=deepcopy(docs['pair_audit']['overlap_statistics']),
            inactive_robot_ids=[],total_rail_distance_m=docs['clock']['rail_check']['total_rail_distance_m'])
        return out
