"""Published packet selection and source-audit transport; no numerical gate edits."""
from pathlib import Path
import json
import shared_verified_batch as single
from shared_verified_batch_cache import CachedVerifiedBatchStore

PUBLISHED_INDEX_SHA256='025fc321bcf9b1fa94efe2a8c6343f88fe0e74c27ad47538c6e6262b8013d304'
VISIBLE_BATCH_IDS=(
    'b20a5a176b5bbef4c25edcfc1517bd2e99793fc6929349a0ac8c08cbd1b03e24',
    'a848a2a27f273e7ac163509d6b7008913eefff5a50c996b506a3eed87d01e4ce',
)
COMPARISON_BATCH_IDS=('b176f93ae0612bee15e82dbe2d5c578112445d3de14ce3ed9a7dd2bade5f7a1c',)

def check_audit_source(manifest,docs):
    """Keep the consumer-field summary explicitly tied to its raw audit."""
    if 'source_pair_audit' not in manifest['files']:return
    summary=docs['pair_audit'];raw=docs['source_pair_audit'];source=summary['source_independent_audit']
    single.require(summary['schema']=='software_admission_summary_from_independent_pair_audit/v1'
        and source['sha256']==manifest['files']['source_pair_audit']['sha256']
        and source['schema']==raw['schema']=='four_task_initial_wait_refinement_actual_independent_audit/v2'
        and source['unchanged'] is True,'独立审核字段运输缺少原始来源')
    mapping={
        'late_records':'atomic_or_trace_late_records',
        'source573_manifest_inventory_match':'source573_inventory_independently_matches_original_manifest',
        'q7_tool_phase_gun_time_bit_exact_reconstruction':'complete_common_rows_q7_bitexact_reconstruction',
        'independent_shared_rail_exact_Fraction_checks':'independent_shared_rail_fractional_checks',
        'source_files_sha256':'original_evidence_sha256',
        'source_four_task_clock_file_sha256':'original_four_task_clock_file_sha256',
        'source_four_task_clock_sha256':'original_four_task_clock_sha256',
    }
    for target,origin in mapping.items():single.require(summary[target]==raw[origin],'独立审核原值改变：'+target)
    for key in ('passed','actual_terminal_accepted','actual_terminal_joint_verified','source_CAD','full_checked_pairs',
                'full_samples','full_pair_counts','selected_clock_sha256','task_ids','overlap_statistics',
                'continuous_time_collision_proof','physical_execution_authorized'):
        single.require(summary[key]==raw[key],'独立审核公共字段改变：'+key)
    single.require(summary['all_four_robots_active'] is True and sorted(raw['active_robots'])==list(single.ROBOTS)
        and raw['inactive_robots']==[],'四臂活动来源不匹配')
    clock=docs['clock'];times={r['time_s'] for r in clock['rows']}
    single.require(summary['all_original_event_boundaries_retained'] is True and
        raw['original_events_preserved']==clock['source_original_event_count'] and
        all(e['time_s'] in times for e in clock['original_events']),'原事件边界来源不匹配')
    single.require(summary['selected_candidate_index']==docs['pair_result']['selected_candidate_index'],
        '独立审核所选候选来源不匹配')

class PublishedVerifiedBatchStore(CachedVerifiedBatchStore):
    def __init__(self,scenario,root=None):
        super().__init__(scenario,root,expected_index_sha256=PUBLISHED_INDEX_SHA256)

    def load(self,batch_id):
        manifest,docs=super().load(batch_id)
        check_audit_source(manifest,docs)
        return manifest,docs

    def catalog(self):
        # Keep only current and single-task views hot. The earlier accepted
        # clock stays in the sealed registry and its original comparison folder.
        return sorted([self.summary(b,*self.load(b)) for b in VISIBLE_BATCH_IDS],
                      key=lambda p:(-p['covered_count'],p['makespan_s']))

    def summary(self,batch_id,manifest,docs):
        out=super().summary(batch_id,manifest,docs)
        out.update(clock_node_count=len(docs['clock']['rows']),original_event_count=len(docs['clock']['original_events']))
        return out

    def export(self,batch_id):
        out=super().export(batch_id)
        record=next(r for r in self._index()['batches'] if r['batch_id']==batch_id)
        manifest_path=single.local_file(self.root,record)
        manifest=single.read(manifest_path)
        if 'source_pair_audit' in manifest['files']:
            folder=manifest_path.parent
            original=single.local_file(folder,manifest['files']['source_pair_audit'])
            out['files'].append(dict(name='六对机器人原始独立审计.json',content=original.read_bytes().decode('utf-8')))
        inactive=sorted(set(single.ROBOTS)-set(out['active_robot_ids']))
        owners='；'.join(job['robot_id']+'：'+job['seam_id'] for job in out['assignments'])
        note=(f"本批已核验 {out['covered_count']}/161，活动机械臂：{', '.join(out['active_robot_ids'])}。"
            +(f"保持机械臂：{', '.join(inactive)}。" if inactive else '四台均参与本批。')+'\n'
            +owners+'\n'
            +f"共同时间表 {out['makespan_s']} s，{out['clock_node_count']} 个节点，{out['original_event_count']} 条原始命令事件。\n"
            +'CSV逐共同时间节点保留原七轴指令：E1单位m，J1-J6单位rad；四台机械臂共用time_s。\n'
            +'simulated_gun_on来自原显式glue_on；is_gluing同时要求process阶段。hold表示保持，air_move表示关胶空程。\n'
            +'全部原始事件.json保留原节点顺序、同位端点、开关胶状态与等待事件；桌面播放/暂停/拖动记录另行保存。\n'
            +'本导出为已核验指令的路线仿真；real_gun_io_observed=false。六对净距下界按50mm封顶，工艺资格与真实导轨结构另行验证。\n')
        for item in out['files']:
            if item['name']=='批次与字段说明.md':item['content']=note
            if out['covered_count']>1 and item['name']=='单臂完整周期结果.json':item['name']='各机械臂完整周期结果.json'
        return out
