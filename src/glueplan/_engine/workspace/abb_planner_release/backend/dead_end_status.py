"""Read-only local dead-end interpretation; independent of route acceptance and clock events."""
from pathlib import Path
from source_contract import input_backend
from hashlib import sha256
import json
from route_reuse_components import task_reference

STATUSES = {'unresolved': '未解除', 'partially_resolved': '部分解除',
            'resolved': '已解除', 'not_recorded': '未登记死解'}


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _document(root, descriptor):
    path = (root / descriptor['file']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('死解证据路径超出登记目录')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != descriptor['sha256']:
        raise ValueError('死解证据摘要已变化')
    return json.loads(raw.decode('utf-8-sig'))


def project_dead_end_status(station, *, verified_task_ids=(), result=None):
    """Project explicitly recorded blockages; never infer them from ordinary q motion.

    Budget exhaustion is pending search, not proof of global impossibility. An
    already qualified curve does not imply a complete entry/process/exit route.
    """
    root = (input_backend()/'paper_algorithm_inputs')
    policy_file = root / 'scene_task_policy.json'
    policy = json.loads(policy_file.read_text('utf-8-sig')) if policy_file.is_file() else dict(deferred_task_ids=[], task_reasons={})
    sources = {s['segment_id']: s for s in station.original_source['segments']}
    verified = set(verified_task_ids)
    if result and result.get('accepted') is True and result.get('joint_verified') is True:
        verified.update(result.get('covered_task_ids', result.get('task_ids', ())))
    tasks, candidate_records = {}, []
    for task in sorted(set(policy['deferred_task_ids']) & sources.keys()):
        reason = policy['task_reasons'][task]
        tasks[task] = dict(task_id=task, dead_end_status='unresolved',
            dead_end_reason=reason['dead_end_reason'], reason_zh=reason['reason_zh'],
            resolution_actions=[], overall_unresolved=True, origin='deferred_policy',
            stages=dict(entry_exit='deferred', along='deferred'),
            global_unreachable=False, search_authorized=False, planning_disposition='deferred',
            disposition_zh='死解·暂缓 / 本轮跳过')
    path = root / 'dead_end_evidence.json'
    binding_valid = False
    if path.exists():
        registry = json.loads(path.read_text('utf-8-sig'))
        binding_valid = (registry.get('profile_id') == station.scenario.profile.profile_id
            and registry.get('physical_components_sha256') == _digest(station.paper_physical_components))
        if binding_valid:
            for row in registry.get('records', []):
                task = row['task_id']
                if task not in sources:
                    continue
                disposition = tasks.get(task)
                if _digest(task_reference(sources[task])) != row['source_task_reference_sha256']:
                    continue
                if row.get('failure_summary'):
                    actual = _document(root, row['failure_summary'])
                    record = next((item for item in actual['records'] if item['task_id'] == task), None)
                    if (actual['profile_id'] != station.scenario.profile.profile_id
                            or actual['physical_components_sha256'] != _digest(station.paper_physical_components)
                            or record is None or record['source_task_reference_sha256'] != row['source_task_reference_sha256']):
                        continue
                    complete = task in verified
                    tasks[task] = dict(task_id=task, dead_end_status='resolved' if complete else 'unresolved',
                        dead_end_reason=row['dead_end_reason'], reason_zh=row['reason_zh'], resolution_actions=[],
                        overall_unresolved=not complete, origin='actual_local_candidate_failures',
                        stages=dict(along='verified' if complete else 'pending', entry_exit='verified' if complete else 'pending',
                                    joint_schedule='verified' if complete else 'pending'),
                        global_unreachable=False, search_authorized=task not in policy['deferred_task_ids'],
                        planning_disposition='deferred' if task in policy['deferred_task_ids'] else 'active' if complete else 'pending_specialty_search',
                        disposition_zh='局部死解·待解除 / 专项求解', evidence=[row['failure_summary']])
                    for candidate in record['candidates']:
                        candidate_records.append(dict(schema='local_dead_end_candidate/v1',task_id=task,
                            scope='failed_point_follow_candidate_not_a_mode',robot_id=candidate['robot_id'],tool_symbol=candidate['tool_symbol'],
                            dead_end_status='unresolved',dead_end_reason=row['dead_end_reason'],
                            actual_observation=candidate['observation'],source=candidate,
                            global_unreachable=False,entry_exit_complete=False,
                            event_timing='offline_evidence_metadata_not_runtime_event'))
                    continue
                actual = _document(root, row['actual_summary'])
                mode = _document(root, row['mode_excerpt'])
                if not (actual.get('task_id') == task == mode.get('task_id')
                        and actual.get('source_mode_id') == mode.get('source_mode_id')):
                    continue
                along = (actual.get('current_along_qualified') is True
                    and mode.get('whole_process_reachable') is True and mode.get('body_self_verified') is True)
                connected = actual.get('entry_exit_complete') is True
                complete = task in verified
                status = 'resolved' if complete else 'partially_resolved' if along else 'unresolved'
                actions = []
                if along:
                    actions.append(dict(action='select_physical_outlet', scope='planning_mode',
                        tool_symbol=mode['tool_symbol'], outcome='along_verified',
                        full_route_resolved=False, evidence=row['mode_excerpt']))
                tasks[task] = dict(task_id=task, dead_end_status=status,
                    dead_end_reason=row['dead_end_reason'], reason_zh=row['reason_zh'],
                    resolution_actions=actions, overall_unresolved=not complete, origin='actual_candidate_feedback',
                    stages=dict(along='verified' if along else 'pending',
                                entry_exit='verified' if complete or connected else 'pending',
                                joint_schedule='verified' if complete else 'pending'),
                    global_unreachable=actual.get('proven_unreachable') is True,
                    termination_reason=actual.get('termination_reason'),
                    evidence=[row['actual_summary'], row['mode_excerpt']])
                if disposition is not None:
                    tasks[task].update(planning_disposition='deferred', search_authorized=False,
                        disposition_zh=disposition['disposition_zh'],
                        policy_reason_zh=disposition['reason_zh'], origin='deferred_policy_with_actual_evidence')
                else:
                    tasks[task].update(planning_disposition='active' if complete else 'pending_specialty_search',
                        search_authorized=True,disposition_zh='局部死解·待解除 / 专项求解')
                # Candidate-level feedback is separate from task status and is not a clock event.
                candidate_records.append(dict(schema='local_dead_end_candidate/v1', task_id=task,
                    source_mode_id=mode['source_mode_id'], robot_id=mode['robot_id'], tool_symbol=mode['tool_symbol'],
                    dead_end_status='partially_resolved' if along and not connected else 'resolved' if connected else 'unresolved',
                    dead_end_reason=row['dead_end_reason'], resolution_actions=actions,
                    entry_exit_complete=connected, along_verified=along,
                    global_unreachable=actual.get('proven_unreachable') is True,
                    termination_reason=actual.get('termination_reason'),
                    evidence=[row['actual_summary'], row['mode_excerpt']],
                    event_timing='offline_evidence_metadata_not_runtime_event'))
    unresolved = [v for v in tasks.values() if v['overall_unresolved']]
    entry = sum(v['dead_end_reason'] == 'entry_exit_connection' for v in unresolved)
    door = sum(v['dead_end_reason'] == 'closed_door_interference' for v in unresolved)
    deferred = sorted(set(policy['deferred_task_ids']) & sources.keys())
    deferred_reasons = {reason: sum(tasks[t]['dead_end_reason'] == reason for t in deferred)
        for reason in sorted({tasks[t]['dead_end_reason'] for t in deferred})}
    specialty = sorted(task for task,row in tasks.items() if row['overall_unresolved'] and row.get('search_authorized') is True)
    body_self = sum(v['dead_end_reason'] == 'body_or_self_interference' for v in unresolved)
    dispositions = {task: dict(task_id=task, planning_disposition=tasks[task].get('planning_disposition','active') if task in tasks else 'active',
        search_authorized=task not in deferred,
        reason_zh=tasks[task].get('policy_reason_zh',tasks[task]['reason_zh']) if task in tasks else '本轮活动任务',
        dead_end_reason=tasks[task]['dead_end_reason'] if task in tasks else None)
        for task in sorted(sources)}
    summary = dict(source_count=len(sources), active_count=len(sources)-len(deferred),
        deferred_count=len(deferred), deferred_task_ids=deferred, deferred_counts_by_reason=deferred_reasons,
        pending_specialty_count=len(specialty),pending_specialty_task_ids=specialty,
        unresolved_count=len(unresolved), entry_exit_count=entry, closed_door_count=door,body_self_count=body_self,
        partially_resolved_count=sum(v['dead_end_status'] == 'partially_resolved' for v in tasks.values()),
        recorded_resolved_count=sum(v['dead_end_status'] == 'resolved' for v in tasks.values()),
        display_zh=f'局部死解待解除{len(unresolved)}（车身/自碰{body_self}，进退场{entry}）；专项求解{len(specialty)}')
    return dict(schema='local_dead_end_task_catalog/v1', scope='current_station_explicit_evidence',
        definition_zh='当前喷口、姿态或入口方式受阻即为局部死解；换用实体喷口、额外微调姿态等可用于解除。',
        summary=summary, tasks=tasks, source_task_dispositions=dispositions, candidate_records=candidate_records,
        evidence_binding_valid=binding_valid, unrecorded_task_status='not_recorded',
        changes_route_acceptance=False, changes_clock_events=False)


def append_dead_end_export(data, station):
    """Add evidence metadata only; preserve all native path rows, events and times."""
    catalog = data['dead_end_catalog']
    task_catalog = {k: v for k, v in catalog.items() if k != 'candidate_records'}
    for name, value in (('死解状态.json', task_catalog), ('候选死解证据.json', catalog['candidate_records'])):
        data['files'].append(dict(name=name, content=json.dumps(value, ensure_ascii=False, allow_nan=False)))
    source_catalog = dict(schema='source_task_dispositions/v1',
        source_tasks=station.original_source['segments'],
        dispositions=catalog['source_task_dispositions'],
        source_count=catalog['summary']['source_count'], active_count=catalog['summary']['active_count'],
        deferred_count=catalog['summary']['deferred_count'],
        deferred_counts_by_reason=catalog['summary']['deferred_counts_by_reason'],
        scope='original_source_definitions_and_current_scene_disposition_not_execution_events')
    data['files'].append(dict(name='场景原始任务与处置.json',
        content=json.dumps(source_catalog, ensure_ascii=False, allow_nan=False)))
    data['files'].append(dict(name='死解字段说明.md', content=FIELD_GUIDE))
    return data


FIELD_GUIDE = """死解是当前喷口、姿态或入口方式下受阻的局部状态，不等于整条胶路数学上不可达。

任务级字段：dead_end_status=unresolved（未解除）、partially_resolved（部分解除）、resolved（已解除）、not_recorded（未登记）。not_recorded不说明历史上从未受阻，也不凭当前可达就推断曾解除。
dead_end_reason区分entry_exit_connection（进退场受阻）、body_or_self_interference（真实车身/自碰局部反例）和closed_door_interference（历史闭门暂缓）。resolution_actions仅记录有实际证据支持的解除动作；正常沿胶的角度变化不自动记为死解。
未解除汇总包含unresolved与partially_resolved。planning_disposition=pending_specialty_search表示局部死解待解除、专项求解，search_authorized=true；只有显式deferred才暂缓且不自动搜索。沿胶已有证据仍单独保留，不能据此宣称完整进退场通过。dead_end_reason逐条区分闭门与进退场原因。
场景原始任务与处置.json保留全部源任务定义和逐条处置；活动任务数仅表示本轮调度范围，不是新增完成数。
候选死解证据.json保留具体执行模式的局部反馈，与整条任务的状态分开。预算耗尽或搜索待续不是global_unreachable的依据。
这些字段是规划证据解释，不是新增运行事件。原CSV、JSONL、Parquet事件代码、时间和sequence保持原值，不补写历史死解或解锁事件；accepted、joint_verified与已验轨迹保持原证据；历史实验分母保留为原来源；当前活动/待解除/暂缓计数表示任务域，不改变原共同钟实际覆盖的任务集合，不代表提高物理覆盖率。
"""
