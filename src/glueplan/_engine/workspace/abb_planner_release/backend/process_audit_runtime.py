"""Portable, read-only original-RAPID process audit attachment.

Historic proof references are provenance, not paths opened by the application.
Only the hash-pinned local snapshot is loaded. No geometry or command is changed.
"""
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import io
import json
import tempfile

from process_audit_state import catalog_projection, export_csv, canonical


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(condition, message):
    if not condition:
        raise ValueError('工艺审计绑定失败：' + message)


def load_process_audit(root, config, result, source_sha, pose, contract, active_ids):
    """Fail closed before a wrong-source snapshot can appear in the UI."""
    root = Path(root).resolve()
    index = read(root / 'index.json')
    references = index.get('files', {})
    objects, hashes = {}, {}
    for name in ('process_audit_catalog', 'process_audit_state', 'tool_reference_policy'):
        entry = references.get(name)
        require(isinstance(entry, dict), '缺少本地 ' + name)
        path = (root / entry['file']).resolve()
        require(path.is_relative_to(root) and path.is_file(), '审计文件必须位于本地数据目录')
        require(digest(path) == entry.get('sha256'), name + ' 的 SHA 不一致')
        objects[name], hashes[name] = read(path), entry['sha256']
    audit, state = objects['process_audit_catalog'], objects['process_audit_state']
    require(audit.get('schema') == 'process_audit_catalog/v1', '不支持的审计 schema')
    require(audit.get('process_reference') == 'source_command' and audit.get('source_geometry_unchanged') is True,
            '必须保留原始 RAPID 工艺坐标')
    expected = dict(source_manifest_sha256=source_sha,
        route_configuration_sha256=digest(root / references['config']['file']),
        pose_fingerprint=pose, simulation_contract_sha256=contract,
        rail_bounds_m=config['rail_bounds_m'], parks=config['parks'],
        process_policy_sha256=canonical(audit['tolerance_assumptions']))
    require(audit.get('source_refs') == expected, '源文件、姿态、导轨、待机位或工艺公差已改变')
    require(audit.get('current_configuration_id') == canonical(expected), '场景 ID 摘要不一致')
    require(set(audit.get('seams', {})) == set(active_ids), '原活动胶路编号不一致')
    require(state.get('current_configuration') == expected, '完整采样状态与审计清单来源不一致')
    require(catalog_projection(state) == audit, '紧凑清单与完整采样状态不一致')
    require(objects['tool_reference_policy'] == state['tool_reference_policy'], '工具解释政策不一致')
    require(objects['tool_reference_policy'].get('source_manifest_ref', {}).get('sha256') == source_sha and objects['tool_reference_policy'].get('fixed_source_assets') is True, '工具解释政策与固定源资产不一致')
    require(audit['summary']['tool_reference_pending'] == 161 and audit['summary']['eligible_for_assignment'] == 161, '原任务被未验证假设剔除')
    require(audit['summary']['proven_process_infeasible'] == 0 and not audit['formal_processing_enabled'], '未验证工具不得被当作正式工艺证据')
    geometry_ids = set(result.get('seams', []))
    require({sid for sid, seam in audit['seams'].items() if seam['route_geometry_verified']} == geometry_ids,
            '几何通过集合与当前共同时间表不一致')
    replay = audit.get('reference_replay', {})
    require(replay.get('allowed') is True, '当前快照不允许几何对照回放')
    require(all(replay.get(key) is False for key in
        ('GLUE_ON_allowed', 'process_trails_allowed', 'task_complete_allowed')),
        '几何对照不得启用开胶、加工痕迹或任务完成')
    require(not audit.get('formal_processing_enabled') or audit['summary']['eligible_complete'] > 0,
            '尚无完整工艺核验子集')
    payload = deepcopy(audit)
    payload.update(snapshot_sha256=hashes['process_audit_catalog'],
        full_state_sha256=hashes['process_audit_state'],
        local_snapshot_refs={name: deepcopy(references[name]) for name in objects},
        replay_domain='original_RAPID_route_geometry_reference',
        formal_processing_message=('已有完整工艺核验子集' if audit['formal_processing_enabled']
                                   else '尚无完整工艺核验子集'))
    return payload, state


def attach_process_audit(output, payload):
    output['tool_reference_policy'] = deepcopy(payload['tool_reference_policy'])
    output['allocation_eligible_seam_ids'] = sorted(payload['seams'])
    output['actual_process_cost_s'] = None
    output['process_audit'] = deepcopy(payload)
    output['process_audit_sha256'] = payload['snapshot_sha256']
    output['execution_domain'] = 'original_RAPID_route_geometry_reference'
    output['formal_process_execution'] = False
    output['process_task_complete_allowed'] = False
    return output


def reference_csv(content):
    """Keep planned phases, but do not export planned IO as executed glue IO."""
    stream = io.StringIO(content.lstrip('\ufeff'))
    reader = csv.DictReader(stream)
    if not reader.fieldnames or not ({'simulated_gun_on', 'event_code'} & set(reader.fieldnames)):
        return content
    fields = [*reader.fieldnames]
    for key in ('event_domain', 'planned_gun_on', 'process_verified'):
        if key not in fields:
            fields.append(key)
    rows = []
    for row in reader:
        row['planned_gun_on'] = row.get('simulated_gun_on', '0')
        if 'simulated_gun_on' in row:
            row['simulated_gun_on'] = '0'
        code = row.get('event_code', '')
        if code.startswith(('GLUE_', 'WELD_', 'DISPENSE_')) or code == 'TASK_COMPLETE':
            row['event_code'] = 'PLAN_' + code
        row['event_domain'] = 'route_geometry_reference'
        row['process_verified'] = 'false'
        rows.append(row)
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff' + out.getvalue()


def append_audit_export(output, payload, state):
    for item in output['files']:
        if item['name'].endswith('.csv'):
            item['content'] = reference_csv(item['content'])
        if item['name'] == 'four_glue_windows.csv':
            item['name'] = 'planned_process_overlap_windows.csv'
        if item['name'] == 'run.json':
            record = json.loads(item['content'])
            attach_process_audit(record, payload)
            item['content'] = json.dumps(record, ensure_ascii=False, indent=2)
    additions = [('catalog_process_audit.json', payload), ('process_audit_state.json', state),
        ('reference_replay_scope.json', dict(label=payload['reference_replay']['label'],
            reference_replay=payload['reference_replay'],
            geometry_verified_tasks=payload['summary']['route_geometry_verified'],
            complete_process_verified_tasks=payload['summary']['process_standoff_verified'],
            command_blocks_are_planned_geometry=True, actual_glue_IO_observed=False,
            process_task_completion_recorded=False,
            explanation='原始 q/t、开胶阶段顺序仅作计划几何对照，未被转换成实际涂胶或验收事件。'))]
    for name, value in additions:
        output['files'].append(dict(name=name, content=json.dumps(value, ensure_ascii=False, indent=2)))
    with tempfile.TemporaryDirectory(prefix='process-audit-export-') as folder:
        export_csv(state, Path(folder))
        for file in sorted(Path(folder).glob('*.csv')):
            output['files'].append(dict(name=file.name, content=file.read_text(encoding='utf-8-sig')))
    return output


class ExecutionDomainError(ValueError):
    def __init__(self,code,message):super().__init__(message);self.code=code

def guard_execution_request(request):
    out=dict(request);domain=out.get('execution_domain','original_RAPID_route_geometry_reference')
    if domain not in ('original_RAPID_route_geometry_reference','virtual_tcp_route_simulation','formal_process'):
        raise ExecutionDomainError('BAD_EXECUTION_DOMAIN','execution_domain无效。')
    if domain=='formal_process':
        raise ExecutionDomainError('TOOL_REFERENCE_PENDING','源TCP到实体喷口映射未确认，且无正确映射下的完整加工准入；不允许正式加工或静默降级。')
    out['execution_domain']=domain
    return out

def sanitize_reference_output(output):
    if not isinstance(output,dict):return output
    output['execution_domain']='original_RAPID_route_geometry_reference'
    output['formal_process_execution']=False;output['process_task_complete_allowed']=False
    output['actual_process_cost_s']=None
    for f in output.get('files',[]):
        if f.get('name','').endswith('.csv'):f['content']=reference_csv(f['content'])
    return output

# VIRTUAL_TCP_ROUTE_1212
from virtual_tcp_route_runtime import install as _install_virtual_tcp_route
_install_virtual_tcp_route(globals())
