"""User-authorized virtual TCP route simulation, independent of real process qualification."""
from copy import deepcopy
import csv,io,json,math

VIRTUAL='virtual_tcp_route_simulation'
REFERENCE='original_RAPID_route_geometry_reference'
PROFILE='source_zero_symmetric_3200_v1'

def canonical(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def make_scope(index,state,result):
    if not result.get('passed') or not result.get('all_six_pairs_checked'):raise ValueError('路线缺少完整共同钟几何证据')
    ids=sorted(result['seams']);active=set(state['active_task_ids'])
    if len(ids)!=161 or not set(ids)<=active or len(active)!=161:raise ValueError('路线范围改变，需重新签发')
    if result['commands_sha256']!=index['files']['commands']['sha256']:raise ValueError('实际指令与已核验结果不一致')
    minimum=result['refined_minimum_pair_m'];minimum=min(minimum.values()) if isinstance(minimum,dict) else minimum
    if not math.isfinite(minimum) or minimum<.007:raise ValueError('禁止放宽机器人间7mm净距')
    definitions={}
    for symbol,t in state['tool_reference_policy']['tools'].items():
        c=t['candidate_CAD_geometry'];p=c['physical_tip_m'];a=c['spray_axis'];v=c['virtual_endpoint_m']
        if abs(sum(x*x for x in a)-1)>1e-8 or max(abs(p[i]+.05*a[i]-v[i]) for i in range(3))>1e-9:raise ValueError('CAD喷口50mm被重复计入或轴无效')
        definitions[symbol]=dict(frame=c['frame'],physical_outlet_m=p,spray_axis=a,virtual_endpoint_m=v,CAD_source_ref=c['source_ref'])
    scope=dict(schema='virtual_tcp_route_simulation/v1',enabled=True,execution_domain=VIRTUAL,
        source_manifest_sha256=state['current_configuration']['source_manifest_sha256'],
        configuration_sha256=index['files']['config']['sha256'],commands_sha256=index['files']['commands']['sha256'],
        result_sha256=index['files']['result']['sha256'],
        interpretation_id=canonical(dict(authority='user_authorized_route_simulation_20261118',CAD_outlets=definitions,extension_m=.05,count=1)),
        verified_seam_ids=ids,active_count=161,pending_seam_ids=sorted(active-set(ids)),deferred_count=3,
        GLUE_ON_allowed=True,process_trails_allowed=True,task_complete_allowed=True,
        simulation=True,process_qualified=False,process_enforced=False,real_gun_io_observed=False,
        virtual_extension_m=.05,virtual_extension_count=1,
        collision_clearance_m=dict(body=.001,self=.001,robot_pair=.007),
        virtual_point_definition=dict(authority='user_authorized_route_simulation_definition',
            formula='virtual_TCP = CAD_physical_outlet + 0.05 * selected_unit_spray_axis',
            controller_tooldata_calibrated=False,tools=definitions),
        completion_domain='deterministic_kinematic_simulation_of_verified_joint_command_timeline')
    scope['scope_sha256']=canonical(scope)
    return scope

def select_route_domain(payload,request):
    out=deepcopy(payload);domain=request.get('execution_domain',VIRTUAL)
    if domain not in (VIRTUAL,REFERENCE):raise ValueError('当前批次不允许正式加工')
    if domain==REFERENCE:
        out['route_simulation']['enabled']=False
        for key in ('GLUE_ON_allowed','process_trails_allowed','task_complete_allowed'):out['route_simulation'][key]=False
    out['execution_domain']=domain
    return out

def simulation_csv(content,scope):
    reader=csv.DictReader(io.StringIO(content.lstrip('\ufeff')))
    if not reader.fieldnames:return content
    fields=list(reader.fieldnames)
    extras=['event_domain','simulation','process_qualified','process_enforced','real_gun_io_observed','route_scope_sha256','state_source']
    for key in extras:
        if key not in fields:fields.append(key)
    rows=[]
    for row in reader:
        if None in row:raise ValueError('CSV列数错误，拒绝静默丢字段')
        row.update(event_domain=VIRTUAL,simulation='true',process_qualified='false',process_enforced='false',
            real_gun_io_observed='false',route_scope_sha256=scope['scope_sha256'],state_source='verified_command_timeline_simulation')
        rows.append(row)
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(rows)
    return '\ufeff'+out.getvalue()

def task_completion_events(content,scope):
    reader=csv.DictReader(io.StringIO(content.lstrip('\ufeff')));fields=list(reader.fieldnames or [])
    rows=list(reader)
    if not {'event_code','seam_id','sim_time_s'}<=set(fields):return content
    last={};off=set()
    for row in rows:
        sid=row['seam_id']
        if sid in scope['verified_seam_ids']:
            if sid not in last or float(row['sim_time_s'])>=float(last[sid]['sim_time_s']):last[sid]=row
            if row['event_code']=='GLUE_OFF':off.add(sid)
    if set(last)!=set(scope['verified_seam_ids']) or off!=set(last):raise ValueError('完成事件缺少已验胶路或关枪记录')
    for sid,row in last.items():
        r=dict(row);r.update(event_code='TASK_COMPLETE',simulated_gun_on='0');rows.append(r)
    rows.sort(key=lambda r:(float(r['sim_time_s']),r.get('robot_id','')))
    for i,row in enumerate(rows,1):row['sequence']=str(i)
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(rows)
    return '\ufeff'+out.getvalue()

def install(namespace):
    old_load=namespace['load_process_audit'];old_attach=namespace['attach_process_audit']
    old_export=namespace['append_audit_export'];old_sanitize=namespace['sanitize_reference_output']
    read,digest,require=namespace['read'],namespace['digest'],namespace['require']
    Error=namespace['ExecutionDomainError']
    def load_process_audit(root,config,result,source_sha,pose,contract,active_ids):
        payload,state=old_load(root,config,result,source_sha,pose,contract,active_ids)
        from pathlib import Path
        index=read(Path(root)/'index.json');scope=make_scope(index,state,result)
        require(scope==state['route_simulation'],'虚拟TCP路线范围或解释定义不一致')
        for key in ('commands','result','config'):
            e=index['files'][key];path=(Path(root)/e['file']).resolve()
            require(path.is_relative_to(Path(root).resolve()) and digest(path)==e['sha256'],'路线范围文件SHA不一致')
        payload['execution_domain']=VIRTUAL
        return payload,state
    def attach_process_audit(output,payload):
        out=old_attach(output,payload);scope=deepcopy(payload['route_simulation'])
        out.update(route_simulation=scope,execution_domain=payload.get('execution_domain',VIRTUAL),
            simulation=bool(scope['enabled']),process_qualified=False,process_enforced=False,real_gun_io_observed=False,
            process_task_complete_allowed=bool(scope['task_complete_allowed']))
        for key in ('commands_sha256','result_sha256','configuration_sha256'):out[key]=scope[key]
        out['source_sha256']=scope['source_manifest_sha256']
        return out
    def append_audit_export(output,payload,state):
        scope=payload['route_simulation']
        if not scope['enabled']:return old_export(output,payload,state)
        for f in output['files']:
            if f['name']=='events.csv':f['content']=task_completion_events(f['content'],scope)
            if f['name'].endswith('.csv'):f['content']=simulation_csv(f['content'],scope)
            if f['name']=='run.json':
                value=json.loads(f['content']);attach_process_audit(value,payload);f['content']=json.dumps(value,ensure_ascii=False,indent=2)
        extras=old_export(dict(files=[]),payload,state)
        output['files'].extend(extras['files'])
        output['files'].append(dict(name='virtual_tcp_route_scope.json',content=json.dumps(scope,ensure_ascii=False,indent=2)))
        return attach_process_audit(output,payload)
    def guard_execution_request(request):
        out=dict(request);default=VIRTUAL if out.get('rail_profile')==PROFILE else REFERENCE
        domain=out.get('execution_domain',default)
        if domain not in (VIRTUAL,REFERENCE,'formal_process'):raise Error('BAD_EXECUTION_DOMAIN','execution_domain无效。')
        if domain=='formal_process':raise Error('FORMAL_PROCESS_NOT_ADMITTED','路线仿真不是实机工艺准入；正式加工仍禁止。')
        out['execution_domain']=domain;return out
    def sanitize_reference_output(output,request=None):
        request=request or {};domain=request.get('execution_domain',REFERENCE)
        if domain!=VIRTUAL:return old_sanitize(output)
        if not isinstance(output,dict):return output
        scope=output.get('route_simulation')
        if not scope or not scope.get('enabled'):
            if request.get('action') in ('cross_playback','playback','monitor','replan','four_glue_excerpt','export'):
                raise Error('ROUTE_SCOPE_REQUIRED','此播放或导出未绑定当前已核验161条虚拟TCP路线范围。')
            output.update(execution_domain=VIRTUAL,simulation=False,process_qualified=False,process_enforced=False,formal_process_execution=False)
            return output
        for key in ('commands_sha256','result_sha256','configuration_sha256'):
            require(output.get(key)==scope[key],'播放实际指令与虚拟路线范围不一致')
        require(output.get('source_sha256')==scope['source_manifest_sha256'],'播放源资产不一致')
        return output
    namespace.update(load_process_audit=load_process_audit,attach_process_audit=attach_process_audit,
        append_audit_export=append_audit_export,guard_execution_request=guard_execution_request,
        sanitize_reference_output=sanitize_reference_output,select_route_domain=select_route_domain)
