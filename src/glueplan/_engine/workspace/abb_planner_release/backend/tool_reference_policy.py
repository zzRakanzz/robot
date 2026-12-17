"""Interpretation-only policy. Never edits source CAD/RAPID or production software."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,math

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
TOOLS=('ECCO_0_50_NEW','ECCO_45_50_NEW','ECCO_75_50_NEW')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def reference(p):return dict(path=Path(p).resolve().relative_to(ROOT).as_posix(),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def save(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def build_policy():
    source_path=ROOT/'realistic_station_20261104/source/source_station.json'
    mount_path=ROOT/'realistic_station_20261104/cad/tool_mount.json'
    source=read(source_path);mount=read(mount_path);tools={}
    for name in TOOLS:
        candidate=mount['variants'][name]
        unknown=lambda authority:dict(status='unverified',value=None,authority=authority,evidence_refs=[])
        tools[name]=dict(tool_symbol=name,mapping_id=None,
            T_flange_TCP=unknown('Original controller tooldata and its frame convention require interpretation; CAD dimensions alone do not define it.'),
            T_flange_outlet=unknown('Physical outlet datum and flange assembly transform not independently confirmed.'),
            T_TCP_outlet=unknown('Critical source RAPID TCP to physical outlet relation is not established.'),
            spray_axis=unknown('Source RAPID TCP-frame spray axis is not established by CAD inclination alone.'),
            spray_axis_TCP=unknown('Must be expressed in the original source tool TCP frame.'),
            fifty_mm_count=dict(status='unverified',nominal_m=.05,authority='user_nominal',
                included_in_source_TCP_count=None,additional_virtual_extension_count=None,
                expected_net_count=1,not_inferred_from_tool_symbol=True),
            candidate_CAD_geometry=dict(status='candidate',frame='source_F2_STP_frame_not_controller_TCP_or_flange',
                physical_tip_m=candidate['physical_tip_tool_m'],spray_axis=candidate['spray_axis_tool_xyz'],
                virtual_endpoint_m=candidate['virtual_endpoint_tool_m'],authority='existing_uncalibrated_CAD_interpretation',
                source_ref=reference(mount_path),not_a_verified_T_TCP_outlet=True))
    return dict(schema='fixed_source_tool_reference_policy/v1',scope='interpretation_only',
        fixed_source_assets=True,source_CAD_and_RAPID_are_field_reference=True,
        source_manifest_ref=reference(source_path),source_archive_record=source['source_archive'],
        asset_records=source['assets'],asset_hash_authority='source_manifest_records_not_rehashed_this_policy_step',
        preserve_all_active_original_tasks=161,modify_source_points=False,modify_source_CAD=False,
        tools=tools,
        old_158_diagnostic=dict(status='conditional_under_unverified_tool_interpretation',
            hard_unreachable_gate=False,hard_task_exclusion_allowed=False,
            robot_global_unreachable_proven=False,
            required_binding='Verified T_TCP_outlet, TCP-frame spray axis and 50mm counting plus an audit bound to that interpretation.'),
        ray_interpretation=dict(legacy_formula='O = P - 0.05 * (R_TCP * Z)',
            legacy_raw_ray_reads_CAD_physical_tip_or_mount=False,
            changing_only_CAD_lip_datum_or_reIK_with_virtual_TCP_fixed_at_P_changes_this_ray=False,
            physical_ray_requires='O_world = T_world_TCP * outlet_TCP; axis_world = R_world_TCP * axis_TCP'),
        unknown_process_cost=None,unknown_process_cost_status='unassessed_not_zero',
        formal_processing_requires=['verified_source_tool_mapping','complete_actual_route_process_audit','matching_joint_time_table_and_commands'],
        production_files_changed=False)

def extension_count(tool):
    c=tool['fifty_mm_count'];a=c['included_in_source_TCP_count'];b=c['additional_virtual_extension_count']
    if a is None or b is None:return None
    if type(a) is not int or type(b) is not int or a not in (0,1) or b not in (0,1):raise ValueError('Invalid 50mm count')
    return a+b

def mapping_verified(tool,evidence_root=None):
    """A label or CAD candidate cannot self-assert a verified controller mapping."""
    if not tool.get('mapping_id') or extension_count(tool)!=1 or evidence_root is None:return False
    if tool.get('frame_convention')!='T_A_B_maps_B_coordinates_into_A' or tool.get('outlet_frame_positive_Z_is_spray') is not True:return False
    root=Path(evidence_root).resolve();values={}
    for key in ('T_flange_TCP','T_flange_outlet','T_TCP_outlet','spray_axis','spray_axis_TCP'):
        item=tool[key];v=item.get('value')
        if item.get('status')!='verified' or not item.get('evidence_refs'):return False
        for ref in item['evidence_refs']:
            if not isinstance(ref,dict) or set(('path','sha256'))-ref.keys():return False
            path=(root/ref['path']).resolve()
            if Path(ref['path']).is_absolute() or not path.is_relative_to(root) or not path.is_file():return False
            if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256']:return False
            try:report=read(path)
            except (ValueError,UnicodeError):return False
            if (report.get('schema')!='verified_tool_mapping_report/v1' or report.get('complete') is not True
                or report.get('tool_symbol')!=tool['tool_symbol'] or report.get('mapping_id')!=tool['mapping_id']
                or report.get('source_manifest_sha256')!=tool.get('tool_reference_source_manifest_sha256')
                or report.get('source_authority')!='original_controller_tooldata_and_assembled_outlet_datum'
                or report.get('values',{}).get(key)!=v):return False
        values[key]=v
    def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    for key in ('T_flange_TCP','T_flange_outlet','T_TCP_outlet'):
        a=values[key]
        if not isinstance(a,list) or len(a)!=4 or not all(isinstance(r,list) and len(r)==4 and all(finite(x) for x in r) for r in a) or a[3]!=[0,0,0,1]:return False
        if max(abs(sum(a[k][i]*a[k][j] for k in range(3))-(1 if i==j else 0)) for i in range(3) for j in range(3))>1e-8:return False
        det=a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])
        if abs(det-1)>1e-8:return False
    a,b,c=(values[k] for k in ('T_flange_TCP','T_TCP_outlet','T_flange_outlet'))
    if max(abs(sum(a[i][k]*b[k][j] for k in range(4))-c[i][j]) for i in range(4) for j in range(4))>1e-9:return False
    axis,axis_tcp=values['spray_axis'],values['spray_axis_TCP']
    if not all(isinstance(v,list) and len(v)==3 and all(finite(x) for x in v) and abs(sum(x*x for x in v)-1)<1e-8 for v in (axis,axis_tcp)):return False
    if max(abs(sum(a[i][k]*axis_tcp[k] for k in range(3))-axis[i]) for i in range(3))>1e-8:return False
    if max(abs(b[i][2]-axis_tcp[i]) for i in range(3))>1e-8 or max(abs(c[i][2]-axis[i]) for i in range(3))>1e-8:return False
    return tool['fifty_mm_count']['status']=='verified'

def legacy_evidence_gate(policy,tool_symbol,evidence):
    tool=policy['tools'][tool_symbol]
    bound=bool(mapping_verified(tool) and evidence.get('tool_mapping_id')==tool['mapping_id']
        and evidence.get('process_reference_verified') is True and evidence.get('complete_under_same_interpretation') is True)
    return dict(original_task_retained=True,conditional=not bound,hard_task_exclusion_allowed=False,
        legacy_evidence_promoted_to_physical_unreachable=False,
        interpretation_bound=bound,requires_new_bound_admission=bound,
        reason='An old certificate is conditional until the source TCP/outlet/axis interpretation is verified and exactly bound; no automatic task deletion.')

def formal_process_gate(tool,full_audit):
    return bool(mapping_verified(tool) and full_audit.get('passed') is True
        and full_audit.get('complete_actual_route_process_audit') is True
        and full_audit.get('tool_mapping_id')==tool['mapping_id']
        and full_audit.get('joint_commands_match') is True)

def process_cost(value=None,verified=False):
    if not verified:return dict(value_s=None,status='unassessed',usable_as_zero_cost=False)
    if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<0:raise ValueError('Invalid verified process cost')
    return dict(value_s=value,status='verified',usable_as_zero_cost=value==0)

if __name__=='__main__':
    p=build_policy();save(HERE/'tool_reference_policy.json',p)
    print(json.dumps(dict(schema=p['schema'],tools=len(p['tools']),hard_exclusion=False,unknown_cost=None),ensure_ascii=True))
