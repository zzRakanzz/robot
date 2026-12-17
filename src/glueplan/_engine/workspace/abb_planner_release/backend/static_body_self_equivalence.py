"""Explicit reuse of reviewed ABB body/self evidence, scoped per execution arm.

This module performs file/parameter checks only. A separate --execute command
establishes a registration; normal planning never creates one. Original proof
bytes, q/time, sampling and producer identities are retained unchanged.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
from types import SimpleNamespace
from source_contract import input_backend

SCHEMA='explicit_ABB_body_self_equivalence/v2'
CONTAINERS={
    'reachable_route_library.json':('dddf7e88e00e226a75794b3407f0762047d10e1ccae3bf7701cfe0a7d574a08e','modes',161),
    'auxiliary_air_paths.json':('2b17efc3debce13215e1aea4bf5badd9faf07097c11d71bd5e731ad59dc77ceb','paths',277),
    'static_motion_evidence.json':('97c53bdb0bbc1515b4349ecded70d72584e521bd4ec38365dc3ceb7f30f2848b','edges',11217),
}
PRODUCER_CODE={
    'kinematics.py':'e20bf1786fc76ce38147210b00cf4d70a3feea33346d0aade762d6c8a94ee292',
    'geometry.py':'b6d04686077ac4cf9e8f6d0e6cbc86b51a613e8788f23a4b86414a8fdb7c9512',
}
CURRENT_CODE={
    'kinematics.py':'76097b9deb1cec5bbde7c0ea50eeb97b0a141e7c2877023744891503af082bd7',
    'geometry.py':'23f659f1bfb85c7367a9f956b96c423aca34354e4ea4e60a9687e01b97423ba4',
}
RULES={
    'edge_key':'67d14cb4f68f1cccfaf1149cc55964feb6e01807d0554e9595bed813f7ef7513',
    'StationGeometrySource.check_static':'89654c7bb647f73b51912eea3b922dc5e369545acbea2e5eb6216c6857127acc',
}
SOURCE_PROOFS={
    'nominal_identity_migration/migration_manifest.json':'21c03c32e92cf0a71d8770a20cfc32c8a55888b7e2d6c8221d20882aea953ea9',
    'nominal_identity_migration/source141/selected_static_receipt.json':'224346eb052218971946e096da77a6a5267e1d7e28da63ed5ca59ed780c8a877',
}
COMMON_FIELDS=('loaded_geometry_assets','declared_geometry_assets','workpiece_frame','virtual_tool','cad_models')
FRAME_FIELDS=('world_from_base_zero_m','e1_world_displacement_per_m')

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def file_sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def record(path,root,root_kind):
    path=Path(path).resolve();root=Path(root).resolve()
    require(path.is_relative_to(root),'Evidence files must belong to their explicit portable input/code root')
    return dict(root=root_kind,file=path.relative_to(root).as_posix(),sha256=file_sha(path),bytes=path.stat().st_size)
def record_path(station,row):
    if row['root']=='station_input':root=station.root.parent.resolve()
    elif row['root']=='algorithm_code':root=code_paths()[0].parents[1]
    else:raise ValueError('Unknown explicit evidence root')
    relative=Path(row['file']);path=(root/relative).resolve()
    require(not relative.is_absolute()and path.is_relative_to(root),'Evidence reference escapes its selected root')
    return path
def stamp(path):
    s=Path(path).stat();return str(Path(path).resolve()),s.st_size,s.st_mtime_ns
def code_paths():
    backend=Path(__file__).resolve().parent
    return backend,backend.parents[1]/'realistic_station_20261104'
def registration_path(station):return input_backend()/'paper_algorithm_inputs/body_self_equivalence_registration.json'

def common_scope(physical):
    require(physical.get('schema')=='source_physical_components/v2'and bool(physical.get('loaded_geometry_assets')),
        'Complete loaded-asset v2 body/self identity required')
    result={k:physical[k]for k in COMMON_FIELDS}
    models=result['cad_models'];model=models['joint_model.json'];mount=models['tool_mount.json']
    require(model['model']=='ABB IRB4400 L10-253 source assembly'and len(model['joints'])==6,
        'The reviewed model is the fixed six-joint ABB plus E1')
    require(mount['virtual_extension_m']==.05 and result['virtual_tool']['virtual_extension_m']==.05,
        'The reviewed virtual process point is exactly 50 mm')
    return result

def current_context(station):
    if not hasattr(station,'paper_physical_components'):
        from route_reuse_components import physical_components
        station.paper_physical_components=physical_components(station.root)
    physical=station.paper_physical_components
    require(physical['physical_code']==CURRENT_CODE,'Numerical implementation differs from the explicitly reviewed source')
    require(physical['execution_model_reference']=='fixed_ABB_IRB4400_L10_253'and physical['execution_axis_count']==7,
        'The current execution model must remain the reviewed ABB E1+six-axis model')
    profile=station.scenario.profile.to_dict()
    frames={r:{k:v[k]for k in FRAME_FIELDS}for r,v in profile['robots'].items()}
    require(frames==physical['robot_frames'],'Actual execution frames and geometric identity differ')
    return common_scope(physical),frames

def rule_record():
    backend,_=code_paths();path=backend/'paper_cooperative_runtime.py'
    tree=ast.parse(path.read_text('utf-8-sig'));result={}
    for dotted,expected in RULES.items():
        nodes=tree.body
        for name in dotted.split('.'):
            node=next((n for n in nodes if isinstance(n,(ast.ClassDef,ast.FunctionDef))and n.name==name),None)
            require(node is not None,'Missing current rule: '+dotted);nodes=node.body
        actual=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        require(actual==expected,'Reviewed static query or exact sampling rule changed: '+dotted)
        result[dotted]=actual
    return dict(source=record(path,backend.parents[1],'algorithm_code'),functions=result)

def build_registration(station,source_backend,producer_station):
    """Prepare a small, content-bound registration; never call FK/IK/FCL."""
    shared,frames=current_context(station);backend,code_station=code_paths()
    source_backend=Path(source_backend).resolve();producer_station=Path(producer_station).resolve()
    input_root=station.root.parent.resolve();code_root=backend.parents[1]
    implementations={}
    for name in PRODUCER_CODE:
        old=record(producer_station/name,input_root,'station_input');new=record(code_station/name,code_root,'algorithm_code')
        require(old['sha256']==PRODUCER_CODE[name]and new['sha256']==CURRENT_CODE[name],
            'Unreviewed old/current implementation: '+name)
        implementations[name]=dict(producer=old,current=new)
    documents={};containers={};old_physical=None
    for name,(expected,collection,count)in CONTAINERS.items():
        path=source_backend/'paper_algorithm_inputs'/name
        require(file_sha(path)==expected,'Original proof-container bytes changed: '+name)
        document=read(path);documents[name]=document
        require(len(document[collection])==count,'Original collection size changed: '+name)
        physical=document['physical_components']
        require(physical['physical_code']==PRODUCER_CODE and common_scope(physical)==shared,
            'Actual assets, six-axis model, tool or workpiece coordinates changed: '+name)
        if old_physical is None:old_physical=physical
        require(physical==old_physical,'The three source containers do not describe one physical station')
        containers[name]=dict(source=record(path,input_root,'station_input'),canonical_document_sha256=digest(document),collection=collection,item_count=count)
    original_frames=documents['reachable_route_library.json']['base_frames']
    require(documents['static_motion_evidence.json']['base_frames']==original_frames,'Source static frame sets differ')
    approved={r:frame for r,frame in frames.items()if r in original_frames and frame==original_frames[r]}
    require(bool(approved),'No current execution arm retains a reviewed source installation')
    sources=[]
    for relative,expected in SOURCE_PROOFS.items():
        path=source_backend/relative
        require(file_sha(path)==expected,'Original source proof changed: '+relative)
        sources.append(record(path,input_root,'station_input'))
    payload=dict(schema=SCHEMA,common_physical_inputs=shared,approved_robot_frames=approved,
        source_robot_frames=original_frames,containers=containers,source_proofs=sources,
        numerical_implementations=implementations,current_rules=rule_record(),
        reviewed_mathematics=dict(serial_chain='B(E1) times six CAD-pivot POE rotations; unchanged for finite q7',
            virtual_point='same physical outlet plus 0.05 times the same spray axis',
            Jacobian='same transformed axes/pivots cross products; zip(chain,pivots) equals chain[:-1] for six joints',
            geometric_queries='unchanged geometry numerical body, self-pair rules and numerical guard'),
        scope=dict(body_and_self_only=True,source_q_time_and_sampling_unchanged=True,
            original_proof_bytes_unchanged=True,new_distance_or_observation=False,
            current_speed_qualification_inherited=False,initial_inherited=False,
            peer_inherited=False,common_clock_inherited=False,complete_task_accepted=False))
    return dict(equivalence_id=digest(payload),payload=payload)

def permission(station):
    path=registration_path(station)
    if not path.is_file():return None
    previous=getattr(station,'_body_self_equivalence',None)
    backend,code_station=code_paths()
    watched=[path,*(code_station/n for n in CURRENT_CODE),backend/'paper_cooperative_runtime.py']
    if previous is not None:
        watched.extend(record_path(station,r)for r in previous['record']['payload']['source_proofs'])
        watched.extend(record_path(station,r['producer'])for r in previous['record']['payload']['numerical_implementations'].values())
    watched=list(dict.fromkeys(watched))
    current_stamp=tuple(stamp(p)for p in watched)
    if previous is not None and previous['stamp']==current_stamp:return previous
    saved=read(path);payload=saved['payload']
    require(payload['schema']==SCHEMA and saved['equivalence_id']==digest(payload),'Invalid explicit static-equivalence registration')
    shared,_=current_context(station)
    # A different car/tool/model is a new planning input, not an invalid old
    # proof. Decline this registration so its routes remain unqualified.
    if payload['common_physical_inputs']!=shared:return None
    for name,expected in CURRENT_CODE.items():
        require(file_sha(code_station/name)==expected,'Current numerical source changed: '+name)
        require(payload['numerical_implementations'][name]['current']['sha256']==expected,'Registered numerical source differs')
        old=payload['numerical_implementations'][name]['producer']
        require(old['sha256']==PRODUCER_CODE[name]and file_sha(record_path(station,old))==old['sha256'],'Original numerical source changed')
    require(rule_record()['functions']==payload['current_rules']['functions'],'Current static/sampling rules changed')
    for row in payload['source_proofs']:
        require(file_sha(record_path(station,row))==row['sha256'],'Original source proof bytes changed')
    watched.extend(record_path(station,r)for r in payload['source_proofs'])
    watched.extend(record_path(station,r['producer'])for r in payload['numerical_implementations'].values())
    # Whole-file source identities remain provenance. The runtime rule's two
    # reviewed numerical functions above are the acceptance-relevant portion.
    result=dict(stamp=tuple(stamp(p)for p in dict.fromkeys(watched)),record=saved,path=record(path,station.root.parent,'station_input'),views={})
    station._body_self_equivalence=result
    return result

def resource_reference(station,path,document,robot_id):
    """A current, unchanged actor may retain this original resource's static evidence."""
    path=Path(path);name=path.name
    if name not in CONTAINERS:return None
    allowed=permission(station)
    if allowed is None:return None
    payload=allowed['record']['payload'];_,frames=current_context(station)
    if robot_id not in frames or frames[robot_id]!=payload['approved_robot_frames'].get(robot_id):return None
    descriptor=payload['containers'][name];key=str(path.resolve());state=stamp(path)
    view=allowed['views'].get(key)
    if view is None or view['stamp']!=state:
        require(file_sha(path)==descriptor['source']['sha256'],'Selected resource differs from the registered original: '+name)
        view=dict(stamp=state,last_document=None,qualified_edges={});allowed['views'][key]=view
    if view['last_document']is not document:
        require(digest(document)==descriptor['canonical_document_sha256'],'Parsed resource differs from its original bytes: '+name)
        view['last_document']=document
    return dict(equivalence_id=allowed['record']['equivalence_id'],registration_file=allowed['path']['file'],registration_root='station_input',
        registration_sha256=allowed['path']['sha256'],source_container=name,
        source_container_sha256=descriptor['source']['sha256'],robot_id=robot_id,
        evidence_scope='original_time_invariant_body_and_self_only')

def static_edge(station,path,document,robot_id,edge_key):
    reference=resource_reference(station,path,document,robot_id)
    if reference is None:return None
    original=document['edges'].get(edge_key)
    if original is None or original.get('status')!='passed':return None
    allowed=station._body_self_equivalence;view=allowed['views'][str(Path(path).resolve())]
    if edge_key not in view['qualified_edges']:
        view['qualified_edges'][edge_key]=dict(original,body_self_equivalence_reference=dict(reference,
            original_edge_key=edge_key,original_receipt_sha256=digest(original)))
    return view['qualified_edges'][edge_key]

def qualified_auxiliary_paths(station,path,document):
    if document is None:return []
    if document.get('physical_components')==station.paper_physical_components:return document['paths']
    references={};result=[]
    for original in document['paths']:
        robot=original['robot_id']
        if robot not in references:references[robot]=resource_reference(station,path,document,robot)
        reference=references[robot]
        if reference is not None:
            result.append(dict(original,body_self_equivalence_reference=dict(reference,
                original_air_path_id=original['air_path_id'],original_command_sha256=digest(original))))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--source-backend',type=Path,required=True)
    parser.add_argument('--producer-station',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();workspace=args.workspace.resolve()
    os.environ['ABB_READONLY_WORKSPACE']=str(workspace)
    from route_reuse_components import physical_components
    profile=read(workspace/'abb_planner_release/backend/shared_rail_inputs/profile.json')
    station=SimpleNamespace(root=workspace/'realistic_station_20261104',
        scenario=SimpleNamespace(profile=SimpleNamespace(to_dict=lambda:profile)))
    station.paper_physical_components=physical_components(station.root)
    answer=build_registration(station,args.source_backend,args.producer_station)
    output=registration_path(station)
    if args.execute:
        require(not output.exists(),'Registration already exists; select an explicitly prepared new input workspace')
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(answer,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(equivalence_id=answer['equivalence_id'],registration_file=str(output),written=args.execute,
        approved_robot_ids=sorted(answer['payload']['approved_robot_frames']),new_geometry_queries=0,new_IK_calls=0),ensure_ascii=False))

if __name__=='__main__':main()
