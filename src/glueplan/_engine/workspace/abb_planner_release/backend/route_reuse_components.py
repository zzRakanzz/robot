"""Separate physical geometry identity from each source task definition."""
from pathlib import Path
from hashlib import sha256
import json
from source_contract import input_backend, execution_robot_inputs

def geometry_asset_hashes(station_root):
    """Identify the actual CAD inputs loaded by the distance engine."""
    root=Path(station_root)
    files=[*sorted((root/'cad/meshes').glob('*.obj')),
        *(root.parent/'assets/car_welding/source_processed'/f'{name}.npz' for name in ('frame','chassis','doors'))]
    result={}
    for path in files:
        digest=sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        result[path.relative_to(root.parent).as_posix()]=digest.hexdigest()
    return result

def physical_components(station_root,backend=None):
    root=Path(station_root);backend=Path(backend) if backend is not None else input_backend()
    code_station=Path(__file__).resolve().parents[2]/'realistic_station_20261104'
    source=json.loads((root/'source/source_station.json').read_text('utf-8-sig'))
    contract=json.loads((backend/'simulation_contract.json').read_text('utf-8-sig'))
    execution,_,_=execution_robot_inputs()
    return dict(schema='source_physical_components/v2',
        loaded_geometry_assets=geometry_asset_hashes(root),
        declared_geometry_assets={name:source['assets'][name]['sha256']for name in
            ('robot','nozzle_obj','nozzle_step','body','doors','chassis')},
        workpiece_frame=contract['workpiece_frame'],
        robot_frames={r:{k:execution['robots'][r][k]for k in
            ('world_from_base_zero_m','e1_world_displacement_per_m')}for r in execution['robot_ids']},
        execution_model_reference=execution['model_reference'],execution_axis_count=execution['axis_count'],
        rail_axis=contract['rail']['axis_in_robot_base_zero'],virtual_tool=contract['tool'],
        cad_models={name:json.loads((root/'cad'/name).read_text('utf-8-sig'))for name in('joint_model.json','tool_mount.json')},
        physical_code={name:sha256((code_station/name).read_bytes()).hexdigest()for name in('kinematics.py','geometry.py')})

def task_reference(segment):
    return dict(nodes=segment['nodes'],explicit_spray_axis=segment.get('explicit_spray_axis'))

def task_references(source):
    return {segment['segment_id']:task_reference(segment)for segment in source['segments']}

def deferred_tasks():
    path=input_backend()/'paper_algorithm_inputs'/'scene_task_policy.json'
    return set(json.loads(path.read_text('utf-8'))['deferred_task_ids']) if path.is_file() else set()
