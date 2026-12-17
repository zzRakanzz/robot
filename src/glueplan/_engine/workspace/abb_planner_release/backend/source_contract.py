"""Source station frames, explicitly registered fixed travel and CAD tool datums."""

from dataclasses import replace
from copy import deepcopy
from hashlib import sha256
import json
import os
from math import isfinite
from pathlib import Path


def input_backend():
    """Return the selected station data root; executable code stays packaged."""
    workspace = os.environ.get('ABB_READONLY_WORKSPACE')
    if not workspace:
        raise ValueError('ABB_READONLY_WORKSPACE must be established before loading station inputs')
    return Path(workspace).resolve() / 'abb_planner_release' / 'backend'


def contract_path():
    return input_backend() / 'simulation_contract.json'


def load_contract():
    contract = json.loads(contract_path().read_text(encoding='utf-8'))
    if (contract['rail']['site_travel_m'] <= 0 or contract['tool']['virtual_extension_m'] != .05):
        raise ValueError('Invalid user station simulation contract')
    if contract['workpiece_frame']['world_from_workpiece'] != [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]:
        raise ValueError('A changed workpiece frame must also transform vehicle geometry and source paths.')
    # Preserve the signed historical document, but do not expose its obsolete
    # extended limits and parks as the current physical scene parameters.
    historical = {key: contract['rail'].pop(key) for key in
                  ('planning_e1_bounds_m', 'planning_bounds_scope') if key in contract['rail']}
    if 'runtime_park' in contract:
        historical['runtime_park'] = contract.pop('runtime_park')
    contract['historical_unused_metadata'] = historical
    contract['rail']['active_travel_parameters'] = 'shared_rail_inputs/execution_robots.json'
    return contract


def contract_digest():
    return sha256(contract_path().read_bytes()).hexdigest()


def execution_robot_inputs():
    """Read the single explicit execution set, separate from source RAPID owners."""
    shared=input_backend()/'shared_rail_inputs'
    manifest=json.loads((shared/'input_manifest.json').read_text('utf-8'))
    if manifest.get('schema')!='fixed_abb_execution_product_inputs/v1':
        raise ValueError('Explicit fixed-ABB execution input manifest required')
    workspace=input_backend().parents[1]
    data={}
    for role in ('execution_robots_json','joint_model_json','tool_mount_json'):
        record=manifest['files'][role];path=(shared/record['file']).resolve()
        if not path.is_relative_to(workspace):
            raise ValueError('Execution model reference escapes the selected station workspace')
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=record['sha256']:
            raise ValueError('Execution input SHA mismatch: '+role)
        data[role]=json.loads(raw.decode('utf-8-sig'))
    config=data['execution_robots_json'];model=data['joint_model_json'];mount=data['tool_mount_json']
    if (config.get('schema')!='fixed_abb_execution_robots/v1' or config.get('axis_count')!=7
            or config.get('model_reference')!='fixed_ABB_IRB4400_L10_253'
            or model.get('model')!='ABB IRB4400 L10-253 source assembly'
            or model.get('model')!=config['robot_model_name'] or len(model['joints'])!=6):
        raise ValueError('The current engine supports the registered six-joint ABB plus E1 only')
    ids=config['robot_ids']
    if (not isinstance(ids,list)or not ids or len(ids)!=len(set(ids))
            or any(not isinstance(r,str)or not r or any(not(c.isalnum()or c in '_-')for c in r)for r in ids)
            or set(ids)!=set(config['robots'])):
        raise ValueError('Nonempty unique execution robot identities required')
    if any(config['robots'][r]['initial_tool_symbol']not in mount['variants']for r in ids):
        raise ValueError('Execution initial outlet is not a registered physical F2 outlet')
    asset=config['robot_model_asset'];nodes=asset['source_instance_nodes']
    if (not isinstance(asset['template_node'],str)or not isinstance(nodes,list)or not nodes
            or any(not isinstance(n,str)or not n for n in nodes)or len(nodes)!=len(set(nodes))
            or asset['template_node']not in nodes):
        raise ValueError('Explicit shared ABB model asset template and source instances required')
    return config,model,mount


def station_input_identity(workspace, planning_profile_id, scenario_id):
    """Expose the selected data identity, never the historical example identity."""
    workspace = Path(workspace).resolve()
    result = dict(workspace_root=str(workspace), planning_profile_id=planning_profile_id,
                  scenario_id=scenario_id, station_id=None, manifest_sha256=None)
    selected = os.environ.get('ABB_STATION_MANIFEST')
    if selected:
        path = Path(selected).resolve(); raw = path.read_bytes()
        manifest = json.loads(raw.decode('utf-8-sig'))
        if (manifest.get('runnable') is False or manifest.get('artifact_kind') == 'design_example'
                or not isinstance(manifest.get('workspace_root'), str)
                or (path.parent / manifest['workspace_root']).resolve() != workspace):
            raise ValueError('Selected station manifest does not identify this executable workspace')
        result.update(station_id=manifest.get('station_id'), manifest_sha256=sha256(raw).hexdigest())
    return result


def planning_bounds(robot_id):
    config,_,_=execution_robot_inputs()
    bounds=config['robots'][robot_id]['fixed_e1_interval_m']
    if (len(bounds)!=2 or any(type(v)not in(float,int)or not isfinite(v)for v in bounds)
            or bounds[0]>=bounds[1]):
        raise ValueError('Invalid registered fixed E1 bounds: '+robot_id)
    return tuple(bounds)


def configure_parks(parks):
    config,_,_=execution_robot_inputs();result={}
    for rid in config['robot_ids']:
        item=config['robots'][rid]
        result[rid]=deepcopy(parks[rid])if rid in parks else{}
        result[rid]['source_q']=list(parks[rid]['q'])if rid in parks else None
        result[rid]['q']=list(item['initial_q7'])
        result[rid]['initialization_scope']='explicit execution input; source provenance retained separately'
    return result


def configure_arm(arm, robot_id=None):
    from kinematics import np

    if robot_id is None:
        raise ValueError('The robot id is required for the corrected station-frame adapter.')
    base = world_from_base_zero(robot_id)
    config,_,_=execution_robot_inputs()
    axis=np.asarray(config['robots'][robot_id]['e1_world_displacement_per_m'],dtype=float)
    if not np.allclose(axis[1:], 0., rtol=0, atol=1e-12) or abs(abs(axis[0]) - 1.) > 1e-12:
        raise ValueError('The original arm model requires a rail parallel to world X.')
    return replace(arm, base_zero=base, rail_sign=float(axis[0]),
                   rail_bounds=planning_bounds(robot_id),
                   virtual_extension_m=float(load_contract()['tool']['virtual_extension_m']))


def base_zero_from_workpiece(robot_id):
    from kinematics import np
    base=world_from_base_zero(robot_id);inverse=np.eye(4)
    inverse[:3,:3]=base[:3,:3].T
    inverse[:3,3]=-base[:3,:3].T@base[:3,3]
    return inverse@np.asarray(load_contract()['workpiece_frame']['world_from_workpiece'],dtype=float)


def world_from_base_zero(robot_id):
    from kinematics import np
    config,_,_=execution_robot_inputs()
    return np.asarray(config['robots'][robot_id]['world_from_base_zero_m'],dtype=float)


def effective_source(source):
    """Preserve source tasks; register the separate explicit execution instances."""
    from math import atan2,degrees
    config,model,_=execution_robot_inputs()
    result=deepcopy(source);result['source_robot_ids']=[r['robot_id']for r in source.get('robots',[])]
    result['robots']=[]
    for rid in config['robot_ids']:
        item=config['robots'][rid];matrix=world_from_base_zero(rid)
        result['robots'].append(dict(robot_id=rid,model=model['model'],asset='robot',
            base_zero_xyz_m=matrix[:3,3].tolist(),
            base_zero_yaw_deg=degrees(atan2(matrix[1,0],matrix[0,0])),
            world_from_base_zero_m=matrix.tolist(),
            base_zero_from_workpiece_m=base_zero_from_workpiece(rid).tolist(),
            e1_world_displacement_per_m=list(item['e1_world_displacement_per_m']),
            preview_e1_m=item['initial_q7'][0],
            observed_e1_range_m=item.get('observed_source_e1_bounds_m'),
            source_reference_robot_id=item.get('source_reference_robot_id'),
            frame_source='explicit execution_robots.json, not inferred from task ownership'))
    result['counts']['robot_count']=len(config['robot_ids'])
    result['runtime_frame_contract_sha256']=contract_digest()
    result['execution_robots_source']='shared_rail_inputs/execution_robots.json'
    result['robot_model_asset']=deepcopy(config['robot_model_asset'])
    return result


def pose_fingerprint(station_root):
    """Bind all code/data that affects the corrected pose and exact CAD engine."""
    backend = Path(__file__).parent
    code_station = backend.resolve().parents[1]/'realistic_station_20261104'
    paths = [contract_path(), input_backend()/'shared_rail_inputs/execution_robots.json',
             input_backend()/'shared_rail_inputs/input_manifest.json',
             backend / 'source_contract.py', backend / 'configured_motion.py',
             backend / 'lazy_geometry.py', backend / 'motion.py', backend / 'command_motion.py',
             code_station / 'kinematics.py', code_station / 'geometry.py',
             station_root / 'source/source_station.json', station_root / 'cad/joint_model.json',
             station_root / 'cad/tool_mount.json', station_root / 'station/park_config.json']
    digest = sha256()
    for path in paths:
        if path.name == 'park_config.json' and not path.is_file():
            digest.update(b'no_historical_park_config'); continue
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def includes_all_interval_nodes(reference):
    return reference == 'source_command' and load_contract()['process']['include_move_nodes_inside_interval']


def selectable_tools(source_tool, reference):
    tools = load_contract()['tool']['selectable_symbols'] if reference == 'source_command' else [source_tool]
    return tuple(dict.fromkeys([source_tool, *tools]))


def compatible_legacy(source):
    # Every earlier positive receipt used the opposite transform interpretation
    # and positive base Z. Those poses must never be imported into this frame.
    return False


def frame_definitions(station):
    from kinematics import np, Rotation

    contract = load_contract()
    model = json.loads((station.root / 'cad/joint_model.json').read_text(encoding='utf-8-sig'))
    mount = json.loads((station.root / 'cad/tool_mount.json').read_text(encoding='utf-8-sig'))
    robots = []
    profile = station.scenario.profile.to_dict()
    for robot in station.source['robots']:
        initial = profile['robots'][robot['robot_id']]
        pose = world_from_base_zero(robot['robot_id'])
        inverse = base_zero_from_workpiece(robot['robot_id'])
        robots.append({'robot_id': robot['robot_id'], 'world_from_base_zero_m': pose.tolist(),
                       'base_zero_from_workpiece_m': inverse.tolist(),
                       'e1_world_displacement_per_m': list(initial['e1_world_displacement_per_m']),
                       'observed_source_e1_bounds_m': robot['observed_e1_range_m'],
                       'planning_e1_bounds_m': list(station.planning_bounds_by_robot[robot['robot_id']]),
                       'runtime_park_q': station.parks[robot['robot_id']]['q'] if hasattr(station, 'parks') else None,
                       'runtime_initial_E1_source': initial['initial_E1_origin'],
                       'runtime_initial_six_joint_source': initial['initial_six_joint_origin'],
                       'runtime_initial_reference_note': initial['initial_reference_note'],
                       'controller_home_observed': profile['controller_home_observed'],
                       'site_axis_travel_m': contract['rail']['site_travel_m']})
    flange_z = np.asarray(model['joints'][-1]['axis_xyz'], dtype=float)
    flange_z /= np.linalg.norm(flange_z)
    flange_y = np.array([0., 1., 0.])
    flange_x = np.cross(flange_y, flange_z)
    flange_x /= np.linalg.norm(flange_x)
    flange_y = np.cross(flange_z, flange_x)
    cad_from_flange = np.eye(4)
    cad_from_flange[:3, :3] = np.column_stack((flange_x, flange_y, flange_z))
    cad_from_flange[:3, 3] = model['flange_zero_center_m']
    flange_from_tool_cad = np.linalg.inv(cad_from_flange) @ np.asarray(mount['zero_tool_to_robot_matrix'])
    tools = []
    for name, variant in mount['variants'].items():
        axis = np.asarray(variant['spray_axis_tool_xyz'], dtype=float)
        axis /= np.linalg.norm(axis)
        point = np.asarray(variant['physical_tip_tool_m'], dtype=float)
        physical = flange_from_tool_cad[:3, :3] @ point + flange_from_tool_cad[:3, 3]
        direction = flange_from_tool_cad[:3, :3] @ axis
        virtual = physical + contract['tool']['virtual_extension_m'] * direction
        x = np.array([1., 0., 0.]) - axis[0] * axis
        if np.linalg.norm(x) < 1e-8:
            x = np.array([0., 1., 0.]) - axis[1] * axis
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        rotation = flange_from_tool_cad[:3, :3] @ np.column_stack((x, y, axis))
        xyzw = Rotation.from_matrix(rotation).as_quat()
        tools.append({'tool_symbol': name, 'physical_tip_in_flange_m': physical.tolist(),
                      'spray_axis_in_flange': direction.tolist(), 'virtual_tcp_in_flange_m': virtual.tolist(),
                      'virtual_tcp_orientation_wxyz': xyzw[[3,0,1,2]].tolist(),
                      'physical_tip_in_tool_cad_m': point.tolist(), 'spray_axis_in_tool_cad': axis.tolist(),
                      'inclination_to_rod_deg': float(np.degrees(np.arccos(np.clip(axis[2], -1., 1.)))),
                      'virtual_extension_m': contract['tool']['virtual_extension_m'],
                      'definition_source': 'CAD measurement with declared flange and TCP roll conventions'})
    return {'schema_version': 1, 'contract_sha256': contract_digest(), 'contract': contract,
            'units': {'translation': 'm', 'rotation': 'quaternion_wxyz or homogeneous matrix'},
            'robots': robots, 'tools': tools,
            'cad_from_flange_zero_m': cad_from_flange.tolist(),
            'flange_from_tool_cad_m': flange_from_tool_cad.tolist()}
