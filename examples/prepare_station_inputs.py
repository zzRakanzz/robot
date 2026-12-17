"""Create a data-only station package from an explicitly registered workspace.

This is an input packaging tool, not a CAD calibration or trajectory verifier.
No executable source, solved route, human-motion answer, or cached acceptance
is copied into the package. Run with --help for the supported input boundary.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

def load(path):
    return json.loads(path.read_text('utf-8-sig'))

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')

def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()

def prepare(args):
    ws = Path(args.workspace).resolve(strict=True)
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError('Output must be a new directory; existing inputs are never overwritten.')
    root = ws / 'realistic_station_20261104'
    backend = ws / 'abb_planner_release/backend'
    source = load(root / 'source/source_station.json')
    ids = [s['segment_id'] for s in source['segments']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Unique nonempty whole-path task IDs required.')
    for task in source['segments']:
        if len(task['nodes']) < 2 or any(len(n['xyz_m']) != 3 or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in n['xyz_m']) for n in task['nodes']):
            raise ValueError('Invalid task coordinates: ' + task['segment_id'])
    execution = load(backend / 'shared_rail_inputs/execution_robots.json')
    scene = load(root / 'station/scene_manifest.json')
    bounds = [v['bbox_m'] for v in scene['vehicle'].values() if isinstance(v, dict) and 'bbox_m' in v]
    if not bounds:
        raise ValueError('Registered vehicle bounding boxes required in scene_manifest.json.')
    vehicle_bounds = [[min(b[0][i] for b in bounds) for i in range(3)],
                      [max(b[1][i] for b in bounds) for i in range(3)]]
    files = set()
    for sub, suffixes in [('cad', {'.json', '.obj'}), ('source', {'.json'})]:
        files.update(p for p in (root / sub).rglob('*') if p.is_file() and p.suffix.lower() in suffixes)
    files.update((root / p) for p in ('station_config.json', 'station/scene_manifest.json', 'station/park_config.json'))
    files.update((ws / 'assets/car_welding/source_processed' / (name + '.npz')) for name in ('frame', 'chassis', 'doors'))
    files.add(backend / 'simulation_contract.json')
    manifest = load(backend / 'shared_rail_inputs/input_manifest.json')
    for record in manifest['files'].values():
        path = (backend / 'shared_rail_inputs' / record['file']).resolve(strict=True)
        if not path.is_relative_to(ws) or digest(path) != record['sha256']:
            raise ValueError('Input file is outside workspace or digest mismatch: ' + record['file'])
        files.add(path)
    overlay_record = source.get('assets', {}).get('glue_overlay')
    overlay = None
    if overlay_record is not None:
        overlay = (ws / overlay_record['path']).resolve(strict=True)
        if not overlay.is_relative_to(ws) or digest(overlay) != overlay_record['sha256']:
            raise ValueError('Glue display reference identity/path mismatch.')
        files.add(overlay)
    # Source MoveL nodes can omit a tool label. Keep their registered RAPID
    # text so the existing parser can resolve that label, never a pose answer.
    for task in source['segments']:
        relative = task.get('source_program_path')
        program = ((ws / relative).resolve() if relative else
                   (overlay.parent / task.get('source_file', '')).resolve() if overlay is not None else None)
        if program is not None and program.is_file():
            if not program.is_relative_to(ws) or digest(program) != task.get('source_sha256'):
                raise ValueError('RAPID source identity/path mismatch: ' + task['segment_id'])
            files.add(program)
        elif any(n.get('tool_symbol') is None for n in task['nodes']):
            raise ValueError('Task has missing tool labels and no registered RAPID file: ' + task['segment_id'])
    visual = Path(args.scene).resolve(strict=True)
    if visual.suffix.lower() != '.glb':
        raise ValueError('A registered GLB of this station is required.')
    # Do not carry source-side precomputed candidate/window evidence as fresh
    # validation. Raw task geometry is kept; the solver rebuilds its evidence.
    files = {p for p in files if p.parent != root / 'source' or p.name == 'source_station.json'}
    for src in sorted(files):
        src = src.resolve(strict=True)
        if not src.is_relative_to(ws):
            raise ValueError('Reference escapes workspace: ' + str(src))
        dst = out / 'workspace' / src.relative_to(ws)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    target_backend = out / 'workspace/abb_planner_release/backend'
    context = dict(schema='registered_station_source/v1',
        world_from_workpiece_m=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        vehicle_bounds_m=vehicle_bounds,
        source_evidence_sha256={'source_tasks': digest(root / 'source/source_station.json'),
            'registered_scene': digest(root / 'station/scene_manifest.json')},
        rail_velocity_epsilon_m_s=0.0)
    context['profile_id'] = sha256(canonical(context)).hexdigest()
    dump(target_backend / 'shared_rail_inputs/source_profile_json.json', context)
    execution['source_task_reference'] = {'source_profile_id': context['profile_id'],
        'source_robot_ids': source.get('source_robot_ids', [r['robot_id'] for r in source['robots']]),
        'original_task_geometry_changed': False}
    for row in execution['robots'].values():
        row['source_reference_robot_id'] = None
    dump(target_backend / 'shared_rail_inputs/execution_robots.json', execution)
    for role, record in manifest['files'].items():
        record['sha256'] = digest((target_backend / 'shared_rail_inputs' / record['file']).resolve(strict=True))
    for obsolete in ('constructed_profile_id', 'previous_profile_for_numeric_comparison_only'):
        manifest.pop(obsolete, None)
    manifest['old_initial_or_clock_qualification_inherited'] = False
    dump(target_backend / 'shared_rail_inputs/input_manifest.json', manifest)
    dump(target_backend / 'paper_algorithm_inputs/scene_task_policy.json',
         {'schema': 'station_task_policy/v1', 'deferred_task_ids': [], 'reason': 'No deferred tasks declared by package preparation.'})
    if args.all_robots:
        config_path = out / 'workspace/realistic_station_20261104/station_config.json'
        config = load(config_path)
        config['paper_execution_ownership_policy'] = {'mode': 'geometry_feasible'}
        dump(config_path, config)
    shutil.copy2(visual, out / 'station.glb')
    dump(out / 'runtime_asset_references.json', {'schema': 'package_local_asset_references/v1',
        'workspace_root': 'workspace', 'station_glb': 'station.glb',
        'station_id': args.station_id, 'vehicle_id': args.vehicle_id, 'display_name': args.name})
    dump(out / 'station_manifest.json', {'schema_version': 'station_package/v1',
        'station_id': args.station_id, 'vehicle_id': args.vehicle_id, 'name': args.name,
        'revision': args.revision, 'runtime_manifest': 'runtime_asset_references.json',
        'units': {'length': 'm', 'angle': 'rad', 'time': 's'},
        'input_scope': 'registered same-model ABB station; variable execution robot count',
        'source_task_count': len(ids), 'execution_robot_count': len(execution['robot_ids']),
        'cached_trajectory_results_included': False,
        'registration_note': 'Coordinates, nozzle datums, rail bounds and initial states are explicit inputs. Packaging does not verify them.'})
    # Both entry points bind the same data tree: the desktop library reads its
    # scene/display manifest, while the Python SDK reads its planning manifest.
    sdk_files = [{'path': p.relative_to(out).as_posix(), 'sha256': digest(p)}
                 for p in sorted(out.rglob('*')) if p.is_file()]
    dump(out / 'station.json', {'schema': 'glueplan_station/v1',
        'station_id': args.station_id, 'backend': 'abb_station',
        'workspace_root': 'workspace',
        'units': {'length': 'm', 'angle': 'rad', 'time': 's'},
        'files': sdk_files})
    inventory = [{'file': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': digest(p)}
                 for p in sorted(out.rglob('*')) if p.is_file()]
    dump(out / 'input_file_inventory.json', {'files': inventory, 'total_files': len(inventory),
        'cached_validation_inherited': False, 'executable_code_included': False})
    print(json.dumps({'output': str(out), 'source_task_count': len(ids),
        'robot_count': len(execution['robot_ids']), 'files': len(inventory)}, ensure_ascii=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('workspace', 'scene', 'output', 'station-id', 'vehicle-id', 'name'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--revision', default='1')
    p.add_argument('--all-robots', action='store_true', help='Evaluate all execution robots; geometry still determines feasibility.')
    prepare(p.parse_args())
