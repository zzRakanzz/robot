"""Offline JSONL bridge for ABB allocation and geometry-only route planning."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from math import acos, ceil, degrees, dist, isfinite, sqrt
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4

from allocation import ALGORITHMS as BASE_ALGORITHMS, RESEARCH_ALGORITHMS, assign, catalog as allocation_catalog
ALGORITHMS = {**BASE_ALGORITHMS, **RESEARCH_ALGORITHMS}
from evidence import (PHASES, SCENARIOS, SCENARIO_SHIFTS_M, TICK_S, WARNING_M, durations, eligible,
                      local_candidate, pair_samples, prepared_routes, schedule, sha256_file, unchecked_pairs,
                      validate_park_receipt)
from replay_session import ReplaySession
from cooperative_registry import DEFAULT_PLANNER, catalog as cooperative_algorithms, resolve as resolve_planner
from source_contract import (compatible_legacy, contract_digest, includes_all_interval_nodes, load_contract,
                             selectable_tools, configure_arm, effective_source,
                             frame_definitions, pose_fingerprint, world_from_base_zero)
from source_contract import configure_parks, input_backend
from station_scenario import StationScenario


MESSAGES = {
    'SOURCE_DEFINITION_REVIEW': '源开胶到关胶区间包含额外非涂胶运动、工具切换、未登记工具或零长度，需先确认工艺定义。',
    'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED': '源指令胶路与所附 PVC 网格的距离超出 3 mm。需核对工件坐标系和 TCP 标定。',
    'NO_FULL_ROUTE_WITHIN_SEARCH_BUDGET': '已搜索的七轴起点与姿态未找到满足全程约束的解，可继续扩大搜索。',
    'TOOL_PARK_NOT_VERIFIED': '本次几何检查未能确认该停驻构型满足阈值。',
    'SCENARIO_NOT_CERTIFIED': '已有几何候选，所选车身位置场景下的安全或涂胶位置约束仍待核验。',
    'NOT_YET_CHECKED': '完整进场、涂胶和退出路线仍待七轴搜索。',
    'NO_OWNER_ASSIGNED': '原分配批次未给该胶路指定机械臂。',
    'ASSIGNED_OWNER_NO_VERIFIED_ROUTE': '其他机械臂已有核验轨迹，当前分配的机械臂仍缺少满足本批条件的完整轨迹。',
    'ASSIGNED_OWNER_NOT_CHECKED': '当前分配的机械臂在本批条件下还没有完整轨迹证据。',
    'NO_SCHEDULE': '已获得几何候选，调度搜索未得到完整的已核验子集计划。',
    'UNVERIFIED_PARK_CONTRACT': '当前源参考初态尚未完成净距核验；分配为估算，完整路线待验证。',
}
PREPARED_E1_ROUNDING_M = .0001
PROCESS_REFERENCES = {
    'pvc_surface': {'id': 'pvc_surface', 'name': 'PVC 表面对照',
                    'description': '同时要求源胶路与所附 PVC 网格保持 3 mm 以内的对齐。'},
    'source_command': {'id': 'source_command', 'name': '源程序点位',
                       'description': '按原 RAPID 点位核验虚拟 TCP；喷射方向假设单独记录，PVC 距离供对照。'},
}


class RequestError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def io_path(path):
    path = Path(path)
    if os.name != 'nt':
        return path
    value = str(path.absolute())
    if value.startswith('\\\\?\\'):
        return path
    return Path('\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value)


def read(path):
    return json.loads(io_path(path).read_text(encoding='utf-8-sig'))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def route_digest(route):
    return sha256(json.dumps(route, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    path = io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'{path.name}.{uuid4().hex}.tmp'
    try:
        tmp.write_text(encoded(value), encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def csv_text(headers, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, headers, extrasaction='ignore', lineterminator='\r\n')
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff' + stream.getvalue()


class Station:
    def __init__(self, workspace, results_dir, process_reference='pvc_surface', *, shared_resources=None, scenario=None):
        workspace = Path(workspace).resolve()
        if workspace != input_backend().parents[1]:
            raise ValueError('Station workspace differs from ABB_READONLY_WORKSPACE')
        if not isinstance(process_reference, str) or process_reference not in PROCESS_REFERENCES:
            raise RequestError('BAD_PROCESS_REFERENCE', '工艺参考模式无效。')
        self.process_reference = process_reference
        self.shared_resources = {} if shared_resources is None else shared_resources
        self.root = workspace / 'realistic_station_20261104'
        self.input_root = input_backend()
        self.results_dir = results_dir
        code_station = Path(__file__).resolve().parents[2] / 'realistic_station_20261104'
        sys.path.insert(0, str(code_station))
        self.original_source = read(self.root / 'source/source_station.json')
        self.source = effective_source(self.original_source)
        self.simulation_contract = load_contract()
        self.simulation_contract_sha256 = contract_digest()
        from route_reuse_components import physical_components
        self.paper_physical_components=physical_components(self.root)
        self.pose_fingerprint = pose_fingerprint(self.root)
        self.legacy_evidence_compatible = compatible_legacy(self.source)
        self.config = read(self.root / 'station_config.json')
        self.scenario = scenario or StationScenario.load(self.config,directory=self.input_root/'scenario_inputs',physical_inputs=self.paper_physical_components)
        if self.scenario.record.get('physical_inputs')!=self.paper_physical_components:
            raise ValueError('实际车身或机械臂文件已改变，请重新载入当前工站。')
        self.pose_fingerprint = sha256((self.pose_fingerprint + self.scenario.scenario_id).encode()).hexdigest()
        park_file = self.root / 'station/park_config.json'
        self.parks = read(park_file) if park_file.is_file() else {}
        self.parks = self.parks.get('robots', self.parks)
        self.parks = self.scenario.parks(self.parks)
        self.robots = {r['robot_id']: r for r in self.source['robots']}
        self.planning_bounds_by_robot = self.scenario.bounds()
        self.seams = {r['segment_id']: r for r in self.source['segments']}
        supplemental = self.root / 'source/supplemental_window_seams.json'
        for s in read(supplemental)['seams'] if supplemental.is_file() else ():
            nodes = [{'xyz_m': p['surface_xyz_m'], 'e1_m': 0., 'tool_symbol': 'ECCO_0_50_NEW'} for p in s['samples']]
            self.seams[s['seam_id']] = {'segment_id': s['seam_id'], 'nodes': nodes, 'supplementary': True,
                                       'portal_id': s['portal_id'], 'explicit_spray_axis': s['spray_axis_world_xyz']}
        self.tool_variants = read(self.root / 'cad/tool_mount.json')['variants']
        self.tools = set(self.tool_variants)
        verification_file = self.root / 'station/park_verification.json'
        receipt = read(verification_file) if verification_file.is_file() else None
        overlay_asset = self.source['assets'].get('glue_overlay')
        overlay_sha = sha256_file(workspace / overlay_asset['path']) if overlay_asset else None
        if overlay_asset and overlay_sha != overlay_asset['sha256']:
            raise ValueError('Declared process surface overlay SHA mismatch')
        if process_reference == 'pvc_surface' and overlay_asset is None:
            raise ValueError('PVC surface reference requires an explicitly registered process-surface mesh; use XYZ source_command otherwise')
        self.geometry_inputs_valid = bool(receipt is not None and park_file.is_file()
            and overlay_asset is not None and validate_park_receipt(self.root, receipt))
        self.park_valid = False
        self.park_receipt = None
        park_path = self.input_root/'frame_park_evidence.json'
        if self.geometry_inputs_valid and park_path.is_file():
            current_park = read(park_path)
            if self.current_park_valid(current_park, receipt['geometry']):
                self.park_valid, self.park_receipt = True, current_park
        self.prepared, self.prepared_pairs = prepared_routes(self.root, read, self.parks,
            park_verified=self.park_valid and self.legacy_evidence_compatible)
        if not self.legacy_evidence_compatible:
            self.prepared, self.prepared_pairs = {}, []
        signature = sha256()
        for name in ('source/source_station.json', 'station/scene_manifest.json', 'station/park_config.json',
                     'station_config.json', 'source/supplemental_window_seams.json', 'source/window_portals.json',
                     'station/park_verification.json'):
            path = self.root / name
            signature.update(name.encode('utf-8'))
            signature.update(path.read_bytes() if path.is_file() else b'optional_evidence_absent')
        signature.update(encoded(overlay_sha).encode('utf-8'))
        signature.update(encoded(self.paper_physical_components).encode('utf-8'))
        self.scene_id = 'abb_closed_' + signature.hexdigest()[:24]
        self.strict_scene_id = self.scene_id
        self.shared_resources = self.shared_resources.setdefault(self.strict_scene_id + '_' + self.pose_fingerprint, {})
        self.alignment = {}
        path = self.input_root/'alignment.json'
        if path.is_file():
            receipt = read(path)
            if (receipt.get('source_sha256') == sha256_file(self.root / 'source/source_station.json')
                    and receipt.get('overlay_sha256') == overlay_sha
                    and receipt.get('position_threshold_m') == .003 and receipt.get('sample_step_m') == .010):
                self.alignment = receipt
        motion_id = sha256_file(Path(__file__).with_name('motion.py'))[:16]
        self.search_version = self.scene_id + '_' + motion_id
        self.strict_search_version = self.search_version
        self.legacy_strict_search_version = self.search_version
        command_id = sha256_file(Path(__file__).with_name('command_motion.py'))
        command_scene = self.strict_scene_id + '\nsource_command\n' + command_id
        legacy_command_scene = 'abb_source_command_' + sha256(command_scene.encode()).hexdigest()[:24]
        self.legacy_command_search_version = legacy_command_scene + '_' + motion_id + '_' + command_id[:16]
        if process_reference == 'source_command':
            self.scene_id = legacy_command_scene
        self.legacy_reference_search_version = (self.legacy_command_search_version if process_reference == 'source_command'
                                                else self.legacy_strict_search_version)
        configured_id = sha256_file(Path(__file__).with_name('configured_motion.py'))
        configured_scene = '\n'.join((self.scene_id, self.simulation_contract_sha256, configured_id, self.pose_fingerprint))
        self.scene_id = 'abb_sim_' + sha256(configured_scene.encode()).hexdigest()[:24]
        self.search_version = self.scene_id + '_' + motion_id + '_' + configured_id[:16]
        self.search_dir = self.results_dir / 'route_evidence' / self.search_version
        self.pair_search_dir = self.results_dir / 'pair_evidence' / self.search_version
        self.attempts = {}
        self.planner = None
        self.replay = ReplaySession(self, read, save)
        if self.scenario.initial_geometry_verified:
            self.park_valid = True
            self.scenario_initial_proof_id = self.scenario.scenario_id
            self.park_receipt = self.scenario.initial_evidence
        if self.park_valid:
            self.load_cached()

    def current_park_valid(self, receipt, geometry_metadata):
        if (receipt.get('passed') is not True or receipt.get('pose_fingerprint') != self.pose_fingerprint
                or receipt.get('simulation_contract_sha256') != self.simulation_contract_sha256
                or receipt.get('geometry_metadata') != geometry_metadata
                or set(receipt.get('by_robot', {})) != set(self.robots)):
            return False
        for row in receipt['by_robot'].values():
            if set(row.get('by_scenario', {})) != set(SCENARIOS):
                return False
            for measurement in row['by_scenario'].values():
                values = (measurement.get('external_m', -1.), measurement.get('self_m', -1.))
                if (not all(isinstance(v, (int, float)) and isfinite(v) for v in values)
                        or values[0] < .010 or values[1] < .001 or measurement.get('intersecting')):
                    return False
        return True

    def load_cached(self):
        bundles = []
        for name in ('expansion.json', 'four_arm_evidence.json'):
            path = self.input_root/name
            if path.is_file():
                record = read(path)
                if self.legacy_evidence_compatible and record.get('search_version') == self.legacy_strict_search_version:
                    bundles.append((record, True))
        for name in ('command_evidence.json', 'frame_route_evidence.json'):
            command_path = self.input_root/name
            if self.process_reference == 'source_command' and command_path.is_file():
                record = read(command_path)
                if self.command_evidence_valid(record):
                    bundles.append((record, False))
        for record, positive_only in bundles:
            for item in record.get('attempts', []):
                if not positive_only or item.get('mode') is not None:
                    self.accept_attempt(item)
        versions = []
        if self.legacy_evidence_compatible:
            versions.append((self.legacy_strict_search_version, True))
            if self.process_reference == 'source_command':
                versions.append((self.legacy_command_search_version, True))
        versions.append((self.search_version, False))
        for version, positive_only in versions:
            directory = self.results_dir / 'route_evidence' / version
            for path in sorted(directory.glob('*.json')):
                try:
                    item = read(path)
                    if item.get('search_version') == version and (not positive_only or item.get('mode') is not None):
                        self.accept_attempt(item)
                except (OSError, ValueError, KeyError, TypeError):
                    print(f'Ignored invalid route cache: {path.name}', file=sys.stderr)
        hashes = {key: route_digest(route) for key, (_, route, _) in self.routes().items()}
        existing = {frozenset((pair['a'], pair['b'])) for pair in self.prepared_pairs}

        def import_pair(pair, expected_hashes):
            keys = frozenset((pair['a'], pair['b']))
            if (len(keys) == 2 and keys not in existing and keys <= hashes.keys()
                    and all(expected_hashes.get(key) == hashes[key] for key in keys)):
                self.prepared_pairs.append(pair)
                existing.add(keys)

        for record, _ in bundles:
            for pair in record.get('pair_certificates', []):
                import_pair(pair, record.get('route_sha256', {}))
        for version, _ in versions:
            directory = self.results_dir / 'pair_evidence' / version
            for path in sorted(directory.glob('*.json')):
                try:
                    row = read(path)
                    import_pair(row['certificate'], row['route_sha256'])
                except (OSError, ValueError, KeyError, TypeError):
                    print(f'Ignored invalid pair cache: {path.name}', file=sys.stderr)

    def command_evidence_valid(self, bundle):
        allowed_versions = {self.search_version}
        if self.legacy_evidence_compatible:
            allowed_versions.add(self.legacy_command_search_version)
        if (bundle.get('process_reference') != 'source_command' or bundle.get('search_version') not in allowed_versions
                or self.process_reference != 'source_command'):
            return False
        report = bundle.get('independent_verification', {})
        code_workspace = Path(__file__).resolve().parents[2]
        def bound_path(name):
            return (code_workspace if name.endswith('.py') else self.root.parent)/name
        files = ('realistic_station_20261104/source/source_station.json', 'realistic_station_20261104/geometry.py',
                 'realistic_station_20261104/kinematics.py', 'realistic_station_20261104/cad/joint_model.json',
                 'realistic_station_20261104/cad/tool_mount.json', 'realistic_station_20261104/station/park_config.json',
                 'realistic_station_20261104/station_config.json', 'abb_planner_release/backend/motion.py',
                 'abb_planner_release/backend/command_motion.py')
        if bundle.get('search_version') == self.search_version:
            pose_files = (*files, 'abb_planner_release/backend/simulation_contract.json',
                          'abb_planner_release/backend/source_contract.py',
                          'abb_planner_release/backend/configured_motion.py',
                          'abb_planner_release/backend/lazy_geometry.py',
                          'abb_planner_release/backend/recovery.py',
                          'abb_planner_release/backend/frame_park_evidence.json')
            pose_hashes = report.get('pose_input_hashes', {})
            if (bundle.get('pose_fingerprint') != self.pose_fingerprint
                    or report.get('pose_fingerprint') != self.pose_fingerprint
                    or report.get('simulation_contract_sha256') != self.simulation_contract_sha256
                    or report.get('scene_id') != self.scene_id or report.get('search_version') != self.search_version
                    or set(pose_hashes) != set(pose_files)
                    or any(sha256_file(bound_path(path)) != pose_hashes[path] for path in pose_files)):
                return False
        hashes = report.get('source_hashes', {})
        if (not report.get('passed') or report.get('geometry_cap_m') != .05 or report.get('sample_step_s') != .05
                or set(hashes) != set(files) or any(sha256_file(bound_path(path)) != hashes[path] for path in files)):
            return False
        current = read(self.root / 'station/park_verification.json')['geometry']
        measured = report.get('geometry_metadata', {})
        for group in ('cad', 'vehicle'):
            if measured.get(group) != current[group]:
                return False
        independent = {(r['seam_id'], r['robot_id'], r['route_sha256']): r for r in report.get('routes', [])}
        attempts = bundle.get('attempts', [])
        if not attempts:
            return False
        for attempt in attempts:
            route = attempt.get('mode')
            if route is None or attempt.get('process_reference') != 'source_command':
                return False
            digest = route_digest(route)
            row = independent.get((attempt.get('seam_id'), attempt.get('robot_id'), digest))
            cid = self.candidate_id(attempt)
            if (row is None or not row.get('passed') or row.get('violations') or row.get('process_samples', 0) < 1
                    or bundle.get('route_sha256', {}).get(cid) != digest):
                return False
            lower_bounds = [row.get('minimum_self_m', -1.) / .001, row.get('minimum_robot_pair_m', -1.) / .010]
            lower_bounds.extend(value / .010 for value in row.get('minimum_vehicle_m', {}).values())
            errors = [row.get('maximum_command_path_error_m', float('inf')) / .0015,
                      row.get('maximum_axis_error_deg', float('inf')) / 3.,
                      row.get('maximum_virtual_offset_error_m', float('inf')) / 1e-7]
            shifted = row.get('maximum_command_path_error_by_body_shift_m', {})
            if set(shifted) != {'nominal', 'y_plus_1mm', 'y_minus_1mm'}:
                return False
            errors.extend(value / .0015 for value in shifted.values())
            if (set(row.get('minimum_vehicle_m', {})) != set(shifted)
                    or any(not isfinite(v) or v < 1. for v in lower_bounds)
                    or any(not isfinite(v) or v < 0. or v > 1. for v in errors)):
                return False
        return True

    def accept_attempt(self, item):
        seam_id, robot_id = item['seam_id'], item['robot_id']
        if seam_id not in self.seams or robot_id not in self.robots:
            return
        route = item['mode']
        if route is not None and item.get('simulation_contract_sha256') != self.simulation_contract_sha256:
            return
        if item.get('simulation_contract_sha256', self.simulation_contract_sha256) != self.simulation_contract_sha256:
            return
        if self.process_reference == 'pvc_surface' and (item.get('process_reference') == 'source_command'
                or route is not None and route.get('reference_basis') == 'unaltered_RAPID_command_coordinates_in_declared_vehicle_frame'):
            return
        if route is not None:
            park = self.parks[robot_id]['q']
            expected_tool = self.seams[seam_id]['nodes'][0].get('tool_symbol')
            lo, hi = self.planning_bounds_by_robot[robot_id]
            if route.get('simulation_contract_id') != self.simulation_contract_sha256:
                return
            if (route['segment_id'] != seam_id or route['robot_id'] != robot_id
                    or route['tool_symbol'] not in selectable_tools(expected_tool, self.process_reference)
                    or item.get('selected_tool_symbol', route['tool_symbol']) != route['tool_symbol']
                    or route['phases']['approach']['q'][0] != park or route['phases']['exit']['q'][-1] != park
                    or not all(isfinite(value) and value >= 0. for value in durations(route).values())
                    or route['phases']['dispense']['t_s'][-1] <= 0):
                return
            for phase in PHASES:
                q, times = (route['phases'][phase][k] for k in ('q', 't_s'))
                if (not q or len(q) != len(times) or times[0] != 0. or any(not isfinite(x) for x in times)
                        or any(a >= b for a, b in zip(times, times[1:]))
                        or any(len(row) != 7 or not all(isfinite(x) for x in row) or not lo <= row[0] <= hi for row in q)):
                    return
            if any(route['phases'][a]['q'][-1] != route['phases'][b]['q'][0] for a, b in zip(PHASES, PHASES[1:])):
                return
        selected_tool = item.get('selected_tool_symbol') or (route or {}).get('tool_symbol') or self.seams[seam_id]['nodes'][0].get('tool_symbol')
        key = self.attempt_key(seam_id, robot_id, item.get('window_only', False), item.get('depth', 0), selected_tool)
        if route is None and self.attempts.get(key, {}).get('mode') is not None:
            return
        self.attempts[key] = item

    def bad_definition(self, seam):
        nodes = seam['nodes']
        if includes_all_interval_nodes(self.process_reference) and any(n.get('tool_symbol') is None for n in nodes):
            from source_interval_metadata import normalized_interval

            try:
                normalized, _ = normalized_interval(seam, self.source, self.root.parent)
                nodes = normalized['nodes']
            except (OSError, ValueError, KeyError):
                return True
        tools = {n.get('tool_symbol') for n in nodes}
        return (len(tools) != 1 or not tools <= self.tools
                or seam.get('contains_move_inside_on_off') and not includes_all_interval_nodes(self.process_reference)
                or len(nodes) < 2 or self.length(seam) <= 0.)

    @staticmethod
    def length(seam):
        p = [n['xyz_m'] for n in seam['nodes']]
        return sum(dist(a, b) for a, b in zip(p, p[1:]))

    def routes(self, *, window_only=False):
        rows = {k: v for k, v in self.prepared.items() if (not window_only or v[1]['access'] == 'window')
                and self.rail_excess(v[1]) <= PREPARED_E1_ROUNDING_M}
        for key, item in self.attempts.items():
            seam_id, robot_id, window, depth = key[:4]
            route = item['mode']
            if route is None or (window_only and route['access'] != 'window'):
                continue
            candidate_id = self.candidate_id(item)
            rows[candidate_id] = local_candidate(candidate_id, route), route, 'abb_backend_search'
        return rows

    def rail_excess(self, route, *, observed=False):
        lo, hi = (self.robots[route['robot_id']]['observed_e1_range_m'] if observed
                  else self.planning_bounds_by_robot[route['robot_id']])
        return max(max(lo - q[0], q[0] - hi, 0.) for phase in route['phases'].values() for q in phase['q'])

    def attempts_for(self, seam_id, robot_id=None, *, window_only=False):
        return [item for key, item in self.attempts.items()
                if key[0] == seam_id and (robot_id is None or key[1] == robot_id) and (not window_only or key[2])]

    def attempt_key(self, seam_id, robot_id, window, depth, tool_symbol):
        original = self.seams[seam_id]['nodes'][0].get('tool_symbol')
        base = (seam_id, robot_id, window, depth)
        return base if tool_symbol == original else (*base, tool_symbol)

    def candidate_id(self, item):
        sid, rid = item['seam_id'], item['robot_id']
        original = self.seams[sid]['nodes'][0].get('tool_symbol')
        tool = item.get('selected_tool_symbol') or (item.get('mode') or {}).get('tool_symbol') or original
        base = f'{sid}.{rid}.7d-{int(item.get("window_only", False))}-{item.get("depth", 0)}'
        return base if tool == original else base + '.tool-' + re.sub(r'[^A-Za-z0-9_-]', '_', tool)

    def seam_reason(self, seam_id, robot_id=None, *, window_only=False):
        if self.bad_definition(self.seams[seam_id]):
            return 'SOURCE_DEFINITION_REVIEW'
        if not self.park_valid:
            return 'UNVERIFIED_PARK_CONTRACT'
        aligned = self.alignment.get('source_seams', {}).get(seam_id)
        if self.process_reference == 'pvc_surface' and aligned and not aligned['within_3mm']:
            return 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED'
        attempts = self.attempts_for(seam_id, robot_id, window_only=window_only)
        if self.process_reference == 'pvc_surface' and attempts and any(
                r['detail'].get('reason') == 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED' for r in attempts):
            return 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED'
        if attempts and any(r['mode'] is not None for r in attempts):
            return 'SCENARIO_NOT_CERTIFIED'
        if attempts and all(r['detail'].get('reason') == 'TOOL_PARK_NOT_VERIFIED' for r in attempts):
            return 'TOOL_PARK_NOT_VERIFIED'
        if attempts:
            return 'NO_FULL_ROUTE_WITHIN_SEARCH_BUDGET'
        return 'NOT_YET_CHECKED'

    def catalog(self):
        rows = self.routes()
        seams = []
        for sid, seam in self.seams.items():
            certified = sorted({c['robot_id'] for c, _, _ in rows.values() if c['seam_id'] == sid and eligible(c, 'robust')})
            nominal = sorted({c['robot_id'] for c, _, _ in rows.values() if c['seam_id'] == sid and eligible(c, 'nominal')})
            window_certified = sorted({c['robot_id'] for c, route, _ in rows.values()
                                       if c['seam_id'] == sid and route['access'] == 'window' and eligible(c, 'robust')})
            window_nominal = sorted({c['robot_id'] for c, route, _ in rows.values()
                                     if c['seam_id'] == sid and route['access'] == 'window' and eligible(c, 'nominal')})
            reason = self.seam_reason(sid)
            status = 'certified_candidate' if certified else ('source_definition_review' if reason == 'SOURCE_DEFINITION_REVIEW'
                    else 'search_incomplete' if reason != 'NOT_YET_CHECKED' else 'unverified')
            seams.append({'seam_id': sid, 'kind': 'supplementary' if seam.get('supplementary') else 'source',
                          'source_robot_id': seam.get('source_robot_id'), 'points_m': [n['xyz_m'] for n in seam['nodes']],
                          'source_tool_symbol': seam['nodes'][0].get('tool_symbol'),
                          'selectable_tool_symbols': list(selectable_tools(seam['nodes'][0].get('tool_symbol'), self.process_reference)),
                          'length_m': self.length(seam), 'status': status, 'reason': None if certified else MESSAGES[reason],
                          'reason_code': None if certified else reason, 'certified_robot_ids': certified,
                          'nominal_robot_ids': nominal, 'portal_id': seam.get('portal_id'),
                          'window_certified_robot_ids': window_certified, 'window_nominal_robot_ids': window_nominal,
                          'source_bead_symbols': sorted({n['bead_symbol'] for n in seam['nodes'] if n.get('bead_symbol')}),
                          'source_contains_move_inside_on_off': bool(seam.get('contains_move_inside_on_off')),
                          'whole_on_off_sequence_including_move_l': includes_all_interval_nodes(self.process_reference),
                          'bead_width_m': None,
                          'source_overlay_alignment': self.alignment.get('source_seams', {}).get(sid)})
        robots = [{k: r[k] for k in ('robot_id', 'model', 'base_zero_xyz_m', 'base_zero_yaw_deg', 'preview_e1_m',
                                   'world_from_base_zero_m', 'base_zero_from_workpiece_m')}
                  | {'e1_bounds_m': list(self.planning_bounds_by_robot[r['robot_id']]),
                     'planning_e1_bounds_m': list(self.planning_bounds_by_robot[r['robot_id']]),
                     'observed_e1_bounds_m': r['observed_e1_range_m'],
                     'site_axis_travel_m': self.simulation_contract['rail']['site_travel_m'],
                     'park_q': self.parks[r['robot_id']]['q'],
                     'source_park_q': self.parks[r['robot_id']].get('source_q'),
                     'preview_world_from_base_m': self.preview_base(r)}
                  for r in self.robots.values()]
        source_count = sum(s['kind'] == 'source' for s in seams)
        from dynamic_playback import model_data
        initial_kinematics, initial_robots = model_data(self, self.tools)
        cross_index = self.input_root/'cross_side_data'/'index.json'
        cross_release = read(cross_index) if cross_index.is_file() else {}
        cross_profiles = cross_release.get('profiles',{})
        from cross_side_batch import MULTI_ENTRY, checked_file, published_multi_entry
        cross_windows={}
        if cross_release.get('metadata_sha256'):
            cross_metadata=checked_file(cross_index.parent,cross_release.get('metadata','metadata.json'),cross_release['metadata_sha256'])
            cross_windows=read(cross_metadata).get('windows',{})
        fixture_path = self.input_root/'warning_fixture.json'
        fixture = read(fixture_path) if fixture_path.is_file() else None
        if fixture and (fixture.get('pose_fingerprint') != self.pose_fingerprint or fixture.get('scene_id') != self.scene_id):
            fixture = None
        from source_contract import station_input_identity
        identity = station_input_identity(self.workspace if hasattr(self,'workspace') else self.root.parent,
            self.scenario.profile.profile_id, self.scenario.scenario_id)
        return {'scene_id': self.scene_id, 'process_reference': self.process_reference,
                'station_input_identity': identity,
                'cross_side_variants_by_profile': {key: [v for v,entry in data['variants'].items()
                    if v != MULTI_ENTRY or published_multi_entry(cross_index.parent,key,entry)] for key,data in cross_profiles.items()},
                'cross_side_windows': cross_windows,
                'cross_side_rail_bounds_by_profile': {key: data['rail_bounds_m'] for key, data in cross_profiles.items()},
                'four_glue_excerpt_ready': (cross_index.parent/'field_excerpt.json.gz').is_file(),
                'warning_fixture': fixture,
                'display_initial_pose': {'kinematics': initial_kinematics, 'robots': initial_robots},
                'simulation_contract_sha256': self.simulation_contract_sha256,
                'simulation_contract': self.simulation_contract,
                'pose_fingerprint': self.pose_fingerprint,
                'source_frame_definition': frame_definitions(self),
                'process_reference_options': list(PROCESS_REFERENCES.values()), 'robots': robots, 'seams': seams,
                'counts': {'source': source_count, 'supplementary': len(seams) - source_count},
                'robot_model_asset': self.source['robot_model_asset'],
                'allocation_algorithms': allocation_catalog(len(self.robots)),
                'cooperative_planning_algorithms': [*cooperative_algorithms(), {
                    'id':'cross_side_reachability','name':'跨侧可达性驱动的四机协同规划','enabled':True,
                    'description':'本文研究原型，在固定导轨工况下比较同侧及跨侧完整路线，结合七轴转场和共同时间表复核穿窗、沿胶与退出。',
                    'method_origin':'project_research_prototype','paper_role':'research_candidate'}],
                'cooperative_planning': {
                    'id': 'side_priority_time_reservation', 'name': '分侧优先级时间预约协同规划',
                    'validation_mode': 'cooperative', 'requires_allocation': True,
                    'reuses_verified_full_routes': True, 'changes_process_geometry': False,
                    'continuous_time_guarantee': False},
                'source_overlay_alignment_summary': self.alignment.get('summary'),
                'constraints': {**self.config, 'e1_world_displacement_per_m_by_robot': {r:list(item['e1_world_displacement_per_m'])for r,item in self.robots.items()},
                                'rail_sign_by_robot': {r:item['e1_world_displacement_per_m'][0]for r,item in self.robots.items()},
                                'rail_limits_source': self.scenario.profile.to_dict()['travel_domains_source'],
                                'planning_e1_bounds_by_robot': {r: list(b) for r, b in self.planning_bounds_by_robot.items()},
                                'site_axis_travel_m': self.simulation_contract['rail']['site_travel_m'],
                                'legacy_positive_evidence_compatible': self.legacy_evidence_compatible,
                                'prepared_source_e1_rounding_allowance_m': PREPARED_E1_ROUNDING_M,
                                'robust_scenario_vehicle_translation_m': SCENARIO_SHIFTS_M,
                                'park_verified': self.park_valid, 'geometry_inputs_verified': self.geometry_inputs_valid,
                                'legacy_pose_evidence_compatible': False, 'geometry_method': 'sampled_geometry',
                                'process_reference': self.process_reference,
                                'pvc_distance_role': 'admission_within_3mm' if self.process_reference == 'pvc_surface' else 'diagnostic',
                                'real_motion': False}}

    def preview_base(self, robot):
        matrix = world_from_base_zero(robot['robot_id'])
        for axis in range(3):
            matrix[axis,3]+=robot['e1_world_displacement_per_m'][axis]*robot['preview_e1_m']
        return matrix.tolist()

    def selection(self, request):
        selected = request.get('seam_ids')
        if (not isinstance(selected, list) or not selected or len(selected) > len(self.seams)
                or not all(isinstance(s, str) and s in self.seams for s in selected)
                or len(selected) != len(set(selected))):
            raise RequestError('BAD_SELECTION', '请选择不重复的有效胶路编号。')
        mode = request.get('mode', 'robust')
        if mode not in ('nominal', 'robust'):
            raise RequestError('BAD_MODE', '仅支持标称和车身偏移情形。')
        return selected, mode

    def allocation_for_plan(self, run_id, selected, mode, algorithm_id, window):
        if not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None:
            raise RequestError('BAD_ALLOCATION_RUN_ID', '分配批次编号无效。')
        path = self.results_dir / 'runs' / (run_id + '.json')
        if not path.is_file():
            raise RequestError('ALLOCATION_NOT_FOUND', '找不到该次分配，请重新分配。')
        summary = read(path).get('summary', {})
        if summary.get('action') != 'allocate' or summary.get('run_id') != run_id:
            raise RequestError('ALLOCATION_MISMATCH', '请引用任务分配批次。')
        expected = (self.scene_id, mode, algorithm_id, window, self.process_reference, self.simulation_contract_sha256)
        original = (summary.get('scene_id'), summary.get('mode'), summary.get('algorithm_id'),
                    summary.get('window_only', False), summary.get('process_reference', 'pvc_surface'),
                    summary.get('simulation_contract_sha256'))
        if original != expected:
            raise RequestError('ALLOCATION_MISMATCH', '工站、算法、偏移工况或车窗约束已变更，请重新分配。')
        rows = summary.get('assignments', [])
        by_seam = {r.get('seam_id'): r for r in rows}
        if (len(by_seam) != len(rows) or set(by_seam) != set(selected)
                or any(r.get('robot_id') is not None and r['robot_id'] not in self.robots for r in rows)):
            raise RequestError('ALLOCATION_MISMATCH', '胶路选择或分配归属与本批次不一致，请重新分配。')
        return summary, by_seam

    def sync_geometry(self):
        context = self.replay.context
        if context is not None and context.geometry is not None:
            self.shared_resources['geometry'] = context.geometry
        elif self.planner is not None:
            self.shared_resources['geometry'] = self.planner.geometry
        if context is not None and context.geometry is None:
            context.geometry = self.shared_resources.get('geometry')

    def ensure_planner(self):
        if self.planner is not None:
            return self.planner
        from motion import MotionPlanner

        shared = self.shared_resources.get('planner')
        geometry = self.shared_resources.get('geometry')
        if shared is None and geometry is not None:
            # Reuse the full CAD engine already loaded by playback monitoring.
            from geometry import _bvh, _read_obj, fcl
            from kinematics import load_arm

            shared = MotionPlanner.__new__(MotionPlanner)
            shared.source, shared.cfg, shared.parks = self.source, self.config, self.parks
            portal_file = self.root / 'source/window_portals.json'
            shared.portals = read(portal_file)['portals'] if portal_file.is_file() else []
            shared.geometry = geometry
            shared.parked = {r: geometry.pose(configure_arm(load_arm(r), r), p['q']) for r, p in self.parks.items()}
            overlay = self.source['assets'].get('glue_overlay')
            shared.overlay = fcl.CollisionObject(_bvh(*_read_obj(self.root.parent / overlay['path']))) if overlay else None
            shared.sphere, shared.distance_request = fcl.Sphere(1e-5), fcl.DistanceRequest()
        if shared is None:
            from lazy_geometry import make_motion_planner

            shared = make_motion_planner()
        # Retention only: avoid rebuilding the same exact near-body BVHs on
        # every query. Geometry, distance thresholds and certificates are equal.
        cache = getattr(shared.geometry, 'bucket_cache', None)
        if cache is not None:
            cache.max_triangles, cache.max_buckets = 1_000_000, 48
        from configured_motion import ConfiguredMotionPlanner

        self.planner = ConfiguredMotionPlanner(shared=shared, process_reference=self.process_reference,
            bounds_by_robot=self.planning_bounds_by_robot, contract_id=self.simulation_contract_sha256)
        self.shared_resources['planner'] = self.planner
        self.shared_resources['geometry'] = self.planner.geometry
        return self.planner

    def rough_options(self, seam_id):
        """Geometric rail-envelope ranking for provisional load balancing only."""
        seam = self.seams[seam_id]
        points = [n['xyz_m'] for n in seam['nodes']]
        process_lower = self.length(seam) / self.config['dispense_tcp_speed_limit_m_s']
        from cross_side_constraint import number
        policy = self.config.get('paper_execution_ownership_policy') or {}
        plane = self.config.get('reflection_plane_y_m')
        center_y = number(policy.get('center_y_m', 0. if plane is None else plane), 'center_y_m')
        lateral_sum = sum(p[1] - center_y for p in points)
        result = []
        for robot_id, robot in self.robots.items():
            lo, hi = self.planning_bounds_by_robot[robot_id]
            bx, by, bz = robot['base_zero_xyz_m']
            sign = robot['e1_world_displacement_per_m'][0]
            center = (sum(p[0] for p in points) / len(points) - bx) / sign
            e1 = min(max(center, lo), hi)
            arm_distance = max(dist(p, (bx + sign * e1, by, bz)) for p in points)
            rail_distance = abs(e1 - self.parks[robot_id]['q'][0])
            side_penalty = 4. if (by - center_y) * lateral_sum < 0. else 0.
            # Used as a routing heuristic only. No target is rejected by this ranking.
            cost = process_lower + 2 * arm_distance + 2 * rail_distance / self.config['planning_rail_speed_limit_m_s'] + side_penalty
            result.append({'robot_id': robot_id, 'screening_rail_e1_m': e1,
                           'screening_cost': cost, 'screening_arm_span_m': arm_distance,
                           'ownership_cost_source': 'rail_screening'})
            result[-1].update(self.scenario.screening_constraint_inputs(robot_id, e1))
        return sorted(result, key=lambda r: (r['screening_cost'], r['robot_id']))

    def search_routes(self, selected, mode, budget, window_only, progress, *, owners=None):
        if budget == 0 or not self.park_valid:
            return 0, 0
        search_seams = [sid for sid in selected
                        if self.seam_reason(sid) not in ('SOURCE_DEFINITION_REVIEW', 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED')]
        if owners is None:
            ranked = {sid: [o['robot_id'] for o in self.rough_options(sid)] for sid in search_seams}
        else:
            ranked = {sid: [owners[sid]] for sid in search_seams if owners[sid] is not None}
        agenda = []
        known = {(c['seam_id'], c['robot_id']) for c, _, _ in self.routes(window_only=window_only).values()
                 if eligible(c, mode)}
        # Give every selected task one robot before spending time on alternatives.
        # Resume from cache and then widen IK seeds and full rail sampling on later calls.
        for depth in range(3):
            for rank in range(max(map(len, ranked.values()), default=0)):
                for tool_rank in range(3 if self.process_reference == 'source_command' else 1):
                    for sid, choices in ranked.items():
                        if rank >= len(choices):
                            continue
                        robot_id = choices[rank]
                        window = window_only or bool(self.seams[sid].get('portal_id'))
                        ports = selectable_tools(self.seams[sid]['nodes'][0].get('tool_symbol'), self.process_reference)
                        if tool_rank >= len(ports):
                            continue
                        port = ports[tool_rank]
                        key = self.attempt_key(sid, robot_id, window, depth, port)
                        if key not in self.attempts and (sid, robot_id) not in known:
                            agenda.append((sid, robot_id, window, depth, port))
        total = min(budget, len(agenda))
        completed = verified = 0
        for sid, robot_id, window, depth, port in agenda:
            if completed == total:
                break
            if (sid, robot_id) in known:
                continue
            if self.seam_reason(sid) == 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED':
                continue
            progress({'stage': 'geometry_search', 'completed': completed, 'total': total, 'seam_id': sid,
                      'robot_id': robot_id, 'selected_tool_symbol': port,
                      'message': f'搜索 {sid} × {robot_id} × {port} 的七轴路径'})
            if self.planner is None:
                progress({'stage': 'geometry_load', 'completed': completed, 'total': total,
                          'message': '首次深度复核正在载入完整 CAD 和距离查询索引，可点击复位中止。'})
                self.ensure_planner()
            previous_cap = self.planner.geometry.cap_m
            try:
                # Exact distance truncated above 12 mm remains a valid lower
                # bound for the unchanged 10 mm admission rule.
                self.planner.geometry.cap_m = .012
                route, detail = self.planner.make_mode(self.seams[sid], robot_id, depth=depth, window_only=window,
                    tool_symbol=port,
                    progress=lambda samples: progress({'stage': 'geometry_search', 'completed': completed, 'total': total,
                        'seam_id': sid, 'robot_id': robot_id, 'geometry_samples': samples,
                        'message': f'{sid} × {robot_id} 已检查 {samples} 个七轴姿态'}))
            finally:
                self.planner.geometry.cap_m = previous_cap
            item = {'search_version': self.search_version, 'seam_id': sid, 'robot_id': robot_id,
                    'process_reference': self.process_reference,
                    'simulation_contract_sha256': self.simulation_contract_sha256,
                    'source_tool_symbol': self.seams[sid]['nodes'][0].get('tool_symbol'), 'selected_tool_symbol': port,
                    'window_only': window, 'depth': depth, 'mode': route, 'detail': detail,
                    'search_geometry_cap_m': .012}
            suffix = '' if port == self.seams[sid]['nodes'][0].get('tool_symbol') else '_tool-' + re.sub(r'[^A-Za-z0-9_-]', '_', port)
            save(self.search_dir / f'{sid}_{robot_id}_{int(window)}_{depth}{suffix}.json', item)
            self.accept_attempt(item)
            accepted = self.attempts.get(self.attempt_key(sid, robot_id, window, depth, port))
            if route is not None and accepted is item and eligible(local_candidate('new', route), mode):
                known.add((sid, robot_id))
                verified += 1
            completed += 1
            progress({'stage': 'geometry_search', 'completed': completed, 'total': total, 'seam_id': sid,
                      'robot_id': robot_id, 'message': f'{sid} × {robot_id} 检查完成', 'candidate_found': bool(route),
                      'reason': detail.get('reason')})
        return completed, verified

    def trajectory_data(self, assignments, routes):
        if not assignments:
            return [], []
        from kinematics import load_arm

        full, previews = [], []
        for row in assignments:
            if row['status'] != 'certified':
                continue
            _, route, origin = routes[row['candidate_id']]
            arm = configure_arm(load_arm(row['robot_id'], route['tool_symbol']), row['robot_id'])
            poses, curves = [], []
            for name in PHASES:
                phase = route['phases'][name]
                samples = []
                for ts, q in zip(phase['t_s'], phase['q']):
                    point, axis, outlet = arm.process_point(q)
                    samples.append({'phase_time_s': ts, 'q': q, 'process_tcp_m': point.tolist(),
                                    'spray_axis': axis.tolist(), 'physical_outlet_m': outlet.tolist()})
                step = max(1, len(samples) // 180)
                preview = samples[::step]
                if preview[-1] is not samples[-1]:
                    preview.append(samples[-1])
                poses.append({'name': name, 'samples': samples})
                curves.append({'name': name, 'points_m': [p['process_tcp_m'] for p in preview]})
            common = {k: row[k] for k in ('seam_id', 'robot_id', 'candidate_id')}
            full.append({**common, 'phases': poses, 'access': route['access'], 'portal_id': route['portal'],
                         'orientation_hypothesis': route['orientation_hypothesis'], 'tool_symbol': route['tool_symbol'],
                         'physical_outlet_crossing_m': route['physical_outlet_crossing_m'], 'evidence_origin': origin})
            previews.append({**common, 'phases': curves})
        return full, previews

    def bound_blocker(self, seam_id, owner, other_verified, owner_verified, owner_candidate, window):
        reason = self.seam_reason(seam_id, owner, window_only=window)
        if reason == 'SOURCE_DEFINITION_REVIEW':
            return reason
        if owner is None:
            return 'NO_OWNER_ASSIGNED'
        if reason in ('SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED', 'UNVERIFIED_PARK_CONTRACT', 'TOOL_PARK_NOT_VERIFIED'):
            return reason
        if owner_verified:
            return 'NO_SCHEDULE'
        if owner_candidate:
            return 'SCENARIO_NOT_CERTIFIED'
        if other_verified:
            return 'ASSIGNED_OWNER_NO_VERIFIED_ROUTE'
        return 'ASSIGNED_OWNER_NOT_CHECKED' if reason == 'NOT_YET_CHECKED' else reason

    def choose_owners(self, selected, routes, pins, mode, algorithm_id):
        """Give each algorithm the verified owner alternatives before scheduling."""
        if algorithm_id == 'scenario_risk_abb':
            from risk_integration import current_problem
            selected_routes = {key: entry for key, entry in routes.items()
                               if entry[0]['robot_id'] == pins.get(entry[0]['seam_id'], entry[0]['robot_id'])}
            problem = current_problem(self.scene_id, selected, selected_routes, self.prepared_pairs, mode)
            verified_options, options = {}, {}
            for sid in sorted(selected, key=lambda s: (-self.length(self.seams[s]), s)):
                alternatives = {}
                for candidate in problem['candidates']:
                    if candidate['seam_id'] != sid or not eligible(candidate, mode):
                        continue
                    seconds = ceil(sum(candidate[k] for k in ('approach_s', 'process_s', 'exit_s')) / TICK_S) * TICK_S
                    robot = candidate['robot_id']
                    previous = alternatives.get(robot)
                    if previous is None or seconds < previous['screening_cost']:
                        alternatives[robot] = {'robot_id': robot, 'screening_cost': seconds,
                                              'ownership_cost_source': 'verified_route'}
                verified_options[sid] = list(alternatives.values())
                options[sid] = verified_options[sid] or [option for option in self.rough_options(sid)
                    if option['robot_id'] == pins.get(sid, option['robot_id'])]
            pending = [sid for sid in selected if not verified_options[sid]]
            joint_status = 'PENDING_ROUTE_EVIDENCE'
            if not pending:
                # The full model keeps all candidate modes and task identities.
                # Do not expose risky nominal-only modes to the zero-risk solve.
                problem['candidates'] = [c for c in problem['candidates'] if eligible(c, mode)]
                ids = {c['id'] for c in problem['candidates']}
                problem['pair_certificates'] = [p for p in problem['pair_certificates'] if p['a'] in ids and p['b'] in ids]
                chosen, details = assign(algorithm_id, verified_options, dict.fromkeys(self.robots, 0.),
                    risk_context={'problem': problem, 'risk_budget': 0., 'time_limit_s': 3., 'relative_gap': .003})
                if details.get('risk_verified'):
                    return chosen, details
                joint_status = details['status']
            # Missing trajectory evidence must not block phase-one ownership.
            # This explicitly declared relaxation is NOT a safe schedule.
            return assign(algorithm_id, options, dict.fromkeys(self.robots, 0.), risk_context={
                'screening_only': True, 'pending_risk_seam_ids': pending,
                'joint_schedule_status': joint_status})
        verified = {}
        for candidate, route, _ in routes.values():
            sid, robot = candidate['seam_id'], candidate['robot_id']
            if eligible(candidate, mode) and robot == pins.get(sid, robot):
                costs = verified.setdefault(sid, {})
                seconds = ceil(sum(durations(route).values()) / TICK_S) * TICK_S
                costs[robot] = min(costs.get(robot, seconds), seconds)

        fixed_load = dict.fromkeys(self.robots, 0.)
        fixed, options, flexible = {}, {}, set()
        for sid in sorted(selected, key=lambda s: (-self.length(self.seams[s]), s)):
            if self.bad_definition(self.seams[sid]):
                continue
            choices = verified.get(sid)
            if choices:
                ranked = [{'robot_id': robot, 'screening_cost': cost, 'ownership_cost_source': 'verified_route'}
                          for robot, cost in sorted(choices.items())]
                if len(ranked) == 1:
                    fixed[sid] = ranked[0]
                    fixed_load[ranked[0]['robot_id']] += ranked[0]['screening_cost']
                else:
                    options[sid] = ranked
                    flexible.add(sid)
            else:
                options[sid] = [option for option in self.rough_options(sid)
                                if option['robot_id'] == pins.get(sid, option['robot_id'])]

        assigned, estimate = self.solve_ownership(algorithm_id, options, fixed_load)
        provisional = options.keys() - flexible
        estimate.update(provisional_count=len(provisional & assigned.keys()), provisional_requested_count=len(provisional),
                        verified_owner_choice_count=len(flexible & assigned.keys()),
                        verified_owner_choice_requested_count=len(flexible), fixed_verified_count=len(fixed))
        return {**fixed, **assigned}, estimate

    def solve_ownership(self, algorithm_id, options, fixed_load):
        context = None
        if algorithm_id == 'gluegats_abb' and options:
            context = {
                'seams': [{'seam_id': sid, 'points_m': [n['xyz_m'] for n in self.seams[sid]['nodes']],
                           'length_m': self.length(self.seams[sid])} for sid in options],
                'robots': list(self.robots.values()),
                'dispense_speed_m_s': self.config['dispense_tcp_speed_limit_m_s'],
                'rail_sign_by_robot': {r:item['e1_world_displacement_per_m'][0]for r,item in self.robots.items()},
            }
        return assign(algorithm_id, options, fixed_load, gluegats_context=context)

    def cooperative_schedule(self, selected, routes, mode, progress, planning_algorithm_id=DEFAULT_PLANNER):
        """Time reservations over current complete paths, with lazy arm-only FCL.

        Static body/self/park checks remain the prerequisite route contract.
        This stage does not rerun expensive single-arm IK or change process q(t).
        Every fresh pair receipt binds the scene, poses, checker and both paths.
        """
        from cooperative_registry import run as run_planner

        engine = sha256()
        for name in ('cooperative_reservation.py', 'cooperative_geometry.py', 'cooperative_registry.py'):
            engine.update(Path(__file__).with_name(name).read_bytes())
        engine_id = engine.hexdigest()
        cache_dir = self.results_dir / 'cooperative_pair_evidence' / (self.scene_id + '_' + engine_id[:16])
        hashes = {key: route_digest(entry[1]) for key, entry in routes.items()}
        pairs = list(self.prepared_pairs)
        disk_hits = 0
        for path in sorted(cache_dir.glob('*.json')):
            try:
                record = read(path)
                cert = record['certificate']
                keys = {cert['a'], cert['b']}
                if (record['scene_id'] == self.scene_id and record['pose_fingerprint'] == self.pose_fingerprint
                        and record['engine_sha256'] == engine_id and len(keys) == 2 and keys <= hashes.keys()
                        and record['route_sha256'] == {k: hashes[k] for k in keys}
                        and record['certificate_sha256'] == sha256(encoded(cert).encode()).hexdigest()):
                    pairs.append(cert)
                    disk_hits += 1
            except (OSError, ValueError, KeyError, TypeError):
                print(f'Ignored invalid cooperative pair cache: {path.name}', file=sys.stderr)
        oracle = None

        def check_pair(a, b, offset):
            nonlocal oracle
            if oracle is None:
                from cooperative_geometry import PairGeometryOracle
                progress({'stage': 'coop_pair_geometry', 'completed': 0, 'total': 1,
                          'message': '正在载入完整机械臂和喷嘴几何；复用已核验单机车身路线'})
                admitted = {key: value for key, value in routes.items() if eligible(value[0], mode)}
                oracle = PairGeometryOracle(self, admitted, mode=mode, progress=progress)
            cert = oracle(a, b, offset)
            if cert is not None:
                record = {'scene_id': self.scene_id, 'pose_fingerprint': self.pose_fingerprint,
                    'engine_sha256': engine_id, 'route_sha256': {k: hashes[k] for k in (a, b)},
                    'certificate': cert, 'certificate_sha256': sha256(encoded(cert).encode()).hexdigest()}
                key = sha256(encoded(record).encode()).hexdigest()
                save(cache_dir / (key + '.json'), record)
            return cert

        sides = {rid: 'negative_y' if robot['base_zero_xyz_m'][1] < 0 else 'positive_y'
                 for rid, robot in self.robots.items()}
        scheduled, problem = run_planner(planning_algorithm_id, self.scene_id, selected, routes, pairs, mode, sides,
                                        check_pair=check_pair, progress=progress)
        if not problem.get('candidates') and not scheduled.get('assignments'):
            scheduled.update(status='PENDING_ROUTE_EVIDENCE', reason_code='PENDING_ROUTE_EVIDENCE')
        scheduled['robot_sides'] = sides
        scheduled['statistics']['disk_pair_receipts_loaded'] = disk_hits
        from itertools import combinations
        active_robots = sorted({row['robot_id'] for row in scheduled.get('assignments', [])})
        robot_pairs = list(combinations(active_robots, 2))
        scheduled['statistics']['same_side_robot_pairs'] = sum(sides[a] == sides[b] for a, b in robot_pairs)
        scheduled['statistics']['cross_side_robot_pairs'] = sum(sides[a] != sides[b] for a, b in robot_pairs)
        scheduled['geometry_statistics'] = oracle.stats() if oracle is not None else {
            'loaded': False, 'vehicle_loaded': False, 'reason': 'existing_exact_offset_receipts_reused'}
        scheduled['route_generation_policy'] = 'reuse_complete_routes_missing_routes_require_deep_search'
        scheduled['single_route_generation_s'] = 0.
        return scheduled, problem

    def run(self, action, request, progress):
        if request.get('process_reference', self.process_reference) != self.process_reference:
            raise RequestError('BAD_PROCESS_REFERENCE', '当前工站实例与请求的工艺参考模式不一致。')
        if request.get('simulation_contract_sha256', self.simulation_contract_sha256) != self.simulation_contract_sha256:
            raise RequestError('SIMULATION_CONTRACT_MISMATCH', '仿真假设已更新，请重新获取场景并分配。')
        selected, mode = self.selection(request)
        algorithm_id = request.get('algorithm_id', 'rail_greedy')
        if not isinstance(algorithm_id, str) or algorithm_id not in ALGORITHMS:
            raise RequestError('BAD_ALGORITHM', '请选择已接入的 ABB 分配算法。')
        supported_counts=ALGORITHMS[algorithm_id].get('supported_robot_counts')
        if supported_counts is not None and len(self.robots) not in supported_counts:
            raise RequestError('ALGORITHM_ROBOT_COUNT_UNSUPPORTED',
                '该方法为四机器人对照方法；请选择支持当前执行机器人数量的分配方法。')
        algorithm_name = ALGORITHMS[algorithm_id]['name']
        if algorithm_id == 'scenario_risk_abb' and mode != 'robust':
            raise RequestError('RISK_SCENARIOS_REQUIRED', '情景耦合风险算法须选择鲁棒规划，使用同一组定位偏差情景。')
        started = perf_counter()
        window = request.get('window_only', False)
        pins = request.get('owner_constraints', {})
        if (not isinstance(pins, dict) or (pins and action != 'allocate')
                or any(sid not in selected or not isinstance(rid, str) or rid not in self.robots
                       for sid, rid in pins.items())):
            raise RequestError('BAD_OWNER_CONSTRAINTS', '固定归属须对应本次任务分配中的胶路和机器人。')
        budget = request.get('search_budget', min(8, max(2, len(selected))))
        if type(window) is not bool or type(budget) is not int or not 0 <= budget <= 656:
            raise RequestError('BAD_SEARCH_OPTIONS', '搜索预算必须在 0 至 656 之间。')
        allocation_run_id = request.get('allocation_run_id')
        validation_mode = request.get('validation_mode')
        planning_algorithm_id = request.get('planning_algorithm_id', DEFAULT_PLANNER)
        if validation_mode == 'cooperative':
            try:
                resolve_planner(planning_algorithm_id)
            except ValueError as exc:
                raise RequestError('BAD_PLANNING_ALGORITHM', str(exc)) from exc
        elif request.get('planning_algorithm_id') is not None:
            raise RequestError('BAD_PLANNING_ALGORITHM', '协同规划算法仅用于协同规划复核。')
        bound = allocation_run_id is not None
        allocation_summary, allocated_rows, owners = None, {}, None
        if bound:
            if action != 'plan':
                raise RequestError('BAD_VALIDATION_MODE', '分配批次仅用于轨迹核验。')
            if validation_mode is None:
                validation_mode = 'reuse'
            if validation_mode not in ('reuse', 'deep', 'cooperative'):
                raise RequestError('BAD_VALIDATION_MODE', '核验模式仅支持快速复核、深度搜索或协同规划复核。')
            allocation_summary, allocated_rows = self.allocation_for_plan(allocation_run_id, selected, mode, algorithm_id, window)
            owners = {sid: row.get('robot_id') for sid, row in allocated_rows.items()}
        elif validation_mode is not None:
            raise RequestError('BAD_VALIDATION_MODE', '选择核验模式前须引用任务分配批次。')
        fresh_attempts = fresh_verified = 0
        if action == 'plan' and validation_mode not in ('reuse', 'cooperative'):
            fresh_attempts, fresh_verified = self.search_routes(selected, mode, budget, window, progress, owners=owners)
        all_routes = {k: r for k, r in self.routes(window_only=window).items() if r[0]['seam_id'] in selected}
        if action == 'allocate':
            progress({'stage': 'allocation', 'completed': 0, 'total': len(selected),
                      'message': f'{algorithm_name}正在选择胶路归属'})
            provisional, allocation_estimate = self.choose_owners(selected, all_routes, pins, mode, algorithm_id)
            required_owner = {sid: row['robot_id'] for sid, row in provisional.items()}
        else:
            required_owner = owners
        routes = {k: r for k, r in all_routes.items()
                  if required_owner is None or r[0]['robot_id'] == required_owner.get(r[0]['seam_id'])}
        fresh_pairs = []
        if action == 'plan' and validation_mode not in ('reuse', 'cooperative') and (not bound or fresh_verified > 0 or not fresh_attempts):
            eligible_routes = {key: row for key, row in routes.items() if eligible(row[0], mode)}
            pairs = unchecked_pairs(eligible_routes, self.prepared_pairs)
            if pairs and (self.planner is not None or validation_mode == 'deep'):
                if self.planner is None:
                    progress({'stage': 'geometry_load', 'completed': 0, 'total': 1, 'message': '正在载入完整 CAD 距离索引'})
                    self.ensure_planner()
                progress({'stage': 'pair_check', 'completed': 0, 'total': 1, 'message': '检查双机重叠时间窗口'})
                fresh_pairs = pair_samples(self.planner, eligible_routes, pairs, pair_budget=4)
                for certificate in fresh_pairs:
                    keys = sorted((certificate['a'], certificate['b']))
                    hashes = {key: route_digest(routes[key][1]) for key in keys}
                    name = sha256(encoded(hashes).encode()).hexdigest() + '.json'
                    save(self.pair_search_dir / name, {'certificate': certificate, 'route_sha256': hashes})
                self.prepared_pairs.extend(fresh_pairs)
        progress({'stage': 'schedule', 'completed': 0, 'total': 1, 'message': '按有限时间网格优化已验证路线的完工时间'})
        if action == 'plan' and validation_mode == 'cooperative':
            scheduled, problem = self.cooperative_schedule(selected, routes, mode, progress, planning_algorithm_id)
        elif algorithm_id == 'scenario_risk_abb':
            from risk_integration import current_problem, solve_current
            if action == 'allocate':
                scheduled = allocation_estimate.get('risk_schedule')
                if scheduled is None:
                    scheduled, problem = solve_current(self.scene_id, selected, routes, self.prepared_pairs, mode)
                else:
                    pinned_routes = {key: entry for key, entry in all_routes.items()
                                     if entry[0]['robot_id'] == pins.get(entry[0]['seam_id'], entry[0]['robot_id'])}
                    problem = current_problem(self.scene_id, selected, pinned_routes, self.prepared_pairs, mode)
            else:
                scheduled, problem = solve_current(self.scene_id, selected, routes, self.prepared_pairs, mode)
        else:
            scheduled, problem = schedule(self.scene_id, selected, routes, self.prepared_pairs, mode)
        solved = {r['seam_id']: r for r in (scheduled or {}).get('assignments') or []}
        rows = []
        fixed_load = dict.fromkeys(self.robots, 0.)
        for row in solved.values():
            fixed_load[row['robot_id']] += row['end_s'] - row['start_s']
        remaining = sorted(set(selected) - solved.keys(), key=lambda sid: (-self.length(self.seams[sid]), sid))
        if bound:
            provisional, allocation_estimate = {}, allocation_summary.get('allocation_estimate', {})
        elif action != 'allocate':
            options = {sid: self.rough_options(sid) for sid in remaining if not self.bad_definition(self.seams[sid])}
            provisional, allocation_estimate = self.solve_ownership(algorithm_id, options, fixed_load)
        if action == 'plan' and algorithm_id == 'scenario_risk_abb':
            complete_risk = bool(scheduled and scheduled.get('has_complete_schedule') and not remaining)
            allocation_estimate = {**allocation_estimate,
                'stage': 'verified_joint_schedule' if complete_risk else 'provisional_allocation',
                'risk_verified': complete_risk,
                'risk_schedule': scheduled if complete_risk else None,
                'scheduled_makespan_s': scheduled.get('makespan_s') if complete_risk else None,
                'empirical_violation_mass': scheduled.get('empirical_violation_mass') if complete_risk else None,
                'joint_schedule_status': (scheduled or {}).get('status'),
                'pending_risk_seam_ids': remaining,
                'physical_execution_authorized': False}
            if complete_risk:
                allocation_estimate.update(status=scheduled['status'], solver=scheduled['solver'],
                    scope=scheduled.get('scope', 'supplied_complete_motion_candidates_joint_scenario_risk_and_integer_start_grid'),
                    solver_wall_s=scheduled.get('solver_wall_s'), robot_loads_s=fixed_load,
                    maximum_robot_load_s=max(fixed_load.values()))
        for sid in selected:
            seam = self.seams[sid]
            alignment = self.alignment.get('source_seams', {}).get(sid, {})
            basic = {'seam_id': sid, 'kind': 'supplementary' if seam.get('supplementary') else 'source',
                     'source_robot_id': seam.get('source_robot_id'), 'length_m': self.length(seam),
                     'source_tool_symbol': seam['nodes'][0].get('tool_symbol'),
                     'selected_tool_symbol': None, 'selected_nozzle_angle_deg': None,
                     'maximum_source_overlay_gap_m': alignment.get('maximum_gap_m')}
            if bound or action == 'allocate':
                prior = allocated_rows[sid] if bound else provisional.get(sid, {})
                basic.update({k: prior[k] for k in ('screening_cost', 'screening_rail_e1_m', 'screening_arm_span_m',
                                                   'ownership_cost_source') if k in prior})
            if bound:
                basic['allocated_robot_id'] = owners[sid]
            if sid in solved:
                row = solved[sid]
                route = routes[row['candidate_id']][1]
                rail = [q[0] for ph in route['phases'].values() for q in ph['q']]
                rows.append({**basic, **row, 'status': 'certified', 'reason': None, 'reason_code': None,
                             'selected_tool_symbol': route['tool_symbol'],
                             'orientation_hypothesis': route.get('orientation_hypothesis'),
                             'selected_nozzle_angle_deg': self.nozzle_angle(route['tool_symbol']),
                             'access': route['access'], 'e1_path_range_m': [min(rail), max(rail)],
                             'e1_source_range_excess_m': self.rail_excess(route, observed=True),
                             'e1_planning_range_excess_m': self.rail_excess(route),
                             'e1_dispense_travel_m': sum(abs(a[0] - b[0]) for a, b in
                                 zip(route['phases']['dispense']['q'], route['phases']['dispense']['q'][1:]))})
                continue
            if bound:
                owner = owners[sid]
                candidates = [c for c, _, _ in all_routes.values() if c['seam_id'] == sid]
                verified = {c['robot_id'] for c in candidates if eligible(c, mode)}
                alternatives = sorted(verified - {owner})
                reason = self.bound_blocker(sid, owner, alternatives, owner in verified,
                                            any(c['robot_id'] == owner for c in candidates), window)
                rows.append({**basic, 'robot_id': owner, 'proposed_robot_id': owner,
                             'other_verified_robot_ids': alternatives, 'status': 'unresolved', 'candidate_id': None,
                             'start_s': None, 'end_s': None, 'reason': MESSAGES[reason], 'reason_code': reason})
                continue
            available = provisional.get(sid, {})
            reason = ('NO_SCHEDULE' if any(c['seam_id'] == sid and eligible(c, mode) for c, _, _ in routes.values())
                      else self.seam_reason(sid))
            rows.append({**basic, **available, 'robot_id': available.get('robot_id') if action == 'allocate' else None,
                         'proposed_robot_id': available.get('robot_id'), 'status': 'provisional' if action == 'allocate' and available else 'unresolved',
                         'candidate_id': None, 'start_s': None, 'end_s': None, 'reason': MESSAGES[reason], 'reason_code': reason})
        coverage = {'requested': len(selected), 'assigned': sum(r['robot_id'] is not None for r in rows),
                    'certified': len(solved), 'unresolved': len(selected) - len(solved),
                    'source_requested': sum(not self.seams[sid].get('supplementary') for sid in selected),
                    'source_certified': sum(not self.seams[sid].get('supplementary') for sid in solved)}
        status = ('COMPLETE' if len(solved) == len(selected) else 'PARTIAL' if solved else
                  'PROVISIONAL' if action == 'allocate' and provisional else 'SEARCH_INCOMPLETE')
        # Only plan emits paths for display. Allocation uses available receipts to validate ownership.
        full, previews = self.trajectory_data(rows, routes) if action == 'plan' else ([], [])
        replay_ready = bool(action == 'plan' and len(full) == len(selected) and scheduled and scheduled['has_complete_schedule'])
        run_id = uuid4().hex
        value = {'run_id': run_id, 'action': action, 'scene_id': self.scene_id,
                 'process_reference': self.process_reference, 'mode': mode, 'status': status,
                 'simulation_contract_sha256': self.simulation_contract_sha256,
                 'window_only': window, 'allocation_run_id': allocation_run_id, 'validation_mode': validation_mode,
                 'planning_algorithm_id': planning_algorithm_id if validation_mode == 'cooperative' else None,
                 'planning_algorithm_name': (scheduled or {}).get('planning_algorithm_name') if validation_mode == 'cooperative' else None,
                 'owner_constraints': allocation_summary.get('owner_constraints', {}) if bound else pins,
                 'replay_ready': replay_ready,
                 'algorithm_id': algorithm_id, 'algorithm_name': algorithm_name, 'allocation_estimate': allocation_estimate,
                 'coverage': coverage, 'assignments': rows, 'trajectories': previews,
                 'makespan_s': (scheduled or {}).get('makespan_s'), 'makespan_scope': 'certified_subset',
                 'diagnostics': {'scenarios': SCENARIO_SHIFTS_M, 'wall_elapsed_s': perf_counter() - started,
                                 'candidate_count': len(routes), 'scheduler': scheduled, 'physical_execution_authorized': False,
                                 'fresh_geometry_attempts': fresh_attempts, 'fresh_verified_candidates': fresh_verified,
                                 'fresh_pair_certificates': len(fresh_pairs),
                                 'cooperative': scheduled if validation_mode == 'cooperative' else None,
                                 'path_sample_scope': ('源程序虚拟 TCP 的离线几何采样，PVC 距离仅供对照。'
                                                       if self.process_reference == 'source_command' else 'PVC 表面对照与离线几何采样。')
                                                      + '标称条件及车身Y轴±1 mm算例不代表现场碰撞概率。',
                                 'search_attempts': [{k: v for k, v in r.items() if k not in ('mode', 'search_version')}
                                                     for sid in selected if owners is None or owners[sid] is not None
                                                     for r in self.attempts_for(sid, None if owners is None else owners[sid],
                                                                                window_only=window)]}}
        if action == 'plan' and replay_ready:
            value['shared_rail_constraint_check'] = self.scenario.check_complete_plan(value, full)
        value = self.scenario.attach_result(value)
        save(self.results_dir / 'runs' / (run_id + '.json'), {'summary': value, 'full_trajectories': full,
                                                             'scheduling_problem': problem})
        return value

    def nozzle_angle(self, tool_symbol):
        axis = self.tool_variants[tool_symbol]['spray_axis_tool_xyz']
        norm = sqrt(sum(value * value for value in axis))
        return degrees(acos(max(-1., min(1., axis[2] / norm))))

    def export(self, request):
        run_id = request.get('run_id', '')
        if not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None:
            raise RequestError('BAD_RUN_ID', '缺少有效的规划记录编号。')
        path = self.results_dir / 'runs' / (run_id + '.json')
        if not path.is_file():
            raise RequestError('RUN_NOT_FOUND', '本地未找到该次结果。')
        content = read(path)
        summary = content['summary']
        selected = {r['seam_id'] for r in summary['assignments']}
        catalog = self.catalog()
        catalog['seams'] = [s for s in catalog['seams'] if s['seam_id'] in selected]
        files = {'plan_summary.json': encoded(summary), 'scheduling_problem.json': encoded(content['scheduling_problem']),
                 'station_selected_inputs.json': encoded(catalog), 'trajectories.json': encoded(content['full_trajectories'])}
        from source_contract import frame_definitions
        frames = frame_definitions(self)
        files['frame_definitions.json'] = encoded(frames)
        files['robot_frames.csv'] = csv_text(
            ['robot_id', 'world_from_base_zero_m', 'base_zero_from_workpiece_m', 'e1_world_displacement_per_m',
             'observed_source_e1_bounds_m', 'planning_e1_bounds_m', 'site_axis_travel_m',
             'runtime_park_q', 'runtime_initial_E1_source', 'runtime_initial_six_joint_source',
             'runtime_initial_reference_note', 'controller_home_observed'],
            ({key: encoded(value) if isinstance(value, list) else value for key, value in row.items()}
             for row in frames['robots']))
        files['cad_tool_definitions.csv'] = csv_text(
            ['tool_symbol', 'inclination_to_rod_deg', 'physical_tip_in_tool_cad_m', 'spray_axis_in_tool_cad',
             'physical_tip_in_flange_m', 'spray_axis_in_flange', 'virtual_tcp_in_flange_m',
             'virtual_tcp_orientation_wxyz', 'virtual_extension_m', 'definition_source'],
            ({key: encoded(value) if isinstance(value, list) else value for key, value in row.items()}
             for row in frames['tools']))
        fields = ['seam_id', 'kind', 'source_robot_id', 'robot_id', 'proposed_robot_id', 'allocated_robot_id',
                  'status', 'reason_code', 'reason', 'allocation_run_id', 'validation_mode',
                  'planning_algorithm_id', 'planning_algorithm_name',
                  'algorithm_id', 'algorithm_name', 'allocation_solver_status', 'process_reference', 'screening_cost', 'ownership_cost_source',
                  'candidate_id', 'selected_tool_symbol', 'source_tool_symbol', 'selected_nozzle_angle_deg', 'orientation_hypothesis',
                  'length_m', 'maximum_source_overlay_gap_m', 'access', 'start_s', 'end_s', 'approach_s', 'process_s', 'exit_s',
                  'minimum_reported_clearance_m', 'e1_dispense_travel_m', 'e1_source_range_excess_m', 'evidence_ref']
        estimate = summary.get('allocation_estimate', {})
        algorithm_fields = {'algorithm_id': summary.get('algorithm_id'), 'algorithm_name': summary.get('algorithm_name'),
                            'allocation_solver_status': estimate.get('status'),
                            'process_reference': summary.get('process_reference', 'pvc_surface')}
        verification_fields = {k: summary.get(k) for k in ('allocation_run_id', 'validation_mode',
                                                         'planning_algorithm_id', 'planning_algorithm_name')}
        files['assignments.csv'] = csv_text(fields, ({**row, **algorithm_fields, **verification_fields}
                                                    for row in summary['assignments']))
        files['allocation_workloads.csv'] = csv_text(
            ['robot_id', 'algorithm_id', 'algorithm_name', 'allocation_solver_status', 'process_reference', 'estimated_load_s',
             'fixed_verified_load_s', 'estimate_scope', 'allocation_run_id', 'validation_mode',
             'planning_algorithm_id', 'planning_algorithm_name'],
            ({**algorithm_fields, **verification_fields, 'robot_id': rid,
              'estimated_load_s': (estimate.get('robot_loads_s') or {}).get(rid),
              'fixed_verified_load_s': (estimate.get('fixed_verified_loads_s') or {}).get(rid),
              'estimate_scope': estimate.get('scope')} for rid in self.robots))
        cooperative = summary.get('diagnostics', {}).get('cooperative')
        if cooperative is not None:
            files['cooperative_schedule.json'] = encoded(cooperative)
            ready, reservations = dict.fromkeys(self.robots, 0.), []
            for row in sorted(cooperative.get('assignments', []), key=lambda r: (r['start_s'], r['robot_id'])):
                rid = row['robot_id']
                reservations.append({**row, 'side': cooperative['robot_sides'][rid],
                    'wait_at_checked_park_s': max(0., row['start_s'] - ready[rid]),
                    'verification_method': cooperative['algorithm_id'],
                    'scenario_mode': cooperative['mode'], 'warning_distance_m': WARNING_M,
                    'continuous_time_guarantee': False})
                ready[rid] = row['end_s']
            files['cooperative_reservations.csv'] = csv_text(
                ['robot_id', 'side', 'seam_id', 'candidate_id', 'start_s', 'end_s',
                 'wait_at_checked_park_s', 'independent_side_start_s', 'verification_method',
                 'scenario_mode', 'warning_distance_m', 'continuous_time_guarantee', 'evidence_ref'], reservations)
        headers = ['seam_id', 'robot_id', 'candidate_id', 'selected_tool_symbol', 'selected_nozzle_angle_deg',
                   'phase', 'phase_time_s', 'planned_global_time_s',
                   'e1_m', *(f'a{i}_rad' for i in range(1, 7)),
                   *(f'process_tcp_{k}_m' for k in 'xyz'), *(f'physical_outlet_{k}_m' for k in 'xyz'),
                   *(f'spray_axis_{k}' for k in 'xyz'), 'planned_dispense_state', 'state_source', 'real_gun_io_observed']
        samples, events = [], []
        start_times = {r['seam_id']: r['start_s'] for r in summary['assignments']}
        for traj in content['full_trajectories']:
            start = start_times[traj['seam_id']]
            common = [traj[k] for k in ('seam_id', 'robot_id', 'candidate_id')]
            common += [traj['tool_symbol'], self.nozzle_angle(traj['tool_symbol'])]
            for phase in traj['phases']:
                name = phase['name']
                end = start + phase['samples'][-1]['phase_time_s']
                plan_events = [('AIR_MOVE_START', start, False), ('AIR_MOVE_END', end, False)]
                if name == 'dispense':
                    plan_events = [('DISPENSE_ON', start, True), ('DISPENSE_START', start, True),
                                   ('DISPENSE_END', end, True), ('DISPENSE_OFF', end, False)]
                for code, when, gun in plan_events:
                    events.append({'seam_id': common[0], 'robot_id': common[1], 'candidate_id': common[2],
                                   'selected_tool_symbol': common[3], 'selected_nozzle_angle_deg': common[4],
                                   'phase': name, 'planned_global_time_s': when, 'event_code': code,
                                   'planned_gun_on': gun, 'real_gun_io_observed': False, 'state_source': 'offline_plan'})
                for sample in phase['samples']:
                    t = sample['phase_time_s']
                    samples.append(dict(zip(headers, [*common, phase['name'], t, start + t, *sample['q'],
                        *sample['process_tcp_m'], *sample['physical_outlet_m'], *sample['spray_axis'],
                        phase['name'] == 'dispense', 'original_offline_plan', False])))
                start = end
        files['trajectory_keyframes.csv'] = csv_text(headers, samples)
        for robot_id in self.robots:
            files[f'trajectory_{robot_id}.csv'] = csv_text(headers, (s for s in samples if s['robot_id'] == robot_id))
        events.sort(key=lambda r: (r['planned_global_time_s'], r['robot_id']))
        for sequence, event in enumerate(events, 1):
            event['sequence'] = sequence
        files['trajectory_events.csv'] = csv_text(['sequence', 'seam_id', 'robot_id', 'candidate_id',
            'selected_tool_symbol', 'selected_nozzle_angle_deg', 'phase',
            'planned_global_time_s', 'event_code', 'planned_gun_on', 'real_gun_io_observed', 'state_source'], events)
        from replay_export import export_replay
        files.update(export_replay(self, content, read, encoded, csv_text))
        return {'run_id': run_id, 'files': [{'name': k, 'content': v} for k, v in files.items()]}


class StationRegistry:
    def __init__(self, workspace, results_dir):
        workspace = Path(workspace).resolve()
        if workspace != input_backend().parents[1]:
            raise ValueError('Registry workspace differs from ABB_READONLY_WORKSPACE')
        self.workspace, self.results_dir = workspace, results_dir
        self.stations, self.shared_resources = {}, {}
        from route_reuse_components import physical_components
        root=self.workspace/'realistic_station_20261104'
        self.scenario = StationScenario.load(read(root/'station_config.json'),directory=input_backend()/'scenario_inputs',physical_inputs=physical_components(root))

    @staticmethod
    def valid_reference(value):
        if not isinstance(value, str) or value not in PROCESS_REFERENCES:
            raise RequestError('BAD_PROCESS_REFERENCE', '工艺参考模式无效。')
        return value

    def resolve(self, request):
        action = request['action']
        explicit = 'process_reference' in request
        requested = self.valid_reference(request.get('process_reference', 'source_command'))
        if action in ('monitor', 'replan'):
            playback_id = request.get('playback_id')
            station = next((s for s in self.stations.values()
                            if s.replay.context is not None and getattr(s.replay, 'playback_id', None) == playback_id), None)
            if station is None:
                raise RequestError('PLAYBACK_NOT_FOUND', '该回放已结束或失效，请重新播放本次方案。')
            reference = station.process_reference
        elif action in ('export', 'playback'):
            run_id = request.get('run_id')
            if not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None:
                raise RequestError('BAD_RUN_ID', '规划批次编号无效。')
            path = self.results_dir / 'runs' / (run_id + '.json')
            if not path.is_file():
                raise RequestError('RUN_NOT_FOUND', '本地未找到该次结果。')
            saved = read(path)['summary']
            if saved.get('run_id') != run_id:
                raise RequestError('RUN_NOT_FOUND', '规划批次内容与编号不一致。')
            reference = self.valid_reference(saved.get('process_reference', 'pvc_surface'))
            if saved.get('scenario_id') != self.scenario.scenario_id:
                raise RequestError('SCENARIO_MISMATCH', '旧初态结果不能用于当前源站位，请重新分配。')
            station = self.stations.get((reference, self.scenario.scenario_id))
        else:
            reference, station = requested, self.stations.get((requested, self.scenario.scenario_id))
        if explicit and requested != reference:
            raise RequestError('PROCESS_REFERENCE_MISMATCH', '当前工艺参考模式与原批次不一致。')
        if station is None:
            station = Station(self.workspace, self.results_dir, reference, shared_resources=self.shared_resources, scenario=self.scenario)
            self.stations[(reference, self.scenario.scenario_id)] = station
        station.sync_geometry()
        return station


def append_path_table_formats(data, directory):
    """Preserve the merged native 5 mm CSV fields as strings in both formats."""
    files = data['files']
    source = next((item for item in files if item['name'] == '全部_路径事件_5mm.csv'), None)
    if source is None:
        return
    import pyarrow as pa
    import pyarrow.parquet as pq
    sampling = data['path_export_sampling']
    units = dict(time_s='s', E1_m='m', **{f'J{i}_rad': 'rad' for i in range(1, 7)},
        **{name: 'm' for name in ('tcp_world_x_m', 'tcp_world_y_m', 'tcp_world_z_m',
            'nozzle_world_x_m', 'nozzle_world_y_m', 'nozzle_world_z_m', 'virtual_extension_m',
            'section_path_distance_m', 'seam_progress_m', 'seam_length_m', 'requested_spacing_m')},
        seam_progress_ratio='dimensionless', spray_axis_world_x='dimensionless',
        spray_axis_world_y='dimensionless', spray_axis_world_z='dimensionless')
    info = dict(schema='native_path_csv_text_formats/v1', source_csv=source['name'],
        jsonl='全部_路径事件_5mm.jsonl', parquet='全部_路径事件_5mm.parquet',
        source_batch_id=sampling['source_batch_id'], source_clock_sha256=sampling['source_clock_sha256'],
        value_type='CSV field text: JSON strings and Parquet UTF8, including empty strings',
        row_order='source CSV record order; no sampling or deduplication', column_units=units,
        authoritative_numeric_source='typed native common_clock and native_request; see native field guide',
        batch_rows=4096)
    metadata = {key.encode('utf-8'): (value if isinstance(value, str) else
        json.dumps(value, ensure_ascii=False, separators=(',', ':'))).encode('utf-8')
        for key, value in info.items()}
    count, batch = 0, []
    jsonl_path, parquet_path = directory / info['jsonl'], directory / info['parquet']
    with io_path(source['path']).open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError('原生5毫米CSV字段无效')
        schema = pa.schema([pa.field(name, pa.string(), nullable=False) for name in fields], metadata=metadata)
        with io_path(jsonl_path).open('x', encoding='utf-8', newline='') as jsonl, \
                io_path(parquet_path).open('xb') as parquet_stream, \
                pq.ParquetWriter(parquet_stream, schema, compression='snappy') as writer:
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError('原生5毫米CSV有错列或缺失字段')
                jsonl.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
                batch.append(row)
                count += 1
                if len(batch) == info['batch_rows']:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=info['batch_rows'])
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=info['batch_rows'])
    for path in (jsonl_path, parquet_path):
        files.append(dict(name=path.name, path=str(path), bytes=io_path(path).stat().st_size))
    info.update(row_count=count, column_count=len(fields))
    data['path_export_formats'] = info
    guide = next(item for item in files if item['name'] == '路径事件字段说明.md')
    note = ('\n\n补充格式 schema=native_path_csv_text_formats/v1。全部_路径事件_5mm.csv、同名JSONL和Parquet逐行同源，'
        '没有重新采样、轨迹修改、去重或重排。原始共同时间采样.jsonl仍保留原四机共同钟嵌套状态。\n'
        '新增JSONL每个字段均为原CSV字段文本（JSON string）；Parquet全部列均为UTF8 string。'
        '空字段保持空字符串，True/False和数字外观值也保持原文本，不是typed数值或布尔。\n'
        '真实控制数值以typed common_clock/native_request为准；转换不作自动类型推断。'
        '原CSV schema_version字段原值不变，新增格式版本记录在Parquet元数据和本说明中。\n'
        'time_s单位s；E1_m、TCP/喷口坐标、延伸长度及路程单位m；J1_rad至J6_rad单位rad；'
        '喷射轴和seam_progress_ratio无量纲。单位与坐标定义继续遵循上文原生字段说明。\n')
    with io_path(guide['path']).open('a', encoding='utf-8', newline='') as stream:
        stream.write(note)
    guide['bytes'] = io_path(guide['path']).stat().st_size


def materialize_export_files(data, results_dir):
    """Complete every export before emitting the one disk-only worker protocol."""
    from contextlib import ExitStack
    from current_path_export import PathTables
    entries = data['files']
    if not isinstance(entries, list) or not entries:
        raise ValueError('导出文件列表为空')
    names = set()
    for entry in entries:
        name = entry['name']
        if (not isinstance(name, str) or Path(name).name != name or
                re.fullmatch(r'[\w-]+\.(csv|json|jsonl|md|parquet)', name) is None or
                not isinstance(entry['content'], (str,PathTables)) or name.casefold() in names):
            raise ValueError('导出文件格式无效')
        names.add(name.casefold())
    directory = (results_dir / 'exports' / uuid4().hex).resolve()
    io_path(directory).mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        bundles={}
        for entry in entries:
            destination=directory/entry['name']
            output=stack.enter_context(io_path(destination).open('x',encoding='utf-8',newline=''))
            content=entry['content']
            if isinstance(content,PathTables):
                bundles.setdefault(content,{})[entry['name']]=output
            else:
                output.write(content)
        for group,streams in bundles.items():
            group.write(streams)
    files=[]
    for entry in entries:
        destination=directory/entry['name']
        files.append(dict(name=entry['name'],path=str(destination),bytes=io_path(destination).stat().st_size))

    data['files'] = files
    data['export_directory'] = str(directory)
    del entries
    append_path_table_formats(data, directory)
    return data


_INITIALIZED_WORKSPACE = None


def initialize_registry(workspace, results_dir):
    """Bind this process to one explicitly selected station data workspace."""
    global _INITIALIZED_WORKSPACE
    workspace = Path(workspace).resolve()
    results_dir = io_path(Path(results_dir).resolve())
    selected = os.environ.get('ABB_READONLY_WORKSPACE')
    if selected is not None and Path(selected).resolve() != workspace:
        raise ValueError('Workspace argument differs from ABB_READONLY_WORKSPACE')
    if _INITIALIZED_WORKSPACE is not None and _INITIALIZED_WORKSPACE != workspace:
        raise ValueError('This Python process is already bound to another station; start a new process')
    expected_station = workspace / 'realistic_station_20261104'
    for name in ('kinematics', 'geometry'):
        model = sys.modules.get(name)
        if model is not None and hasattr(model, 'ROOT') and Path(model.ROOT).resolve() != expected_station:
            raise ValueError('A station model is already imported for another workspace; start a new process')
    # Establish the same explicit data root before importing station models.
    os.environ['ABB_READONLY_WORKSPACE'] = str(workspace)
    _INITIALIZED_WORKSPACE = workspace
    return StationRegistry(workspace, results_dir)


_PAPER_STRATEGY_MODEL_SHA256 = 'e5cbee840d488db252656af60ba9df4f4c713a0dc5422706dd3c88851294c56b'


def _paper_mode_strategy(station, request):
    """Create one request-local strategy only for the existing paper entry."""
    if request.get('action') not in ('paper_plan', 'paper_continue', 'paper_optimize_cycle'):
        return None
    if (request.get('algorithm_id') != 'paper_closed_loop_shared' or
            request.get('planning_algorithm_id') not in ('paper_closed_loop_shared', 'paper_prioritized_reservations')):
        raise RequestError('BAD_PAPER_ALGORITHM', '论文算法标识不匹配。')
    checkpoint = Path(__file__).resolve().parent / 'neural_feedback' / 'tool_direction_ranker.npz'
    if sha256(checkpoint.read_bytes()).hexdigest() != _PAPER_STRATEGY_MODEL_SHA256:
        raise ValueError('Packaged paper strategy checkpoint SHA mismatch')
    import kinematics  # Existing code-owned model bootstrap adds bundled .deps; no FK or geometry query.
    from recovery_mode_strategy_adapter import ConfiguredRecoveryModeStrategy
    use_shapes=request.get('use_motion_shapes',True)
    if type(use_shapes) is not bool:
        raise ValueError('use_motion_shapes must be boolean')
    if not use_shapes:
        return ConfiguredRecoveryModeStrategy(checkpoint,
            scene_manifest=station.root / 'station' / 'scene_manifest.json',
            tool_variants=station.tool_variants, motion_shape_bank=None,shape_cluster_sizes=[])
    bank = checkpoint.parent / 'learned_motion_shapes_v1.json'
    prior = json.loads((checkpoint.parent / 'relative_motion_shape_prior.json').read_text('utf-8'))
    if sha256(bank.read_bytes()).hexdigest() != prior['bank_sha256']:
        raise ValueError('Packaged relative motion shapes differ from TRAIN prior')
    return ConfiguredRecoveryModeStrategy(checkpoint,
        scene_manifest=station.root / 'station' / 'scene_manifest.json',
        tool_variants=station.tool_variants, motion_shape_bank=bank,
        shape_cluster_sizes=prior['cluster_sizes'])


def _attach_paper_inference_summary(station, result, strategy):
    """Persist actual calls for this outer request; nested receipts are not summed."""
    forwards = 0 if strategy is None else strategy.inference_count
    air = result.get('neural_action_ranking') or {}
    air_calls = air.get('inference_calls', 0)
    from temporal_reservation_policy import summarize_temporal_rankers
    temporal=summarize_temporal_rankers(getattr(station,'_temporal_proposal_rankers',[]))
    result['neural_inference_summary'] = dict(schema='paper_neural_inference_summary/v1',
        scope='current_outer_request',
        mode_strategy=dict(configured=strategy is not None,
            identity=None if strategy is None else strategy.identity,
            shared_model_forward_calls=forwards,
            tool_preference_head_inference_calls=forwards,
            relative_direction_head_inference_calls=forwards,
            head_count_basis='two heads computed by the same shared forward; do not sum as separate forwards',
            inference_wall_s=0. if strategy is None else strategy.inference_wall_s,
            ordering_effect_or_candidate_service_claimed=False),
        air_action_graph=dict(inference_calls=air_calls,
            batch_count=air.get('batch_count', 0), model_sha256s=air.get('model_sha256s', [])),
        temporal_reservation=temporal,
        any_inference_called=bool(forwards or air_calls or temporal['model_forward_calls']),
        physical_acceptance_claimed=False)
    result['relative_motion_recovery_summary'] = dict(schema='relative_motion_recovery_summary/v1',
        scope='current_outer_request', configured=strategy is not None and strategy.shape_bank is not None,
        proposal_calls=0 if strategy is None else strategy.recovery_proposal_count,
        shape_bank=None if strategy is None or strategy.shape_bank is None else strategy.shape_bank.identity,
        proposals_are_not_neural_inferences=True)
    result['learned_controller_called'] = result['neural_inference_summary']['any_inference_called']
    save(station.results_dir / 'paper_closed_loop' / result['run_id'] / 'result.json', result)


def execute_request(registry, request, progress=lambda _: None):
    """Execute one real request, with the same guards and outputs as JSONL."""
    if not isinstance(request, dict):
        raise RequestError('BAD_REQUEST', '请求必须为 JSON 对象。')
    if input_backend().parents[1] != registry.workspace:
        raise ValueError('The bound station workspace environment has changed; start a new process')
    action = request.get('action')
    if action not in ('fleet_refine', 'fleet_retime', 'catalog', 'allocate', 'plan', 'export', 'playback', 'monitor', 'replan', 'cross_allocate', 'cross_plan', 'cross_playback','four_glue_excerpt','shared_verified_playback','shared_verified_export','paper_plan','paper_continue','paper_optimize_cycle','paper_export'):
        raise RequestError('UNKNOWN_ACTION', '不支持该操作。')
    from process_audit_runtime import guard_execution_request, sanitize_reference_output
    try:
        request = guard_execution_request(request)
    except ValueError as exc:
        raise RequestError(getattr(exc, 'code', 'BAD_EXECUTION_DOMAIN'), str(exc))
    registry.scenario.assert_request(request)
    station = registry.resolve(request)
    if action in ('paper_plan','paper_continue','paper_optimize_cycle'):
        station._temporal_proposal_rankers=[]
    if action == 'shared_verified_playback' and not (registry.scenario.initial_geometry_verified and station.park_valid):
        from current_initial_geometry import verify_initial_state
        from paper_cooperative_runtime import StationGeometrySource
        verify_initial_state(station, StationGeometrySource(station, progress), progress)
    if action in ('plan', 'playback', 'monitor', 'replan', 'shared_verified_playback'):
        registry.scenario.require_initial_geometry(station)
    if action.startswith('cross_'):
        from source_zero_batch import batch_for
        data = batch_for(station, request, save).handle(action)
    elif action == 'four_glue_excerpt':
        from four_glue_excerpt import load_excerpt
        data=load_excerpt(station)
    elif action == 'catalog':
        data = registry.scenario.decorate_catalog(station.catalog())
        from paper_closed_loop_shared import planning_catalog
        paper_methods = planning_catalog(station)
        paper_spec = paper_methods[0]
        from current_verified_playback import CurrentVerifiedPlayback
        data['shared_verified_batches'] = CurrentVerifiedPlayback(station).catalog()
        joint_tasks=sorted({t for b in data['shared_verified_batches']for t in b['task_ids']})
        paper_spec['layered_route_scope']['joint_verified_task_count']=len(joint_tasks)
        paper_spec['layered_route_scope']['joint_verified_task_ids']=joint_tasks
        from dead_end_status import project_dead_end_status
        data['dead_end_catalog'] = project_dead_end_status(station, verified_task_ids=joint_tasks)
        disposition=data['dead_end_catalog'];summary=disposition['summary']
        data['shared_verified_scope'] = dict(source_count=summary['source_count'],active_count=summary['active_count'],
            deferred_count=summary['deferred_count'],deferred_task_ids=summary['deferred_task_ids'],
            deferred_counts_by_reason=summary['deferred_counts_by_reason'],
            pending_specialty_count=summary['pending_specialty_count'],pending_specialty_task_ids=summary['pending_specialty_task_ids'],
            pending_count=summary['active_count']-len(joint_tasks),covered_count=len(joint_tasks),current_profile_only=True)
        for seam in data['seams']:
            if seam['seam_id'] in disposition['source_task_dispositions']:
                seam.update(disposition['source_task_dispositions'][seam['seam_id']])
        data['layered_route_scope'] = paper_spec['layered_route_scope']
        data['paper_planning_algorithms'] = paper_methods
        data['allocation_algorithms'].append(paper_spec)
        if not station.routes():
            for method in data['cooperative_planning_algorithms']:
                method.update(enabled=False, unavailable_reason='当前输入没有已验完整轨迹；请使用连续规划生成并核验新路线。')
        for option in data['process_reference_options']:
            option['enabled'] = option['id'] != 'pvc_surface' or bool(station.source['assets'].get('glue_overlay'))
    elif action == 'fleet_refine':
        from glueplan.station_fleet import refine
        data=refine(station,request,progress)
    elif action == 'paper_plan':
        from paper_closed_loop_shared import plan as run_paper_plan
        strategy = _paper_mode_strategy(station, request)
        data = run_paper_plan(station,request,progress,mode_strategy=strategy)
        _attach_paper_inference_summary(station, data, strategy)
    elif action in ('paper_continue','paper_optimize_cycle'):
        from paper_cooperative_runtime import continue_plan
        optimize=action=='paper_optimize_cycle'
        strategy = _paper_mode_strategy(station, request)
        data = continue_plan(station,request,progress,generate_pending=not optimize,
            allow_temporal_reassignment=not optimize,mode_strategy=strategy)
        _attach_paper_inference_summary(station, data, strategy)
    elif action == 'fleet_retime' or (action == 'paper_export' and 'fleet_scope' in request):
        if action == 'fleet_retime':
            from glueplan.station_fleet import retime
            data=retime(station,request,progress)
        else:
            from glueplan.fleet_export import export_fleet
            data=export_fleet(station,request)
        station.sync_geometry()
        return materialize_export_files(registry.scenario.attach_result(data),station.results_dir)
    elif action == 'paper_export':
        from paper_closed_loop_shared import export as export_paper_plan
        data = export_paper_plan(station,request)
    elif action == 'shared_verified_playback':
        from current_verified_playback import DOMAIN, CurrentVerifiedPlayback
        if request.get('execution_domain') != DOMAIN:
            raise RequestError('BAD_EXECUTION_DOMAIN','已验共轨批次仅允许路线仿真。')
        data = CurrentVerifiedPlayback(station).playback(request.get('batch_id'))
    elif action == 'shared_verified_export':
        from current_verified_playback import DOMAIN, CurrentVerifiedPlayback
        if request.get('execution_domain') != DOMAIN:
            raise RequestError('BAD_EXECUTION_DOMAIN','已验共轨批次仅允许路线仿真导出。')
        data = CurrentVerifiedPlayback(station).export(request.get('batch_id'))
    elif action == 'export':
        from cross_side_batch import CrossSideBatch, run_file
        summary = read(run_file(station, request['run_id']))['summary']
        if summary['action'] in ('cross_allocate', 'cross_plan'):
            from source_zero_batch import batch_for
            data = batch_for(station, summary, save).export(summary)
        else:
            data = station.export(request)
    elif action == 'playback':
        data = station.replay.start(request)
    elif action == 'monitor':
        data = station.replay.monitor(request, progress)
    elif action == 'replan':
        data = station.replay.replan(request, progress)
    else:
        data = station.run(action, request, progress)
    if action in ('paper_plan','paper_continue','paper_optimize_cycle'):
        from paper_closed_loop_shared import sync_verified_timetable
        try:
            sync_verified_timetable(station,data)
        except PermissionError as exc:
            data['timetable_write_error']=str(exc)
            progress(dict(stage='timetable_write_error',message='共同时间表文件写入受限，请关闭占用文件后重新导出。'))
    if action in ('paper_plan', 'paper_continue', 'paper_optimize_cycle',
                  'shared_verified_playback', 'shared_verified_export', 'paper_export'):
        from dead_end_status import project_dead_end_status, append_dead_end_export
        data['dead_end_catalog'] = project_dead_end_status(station, result=data)
        if action in ('shared_verified_export', 'paper_export'):
            append_dead_end_export(data, station)
    station.sync_geometry()
    if action not in ('shared_verified_playback','shared_verified_export','paper_plan','paper_continue','paper_optimize_cycle','paper_export'):
        data = sanitize_reference_output(data, request)
    data = registry.scenario.attach_result(data)
    if action in ('export', 'shared_verified_export', 'paper_export'):
        data = materialize_export_files(data, station.results_dir)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--results-dir', required=True, type=Path)
    args = parser.parse_args()
    registry = initialize_registry(args.workspace, args.results_dir)
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8', newline='\n')

    def emit(value):
        print(encoded(value), flush=True)

    for line in sys.stdin:
        request_id = None
        request = None
        try:
            request = json.loads(line)
            if isinstance(request, dict):
                request_id = request.get('id')
            def progress(data):
                emit({'id': request_id, 'event': 'progress', 'data': data})
            data = execute_request(registry, request, progress)
            emit({'id': request_id, 'ok': True, 'data': data})
        except RequestError as exc:
            emit({'id': request_id, 'ok': False, 'error': {'code': exc.code, 'message': str(exc)}})
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
            import traceback
            frames=traceback.extract_tb(exc.__traceback__)[-4:]
            location=' > '.join(f'{Path(f.filename).name}:{f.lineno} {f.name}' for f in frames)
            action=request.get('action') if isinstance(request,dict) else None
            message=f'{type(exc).__name__}: {exc} [{action} | {location}]'
            print(message, file=sys.stderr)
            emit({'id': request_id, 'ok': False, 'error': {'code': 'PLANNER_ERROR', 'message': message}})


if __name__ == '__main__':
    main()
