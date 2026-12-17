"""Fresh inter-robot checks without loading the vehicle triangle arrays.

This module supplies ONLY pair evidence. The vehicle, self-collision, process
pose and other-park obligations remain with the admitted full-route receipts.
All distances are sampled rigid CAD distances, not a continuous-time theorem
or a PhysX/real-machine observation. Nothing is installed into formal evidence.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import re
from time import perf_counter

from evidence import PHASES, SCENARIOS, TICK_S, WARNING_M, eligible


SAMPLE_STEP_S = .05
DISTANCE_CAP_M = .05


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def _file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _current_pose_fingerprint(station):
    from source_contract import pose_fingerprint
    return pose_fingerprint(station.root)


def _cad_manifest(station):
    """A present current receipt is authoritative; do not mask corrupt entries."""
    receipt = getattr(station, 'park_receipt', None)
    if isinstance(receipt, dict) and 'geometry_metadata' in receipt:
        metadata = receipt['geometry_metadata']
        if (not receipt.get('passed') or not isinstance(metadata, dict)
                or not isinstance(metadata.get('cad'), dict)):
            raise ValueError('Current park CAD receipt is malformed.')
        return deepcopy(metadata['cad']), 'current_frame_park_receipt'
    path = Path(station.root) / 'station/park_verification.json'
    if not path.is_file():
        # CAD identity is an input, not a claim that the initial pose passed.
        from geometry import AUXILIARY, LOGOS, PRIMARY, TOOL
        manifest_file = Path(station.root) / 'cad/manifest.json'
        manifest = json.loads(manifest_file.read_text(encoding='utf-8-sig'))
        profile = station.scenario.profile.to_dict()
        if (_file_sha(manifest_file) != profile['source_evidence_sha256']['base_cad_manifest']
                or manifest.get('source_units') != 'mm'):
            raise ValueError('Registered robot CAD manifest identity or units changed.')
        expected = {}
        for name in (*PRIMARY, *AUXILIARY, TOOL):
            labels = LOGOS.get(int(name[-1]), ()) if name in PRIMARY[1:] else ()
            sources = {}
            for tag in (name, *labels):
                record = manifest['components'][tag]
                if record['obj'] != 'meshes/' + tag + '.obj':
                    raise ValueError('Registered CAD component path changed: ' + tag)
                sources[tag + '.obj'] = record['sha256']
            expected[name] = dict(sources=sources)
        return expected, 'registered_CAD_manifest_no_geometry_qualification'
    receipt = json.loads(path.read_text(encoding='utf-8-sig'))
    if not receipt.get('passes') or not isinstance(receipt.get('geometry', {}).get('cad'), dict):
        raise ValueError('Source park CAD receipt is missing or malformed.')
    return deepcopy(receipt['geometry']['cad']), 'source_park_CAD_hashes_only'


def _verified_source_paths(cad_dir, expected, primary, auxiliary, tool, logos):
    names = (*primary, *auxiliary, tool)
    if set(expected) != set(names):
        raise ValueError('Robot CAD receipt must cover every primary, auxiliary and tool part.')
    grouped = []
    for name in names:
        if not isinstance(expected[name], dict):
            raise ValueError(f'Invalid CAD manifest entry: {name}.')
        labels = logos.get(int(name[-1]), ()) if name in primary[1:] else ()
        paths = [Path(cad_dir) / 'meshes' / (tag + '.obj') for tag in (name, *labels)]
        sources = expected[name].get('sources')
        if not isinstance(sources, dict) or set(sources) != {p.name for p in paths}:
            raise ValueError(f'CAD source list differs for {name}; logos may not be omitted.')
        for path in paths:
            digest = sources[path.name]
            if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
                raise ValueError(f'Invalid source SHA256 for {path.name}.')
            if not path.is_file() or _file_sha(path) != digest:
                raise ValueError(f'Robot CAD SHA256 mismatch: {path.name}.')
        grouped.append((name, paths))
    return grouped


def _load_robot_geometry(station, progress):
    """Use the exact StationGeometry.load robot part builder, without its body IO."""
    from geometry import AUXILIARY, LOGOS, PRIMARY, TOOL, StationGeometry, _cad_part

    began = perf_counter()
    expected, receipt_source = _cad_manifest(station)
    grouped = _verified_source_paths(Path(station.root) / 'cad', expected,
                                     PRIMARY, AUXILIARY, TOOL, LOGOS)
    parts, actual = [], {}
    for index, (name, paths) in enumerate(grouped):
        progress({'stage': 'pair_geometry_load', 'completed': index, 'total': len(grouped),
                  'message': f'载入机间核验CAD：{name}（不载入车身网格）'})
        part = _cad_part(name, paths)
        item = {'sources': {p.name: _file_sha(p) for p in paths},
                'source_vertices': part.source_vertices, 'hull_vertices': part.hull_vertices,
                'hull_facets': part.hull_facets, 'tessellated_facets': len(part.mesh[1])}
        if (item['sources'] != expected[name]['sources'] or
                (receipt_source != 'registered_CAD_manifest_no_geometry_qualification' and item != expected[name])):
            raise ValueError(f'Robot CAD changed during load or builder differs: {name}.')
        parts.append(part)
        actual[name] = item
    metadata = {'cad': actual, 'vehicle': {}, 'cap_m': DISTANCE_CAP_M,
                'vehicle_loaded': False, 'pair_only': True, 'cad_receipt_source': receipt_source,
                'scope': 'full robot CAD convex enclosures, inter-robot queried poses only; sampled geometry'}
    geometry = StationGeometry(parts, [], cap_m=DISTANCE_CAP_M, metadata=metadata)
    progress({'stage': 'pair_geometry_load', 'completed': len(grouped), 'total': len(grouped),
              'message': '机器人CAD已核验；车身安全沿用各完整单机路线证据，不在本模块重复载入'})
    return geometry, metadata, perf_counter() - began


def _route_times(route):
    """All interpolation knots and true duration; phase boundaries are not lost."""
    offset, knots, previous = 0., [0.], None
    for name in PHASES:
        phase = route.get('phases', {}).get(name, {})
        times, states = phase.get('t_s'), phase.get('q')
        if (not isinstance(times, list) or len(times) < 1 or not isinstance(states, list)
                or len(times) != len(states) or times[0] != 0.
                or any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))
                or any(not isinstance(q, list) or len(q) != 7
                       or any(type(v) not in (int, float) or not isfinite(v) for v in q) for q in states)):
            raise ValueError(f'Invalid complete-route phase: {name}.')
        if previous is not None and any(abs(a - b) > 1e-9 for a, b in zip(previous, states[0])):
            raise ValueError(f'Route has a discontinuous phase boundary before {name}.')
        knots.extend(offset + float(t) for t in times)
        previous = states[-1]
        offset += times[-1]
    if offset <= 0:
        raise ValueError('A complete route must have positive duration.')
    return tuple(sorted(set(knots))), float(offset)


def _synchronous_times(knots_a, end_a, knots_b, end_b, shift_s, *, step_s=SAMPLE_STEP_S):
    """The rounded scheduling tail holds the checked final park configuration."""
    if not isfinite(step_s) or step_s <= 0:
        raise ValueError('Sample step must be finite and positive.')
    lo, hi = max(0., shift_s), min(end_a, shift_s + end_b)
    if hi < lo:
        return ()
    count = max(1, int(ceil((hi - lo) / step_s)))
    values = {lo, hi, *(lo + (hi - lo) * i / count for i in range(1, count))}
    values.update(t for t in knots_a if lo <= t <= hi)
    values.update(t + shift_s for t in knots_b if lo <= t + shift_s <= hi)
    return tuple(sorted(values))


class PairGeometryOracle:
    """Callable fresh pair checker. Offset = start(b)-start(a), in TICK_S ticks.

    ``routes`` is the current worker mapping ``id -> (candidate, route, origin)``.
    Only pose-bound, admitted full routes may be used. Independent common body
    translations do not change either fixed robot trajectory, so all three
    pair-scenario entries share the same check; this does not upgrade unary
    nominal evidence to robust evidence. Construct a new oracle after changes.
    """

    def __init__(self, station, routes, progress=lambda _: None, *, mode='robust'):
        if mode not in ('nominal', 'robust'):
            raise ValueError('Pair geometry mode must be nominal or robust.')
        if not getattr(station, 'park_valid', False):
            raise ValueError('Verified current fixed-park geometry is required.')
        self.station, self.progress, self.mode = station, progress, mode
        self.pose_fingerprint = station.pose_fingerprint
        self.scene_id = station.scene_id
        self.contract_sha256 = station.simulation_contract_sha256
        if _current_pose_fingerprint(station) != self.pose_fingerprint:
            raise ValueError('Station pose fingerprint is stale.')
        admitted = station.routes()
        self._routes, self._by_hash, self._timing = {}, {}, {}
        for key, entry in routes.items():
            candidate, route, origin = deepcopy(entry)
            if (candidate.get('id') != key or candidate.get('robot_id') != route.get('robot_id')
                    or candidate.get('seam_id') != route.get('segment_id') or not eligible(candidate, mode)
                    or key not in admitted or _digest(admitted[key][0]) != _digest(candidate)
                    or _digest(admitted[key][1]) != _digest(route)):
                raise ValueError(f'Pair input is not an admitted {mode} full-route receipt: {key}.')
            knots, duration = _route_times(route)
            if any(abs(candidate[k] - route['phases'][phase]['t_s'][-1]) > 1e-9
                   for k, phase in zip(('approach_s', 'process_s', 'exit_s'), PHASES)):
                raise ValueError(f'Candidate durations differ from route: {key}.')
            park = station.parks[candidate['robot_id']]['q']
            if (any(abs(a - b) > 1e-9 for a, b in zip(route['phases']['approach']['q'][0], park))
                    or any(abs(a - b) > 1e-9 for a, b in zip(route['phases']['exit']['q'][-1], park))):
                raise ValueError(f'Complete route does not start/end at the verified park: {key}.')
            route_hash = _digest(route)
            self._routes[key] = (candidate, route, origin, route_hash)
            self._by_hash[route_hash] = route
            self._timing[key] = (knots, duration, ceil(duration / TICK_S) * TICK_S)
        if not self._routes:
            raise ValueError('At least one admitted full route is required.')
        self.geometry, self.metadata, self.load_wall_s = _load_robot_geometry(station, progress)
        if _current_pose_fingerprint(station) != self.pose_fingerprint:
            raise ValueError('Station pose inputs changed during CAD construction.')
        self.oracle_sha256 = _file_sha(Path(__file__))
        self.source_fingerprint = _digest({'pose_fingerprint': self.pose_fingerprint,
            'scene_id': self.scene_id, 'simulation_contract_sha256': self.contract_sha256,
            'mode': mode, 'cad': self.metadata['cad'], 'oracle_sha256': self.oracle_sha256,
            'routes': {k: entry[3] for k, entry in sorted(self._routes.items())},
            'sample_step_s': SAMPLE_STEP_S, 'distance_cap_m': DISTANCE_CAP_M})
        self._arm = lru_cache(maxsize=24)(self._make_arm)
        self._pose = lru_cache(maxsize=9000)(self._make_pose)
        self._checked = lru_cache(maxsize=2048)(self._check_pair)
        self._call_count, self._call_wall_s = 0, 0.

    def _make_arm(self, route_hash):
        from kinematics import load_arm
        from source_contract import configure_arm
        route = self._by_hash[route_hash]
        return configure_arm(load_arm(route['robot_id'], route['tool_symbol']), route['robot_id'])

    def _make_pose(self, route_hash, local_time_s):
        from schedule_station import sample_q
        route = self._by_hash[route_hash]
        return self.geometry.pose(self._arm(route_hash), sample_q(route, local_time_s)[0])

    def _check_pair(self, a, b, offset_ticks):
        began = perf_counter()
        ca, ra, _, ha = self._routes[a]
        cb, rb, _, hb = self._routes[b]
        if ca['robot_id'] == cb['robot_id']:
            raise ValueError('Inter-robot pair checker cannot certify same-robot overlap.')
        ka, da, ea = self._timing[a]
        kb, db, eb = self._timing[b]
        shift_s = offset_ticks * TICK_S
        times = _synchronous_times(ka, ea, kb, eb, shift_s)
        minimum, minimum_capped, minimum_pair, minimum_time = None, False, None, None
        intersecting, query_count = False, 0
        for index, ts in enumerate(times):
            # Holding through the ceil-to-tick tail is explicit and equals the
            # already checked final park. Keys retain actual local times.
            pa = self._pose(ha, min(da, max(0., ts)))
            pb = self._pose(hb, min(db, max(0., ts - shift_s)))
            clearance = self.geometry.pair_clearance(pa, pb)
            value = float(clearance.distance_m)
            if not isfinite(value) or value < 0:
                raise RuntimeError('Inter-robot CAD query returned an invalid distance.')
            if minimum is None or value < minimum:
                minimum, minimum_capped = value, bool(clearance.capped)
                minimum_pair, minimum_time = clearance.pair, ts
            intersecting |= bool(clearance.intersecting)
            query_count += int(clearance.query_count)
            if index % 100 == 0:
                self.progress({'stage': 'pair_check', 'completed': index, 'total': len(times),
                               'message': f'机间全臂采样：{ca["robot_id"]} / {cb["robot_id"]}'})
        self.progress({'stage': 'pair_check', 'completed': len(times), 'total': len(times),
                       'message': f'机间全臂采样完成：{ca["robot_id"]} / {cb["robot_id"]}'})
        forbidden = [[offset_ticks, offset_ticks]] if minimum is not None and minimum < WARNING_M else []
        reference = _digest({'source': self.source_fingerprint, 'a': a, 'b': b, 'offset_ticks': offset_ticks})
        return {'a': a, 'b': b, 'method': 'sampled_geometry',
                'evidence_ref': f'abb_pair_only_CAD_phase_knots_50ms#{reference}',
                'checked_clearance_m': WARNING_M,
                'by_scenario': {s: {'offset_bounds': [offset_ticks, offset_ticks],
                                    'forbidden': deepcopy(forbidden)} for s in SCENARIOS},
                'min_actual': minimum, 'minimum_sampled_clearance_m': minimum,
                'minimum_is_capped_lower_bound': minimum_capped,
                'minimum_pair': list(minimum_pair) if minimum_pair is not None else None,
                'minimum_global_time_s': minimum_time, 'sample_count': len(times),
                'sample_step_s': SAMPLE_STEP_S, 'distance_cap_m': DISTANCE_CAP_M,
                'fcl_query_count': query_count, 'geometric_overlap': intersecting,
                'offset_ticks': offset_ticks, 'offset_s': shift_s,
                'overlap_interval_s': [times[0], times[-1]] if times else None,
                'separated_by_verified_park_contract': not bool(times),
                'route_sha256': {a: ha, b: hb}, 'source_fingerprint': self.source_fingerprint,
                'oracle_sha256': self.oracle_sha256,
                'pose_fingerprint': self.pose_fingerprint, 'scene_id': self.scene_id,
                'simulation_contract_sha256': self.contract_sha256,
                'unary_mode': self.mode, 'vehicle_loaded': False,
                'scenario_reuse_reason': 'common vehicle translations do not change the supplied fixed robot q(t)',
                'scope': 'sampled full-robot pair geometry; vehicle/self/process/park rely on admitted unary receipts',
                'continuous_time_guarantee': False, 'physical_execution_authorized': False,
                'oracle_wall_s': perf_counter() - began}

    def __call__(self, a_candidate_id, b_candidate_id, offset_ticks):
        if type(offset_ticks) is not int:
            raise ValueError('Relative start offset must be an integer tick count.')
        if (self.station.pose_fingerprint != self.pose_fingerprint or self.station.scene_id != self.scene_id
                or self.station.simulation_contract_sha256 != self.contract_sha256):
            raise ValueError('Station context changed; construct a new pair geometry oracle.')
        if a_candidate_id == b_candidate_id or a_candidate_id not in self._routes or b_candidate_id not in self._routes:
            raise ValueError('Pair query must identify two distinct admitted route IDs.')
        a, b, offset = a_candidate_id, b_candidate_id, offset_ticks
        if a > b:
            a, b, offset = b, a, -offset
        began = perf_counter()
        before = self._checked.cache_info().hits
        result = deepcopy(self._checked(a, b, offset))
        result['cache_hit'] = self._checked.cache_info().hits > before
        self._call_count += 1
        self._call_wall_s += perf_counter() - began
        return result

    def stats(self):
        return {'source_fingerprint': self.source_fingerprint, 'vehicle_loaded': False,
                'cad_part_count': len(self.geometry.parts), 'load_wall_s': self.load_wall_s,
                'call_count': self._call_count, 'call_wall_s': self._call_wall_s,
                'pose_cache': self._pose.cache_info()._asdict(),
                'call_cache': self._checked.cache_info()._asdict()}
