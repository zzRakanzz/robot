"""Load bound prior receipts and schedule only geometrically checked candidates."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import ceil
from pathlib import Path
from time import perf_counter


SCENARIOS = ('nominal', 'vehicle_y_positive', 'vehicle_y_negative')
SCENARIO_SHIFTS_M = dict(zip(SCENARIOS, ([0., 0., 0.], [0., .001, 0.], [0., -.001, 0.])))
TICK_S = .1
WARNING_M = .01
PHASES = ('approach', 'dispense', 'exit')
SCHEDULE_TIME_LIMIT_S = 2.


def sha256_file(path):
    result = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def durations(route):
    return dict(zip(('approach_s', 'process_s', 'exit_s'),
                    (route['phases'][phase]['t_s'][-1] for phase in PHASES)))


def validate_park_receipt(station, receipt):
    """Prepared evidence is valid only for the exact source and collision assets."""
    paths = {'park_config.json': 'station/park_config.json', 'source_station.json': 'source/source_station.json',
             'geometry.py': 'geometry.py', 'kinematics.py': 'kinematics.py', 'joint_model.json': 'cad/joint_model.json',
             'tool_mount.json': 'cad/tool_mount.json'}
    if not receipt['passes'] or receipt['station_inputs'].keys() != paths.keys():
        return False
    code_station = Path(__file__).resolve().parents[2]/'realistic_station_20261104'
    actual = {name:(code_station if name in ('geometry.py','kinematics.py') else station)/path
              for name,path in paths.items()}
    if not all(sha256_file(actual[name]) == receipt['station_inputs'][name] for name in paths):
        return False
    cad, vehicle = receipt['geometry']['cad'], receipt['geometry']['vehicle']
    for shape in cad.values():
        for mesh, expected in shape['sources'].items():
            if sha256_file(station / 'cad' / 'meshes' / mesh) != expected:
                return False
    if set(vehicle) != {'frame', 'chassis', 'doors'}:
        return False
    base = station.parent / 'assets/car_welding/source_processed'
    return all(sha256_file(base / f'{name}.npz') == entry['npz_sha256'] for name, entry in vehicle.items())


def prepared_routes(station, read, parks, *, park_verified):
    """Merge reproducible prepared route and pair evidence without upgrading scope."""
    inputs = ('station/scene_manifest.json', 'cad/joint_model.json', 'cad/tool_mount.json',
              'station/park_config.json', 'station_config.json')
    paths, pairs = {}, []
    if not park_verified:
        return paths, pairs
    for name in ('schedule_external_pair.json', 'schedule_inside_window.json'):
        receipt = read(station / 'station' / name)
        raw_path = station / 'station' / receipt['source_search']
        signature = sha256()
        for path in [*(station / n for n in inputs), raw_path]:
            signature.update(path.read_bytes())
        signature.update(str(.001).encode())
        if (receipt['problem']['scene_id'] != 'abb_source_' + signature.hexdigest()[:24]
                or receipt['scenario_vehicle_translation_m'] != SCENARIO_SHIFTS_M
                or receipt['problem']['tick_s'] != TICK_S or receipt['problem']['warning_distance_m'] != WARNING_M):
            continue
        raw = read(raw_path)['modes']
        group = {}
        for candidate in receipt['problem']['candidates']:
            route = raw[candidate['route_index']]
            fixed_park = parks[candidate['robot_id']]['q']
            if (route['segment_id'] != candidate['seam_id'] or route['robot_id'] != candidate['robot_id']
                    or any(abs(candidate[k] - v) > 1e-9 for k, v in durations(route).items())
                    or route['phases']['approach']['q'][0] != fixed_park
                    or route['phases']['exit']['q'][-1] != fixed_park):
                raise ValueError(f'Prepared candidate and signed source route differ: {candidate["id"]}')
            group[candidate['id']] = (candidate, route, name)
        paths.update(group)
        pairs.extend(p for p in receipt['problem']['pair_certificates'] if p['a'] in group and p['b'] in group)
    return paths, pairs


def eligible(candidate, mode):
    cert = candidate.get('certificate', {})
    required = SCENARIOS if mode == 'robust' else SCENARIOS[:1]
    return bool(cert.get('returns_to_fixed_park_and_checks_other_parks')
                and cert.get('full_process_pose_checked')
                and all(cert.get('by_scenario', {}).get(s, 0.) >= WARNING_M for s in required))


def local_candidate(candidate_id, route):
    return {'id': candidate_id, 'seam_id': route['segment_id'], 'robot_id': route['robot_id'], **durations(route),
            'certificate': {'method': 'sampled_geometry', 'evidence_ref': f'abb_7d_edge_samples#{candidate_id}',
                            'returns_to_fixed_park_and_checks_other_parks': True, 'full_process_pose_checked': True,
                            'by_scenario': route['by_scenario']}}


def unchecked_pairs(routes, known):
    existing = {frozenset((p['a'], p['b'])) for p in known}
    options = []
    for (a, (ca, ra, _)), (b, (cb, rb, _)) in combinations(routes.items(), 2):
        if ca['robot_id'] == cb['robot_id'] or ca['seam_id'] == cb['seam_id'] or frozenset((a, b)) in existing:
            continue
        options.append((-min(sum(durations(ra).values()), sum(durations(rb).values())), a, b))
    return sorted(options)


def pair_samples(planner, routes, options, *, pair_budget=8):
    """Check complete pair overlap at synchronous samples near aligned starts."""
    from kinematics import load_arm
    from source_contract import configure_arm
    from schedule_station import sample_q

    geometry = planner.geometry

    @lru_cache(maxsize=24)
    def arm(k):
        c, route, _ = routes[k]
        return configure_arm(load_arm(c['robot_id'], route['tool_symbol']), c['robot_id'])

    @lru_cache(maxsize=9000)
    def pose(k, sample):
        route = routes[k][1]
        return geometry.pose(arm(k), sample_q(route, sample * .05)[0])

    pairs = []
    for _, a, b in options[:pair_budget]:
        ta, tb = [ceil(sum(durations(routes[k][1]).values()) / TICK_S) * 2 for k in (a, b)]
        forbidden = []
        for offset in range(-2, 3):
            shift = offset * 2
            if any(geometry.pair_clearance(pose(a, i), pose(b, i - shift)).distance_m < WARNING_M
                   for i in range(max(0, shift), min(ta, shift + tb) + 1)):
                forbidden.append([offset, offset])
        pairs.append({'a': a, 'b': b, 'method': 'sampled_geometry',
                      'evidence_ref': f'abb_50ms_synchronous_samples#{a},{b}', 'checked_clearance_m': WARNING_M,
                      'by_scenario': {s: {'offset_bounds': [-2, 2], 'forbidden': forbidden} for s in SCENARIOS}})
    return pairs


def schedule(scene_id, seam_ids, routes, pairs, mode):
    """Optimize verified work on the checked finite grid, leaving other work pending."""
    from risk.scheduler import parse_problem, solve

    grouped = defaultdict(list)
    for candidate, _, _ in routes.values():
        if candidate['seam_id'] in seam_ids and eligible(candidate, mode):
            grouped[candidate['seam_id']].append(candidate)
    if not grouped:
        return None, None
    candidates = [row for group in grouped.values() for row in group]
    ids = {c['id'] for c in candidates}
    durations_on_grid = {key: min(ceil(sum(c[k] for k in ('approach_s', 'process_s', 'exit_s')) / TICK_S)
                                  for c in rows) for key, rows in grouped.items()}
    problem = {'schema_version': 1, 'scene_id': scene_id, 'required_seams': list(grouped), 'tick_s': TICK_S,
               'horizon_ticks': sum(durations_on_grid.values()) + len(grouped) + 1,
               'warning_distance_m': WARNING_M, 'scenarios': {'nominal': SCENARIOS[0], 'robust': list(SCENARIOS)},
               'candidates': candidates, 'pair_certificates': [p for p in pairs if p['a'] in ids and p['b'] in ids]}
    parsed = parse_problem(problem)
    if len(grouped) <= 10:
        return solve(parsed, mode=mode, node_budget=10000), problem
    return _schedule_large(parsed, mode=mode), problem


def _schedule_large(problem, *, mode):
    """Optimize complete certified modes without enumerating every start tick.

    Every mode returns to its fixed checked park. A complete incumbent therefore
    exists by serial execution of shortest eligible modes. Keep that incumbent
    when the bounded optimizer cannot improve it; never invent overlap evidence.
    """
    from legacy_optimizers import _solver_dependencies
    from risk.scheduler import _relative_cuts, _subtract, _unary_reasons, solve

    began = perf_counter()
    scenarios = (problem.nominal,) if mode == 'nominal' else problem.robust
    candidates = [c for c in problem.candidates if not _unary_reasons(c, problem, scenarios)]
    # The first DFS leaf uses earliest completion and fits inside the serial
    # upper bound. This preserves the original exact interval semantics while
    # spending only one node per required task on the feasible seed.
    seed = solve(problem, mode=mode, node_budget=len(problem.required_seams) + 1)
    if not seed['has_complete_schedule']:
        return seed
    _solver_dependencies()
    import ortools
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    horizon = seed['makespan_ticks']
    starts, selected, intervals = {}, {}, defaultdict(list)
    grouped = defaultdict(list)
    for c in candidates:
        active = model.new_bool_var('select_' + c.id)
        start = model.new_int_var(0, max(0, horizon - c.duration_ticks), 'start_' + c.id)
        if c.duration_ticks > horizon:
            model.add(active == 0)
        end = model.new_int_var(c.duration_ticks, max(c.duration_ticks, horizon), 'end_' + c.id)
        interval = model.new_optional_interval_var(start, c.duration_ticks, end, active, 'mode_' + c.id)
        starts[c.id], selected[c.id] = start, active
        intervals[c.robot_id].append(interval)
        grouped[c.seam_id].append(active)
    for sid in problem.required_seams:
        model.add_exactly_one(grouped[sid])
    for rows in intervals.values():
        model.add_no_overlap(rows)

    # Translate the original integer offset cuts, including their direction,
    # robust-scenario intersection and conservative unknown-pair exclusion.
    pair_constraints = 0
    for a, b in combinations(candidates, 2):
        if a.seam_id == b.seam_id or a.robot_id == b.robot_id:
            continue
        cuts = _relative_cuts(problem, a, b, scenarios)
        allowed = _subtract(((-horizon, horizon),), cuts)
        if allowed != ((-horizon, horizon),):
            model.add_linear_expression_in_domain(
                starts[b.id] - starts[a.id], cp_model.Domain.from_intervals(allowed)
            ).only_enforce_if([selected[a.id], selected[b.id]])
            pair_constraints += 1
    maximum = model.new_int_var(0, horizon, 'makespan')
    for c in candidates:
        model.add(maximum >= starts[c.id] + c.duration_ticks).only_enforce_if(selected[c.id])
    model.minimize(maximum)
    seed_rows = {r['candidate_id']: r for r in seed['assignments']}
    for c in candidates:
        row = seed_rows.get(c.id)
        model.add_hint(selected[c.id], int(row is not None))
        model.add_hint(starts[c.id], row['start_tick'] if row is not None else 0)
    model.add_hint(maximum, horizon)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = SCHEDULE_TIME_LIMIT_S
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 20261105
    status = solver.solve(model)
    status_name = solver.status_name(status)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise RuntimeError('Certified schedule incumbent contradicts CP-SAT model: ' + status_name)
    used_seed = status not in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    if used_seed:
        picks = [(c, seed_rows[c.id]['start_tick']) for c in candidates if c.id in seed_rows]
        lower_bound = seed['initial_lower_bound_ticks']
    else:
        picks = [(c, solver.value(starts[c.id])) for c in candidates if solver.value(selected[c.id])]
        lower_bound = max(seed['initial_lower_bound_ticks'], ceil(solver.best_objective_bound - 1e-8))
    return _checked_schedule_result(problem, mode, scenarios, picks, seed,
        solver_status=status_name, optimal=status == cp_model.OPTIMAL,
        lower_bound=lower_bound, elapsed_s=perf_counter() - began,
        branches=solver.num_branches, conflicts=solver.num_conflicts,
        used_seed=used_seed, pair_constraint_count=pair_constraints, ortools_version=ortools.__version__)


def _checked_schedule_result(problem, mode, scenarios, picks, seed, *, solver_status,
                             optimal, lower_bound, elapsed_s, branches, conflicts,
                             used_seed, pair_constraint_count, ortools_version):
    """Independently verify solver ownership, coverage, intervals and evidence."""
    from risk.scheduler import _relative_cuts, _unary_reasons

    required = set(problem.required_seams)
    by_id = {c.id: c for c in problem.candidates}
    if (len(picks) != len(required) or {c.seam_id for c, _ in picks} != required
            or len({c.seam_id for c, _ in picks}) != len(picks)):
        raise RuntimeError('Incomplete or duplicated CP-SAT schedule coverage')
    ordered = sorted(picks, key=lambda row: (row[1], row[0].robot_id, row[0].id))
    assignments, methods, pair_evidence = [], set(), {}
    for index, (c, start) in enumerate(ordered):
        if (by_id.get(c.id) != c or type(start) is not int or start < 0
                or start + c.duration_ticks > problem.horizon_ticks
                or _unary_reasons(c, problem, scenarios)):
            raise RuntimeError('Invalid candidate or interval in CP-SAT schedule')
        methods.add(c.certificate_method)
        assignments.append({'seam_id': c.seam_id, 'robot_id': c.robot_id, 'candidate_id': c.id,
            'start_tick': start, 'end_tick': start + c.duration_ticks,
            'start_s': start * problem.tick_s, 'end_s': (start + c.duration_ticks) * problem.tick_s,
            'approach_s': c.approach_s, 'process_s': c.process_s, 'exit_s': c.exit_s,
            'minimum_reported_clearance_m': min(c.clearance[s] for s in scenarios), 'evidence_ref': c.evidence_ref})
        for other, other_start in ordered[:index]:
            offset = start - other_start
            if any(lo <= offset <= hi for lo, hi in _relative_cuts(problem, other, c, scenarios)):
                raise RuntimeError('CP-SAT schedule fails independent pair interval verification')
            if start < other_start + other.duration_ticks and other_start < start + c.duration_ticks:
                key = tuple(sorted((c.id, other.id)))
                certificate = problem.pairs[key]
                methods.add(certificate.method)
                pair_evidence['|'.join(key)] = certificate.evidence_ref
    makespan = max(row['end_tick'] for row in assignments)
    lower_bound = min(makespan, max(0, lower_bound))
    optimal = bool(optimal and lower_bound == makespan)
    return {**seed, 'mode': mode, 'status': 'OPTIMAL_ON_GRID' if optimal else 'FEASIBLE_BUDGET',
        'reason_code': 'minimum_makespan_certified' if optimal else 'budget_limit',
        'has_complete_schedule': True, 'assignments': assignments, 'unscheduled_seams': [],
        'makespan_ticks': makespan, 'makespan_s': makespan * problem.tick_s,
        'makespan_lower_bound_ticks': lower_bound, 'nodes_visited': branches, 'node_budget': None,
        'budget_exhausted': not optimal, 'search_elapsed_s': elapsed_s,
        'geometry_evidence_methods': sorted(methods), 'pair_evidence_refs': pair_evidence,
        'solver': 'OR-Tools CP-SAT certified-mode scheduling', 'solver_status': solver_status,
        'solver_time_limit_s': SCHEDULE_TIME_LIMIT_S, 'solver_conflicts': conflicts,
        'ortools_version': ortools_version, 'complete_incumbent_retained': used_seed,
        'independent_interval_verification': True, 'pair_offset_constraint_count': pair_constraint_count,
        'optimality_gap': (makespan - lower_bound) / max(1, makespan),
        'objective_scope': 'maximum_complete_certified_route_finish_on_original_grid'}
