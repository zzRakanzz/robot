"""Versioned planner plug-in contract, independent from task allocation."""
from importlib import import_module
from copy import deepcopy
import json
from math import isfinite
from time import perf_counter

from evidence import SCENARIOS, TICK_S, WARNING_M


DEFAULT_PLANNER = 'side_priority_time_reservation'
PLANNERS = {
    DEFAULT_PLANNER: {
        'id': DEFAULT_PLANNER, 'name': '分侧优先级时间预约协同规划', 'enabled': True,
        'description': '复用完整单机路线，同侧依次建立时空预约，再检查跨侧干涉；保持连续胶路几何。',
        'input_schema_version': 1, 'implementation': ('cooperative_reservation', 'solve_reservations')},
    'cooperative_algorithm_2': {
        'id': 'cooperative_algorithm_2', 'name': '协同算法2（待接入）', 'enabled': False,
        'description': '预留统一协同规划接口。', 'input_schema_version': 1},
    'cooperative_algorithm_3': {
        'id': 'cooperative_algorithm_3', 'name': '协同算法3（待接入）', 'enabled': False,
        'description': '预留统一协同规划接口。', 'input_schema_version': 1},
}


def catalog():
    return [{k: v for k, v in spec.items() if k != 'implementation'} for spec in PLANNERS.values()]


def resolve(planner_id):
    spec = PLANNERS.get(planner_id) if isinstance(planner_id, str) else None
    if not spec or not spec.get('enabled') or 'implementation' not in spec:
        raise ValueError('请选择已接入的协同规划算法；预留算法不能运行，也不会自动回退。')
    module, function = spec['implementation']
    solver = getattr(import_module(module), function)
    if not callable(solver):
        raise ValueError('协同规划插件缺少有效调用入口。')
    return spec, solver


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def run(planner_id, scene_id, selected, routes, pairs, mode, robot_sides, *, check_pair=None, progress=lambda _: None):
    """Uniform input and independent admission checks for every future plug-in.

    New planners may select current route modes and query genuine exact-offset
    evidence. They cannot change task owners, unary evidence, scenarios or the
    distance threshold, or invent unobserved inter-robot safety certificates.
    """
    from scenario_risk import audit_schedule

    spec, solver = resolve(planner_id)
    allowed_pairs = {_canonical(pair) for pair in pairs}

    def checked_pair(a, b, offset):
        value = check_pair(a, b, offset) if check_pair is not None else None
        if value is not None:
            allowed_pairs.add(_canonical(value))
        return value

    # Isolate plug-ins from the authoritative source/route dictionaries.
    result, problem = solver(scene_id, list(selected), deepcopy(routes), deepcopy(pairs), mode, dict(robot_sides),
        check_pair=checked_pair if check_pair is not None else None, progress=progress)
    if (not isinstance(result, dict) or not isinstance(problem, dict)
            or result.get('scene_id') != scene_id or problem.get('scene_id') != scene_id
            or type(result.get('has_complete_schedule')) is not bool
            or problem.get('tick_s') != TICK_S
            or problem.get('scenarios') != {'nominal': SCENARIOS[0], 'robust': list(SCENARIOS)}
            or problem.get('warning_distance_m', 0.) < WARNING_M
            or set(problem.get('batch_required_seams', [])) != set(selected)):
        raise ValueError('协同规划插件返回了不匹配的场景、任务或安全条件。')
    for candidate in problem.get('candidates', []):
        key = candidate.get('id')
        if key not in routes or _canonical(candidate) != _canonical(routes[key][0]):
            raise ValueError('协同规划插件修改了原路线或单机核验证据。')
    if any(_canonical(pair) not in allowed_pairs for pair in problem.get('pair_certificates', [])):
        raise ValueError('协同规划插件返回了未实际提供或核验的机间证据。')
    rows = result.get('assignments')
    if not isinstance(rows, list) or any(row.get('candidate_id') not in routes for row in rows):
        raise ValueError('协同规划插件返回了未知执行路线。')
    for row in rows:
        if (type(row.get('start_tick')) is not int or type(row.get('end_tick')) is not int
                or any(type(row.get(name)) not in (int, float) or not isfinite(row[name])
                       for name in ('start_s', 'end_s'))
                or abs(row['start_s'] - row['start_tick'] * TICK_S) > 1e-8
                or abs(row['end_s'] - row['end_tick'] * TICK_S) > 1e-8):
            raise ValueError('协同规划插件的执行秒数与已审计时间网格不一致。')
    if rows:
        began = perf_counter()
        required = SCENARIOS if mode == 'robust' else SCENARIOS[:1]
        audit = audit_schedule(problem, rows, risk_budget=0., scenario_mode=mode,
            hard_scenarios=required, scenario_weights={s: 1. / len(required) for s in required})
        result['interface_audit_wall_s'] = perf_counter() - began
        result['interface_audit'] = audit
        if not audit['valid']:
            raise ValueError('协同规划插件的时间表未通过统一接口的独立安全审计。')
        # Execution fields and displayed performance must come from the same
        # admitted modes/ticks that were audited, never parallel plug-in data.
        for row in rows:
            candidate = routes[row['candidate_id']][0]
            row.update({key: candidate[key] for key in ('approach_s', 'process_s', 'exit_s')})
            row['evidence_ref'] = candidate['certificate']['evidence_ref']
            required = SCENARIOS if mode == 'robust' else SCENARIOS[:1]
            row['clearance_by_scenario_m'] = {s: candidate['certificate']['by_scenario'][s] for s in required}
            row['minimum_reported_clearance_m'] = min(row['clearance_by_scenario_m'].values())
        result.update(makespan_ticks=audit['makespan_ticks'], makespan_s=audit['makespan_ticks'] * TICK_S,
                      empirical_violation_mass=audit['empirical_violation_mass'], risk_budget=0.)
    if result['has_complete_schedule'] and {row['seam_id'] for row in rows} != set(selected):
        raise ValueError('协同规划插件未覆盖当前全部胶路，不能标记完成。')
    return {**result, 'mode': mode, 'scenario_ids': list(SCENARIOS if mode == 'robust' else SCENARIOS[:1]),
            'robot_sides': dict(robot_sides),
            'risk_verified': bool(result['has_complete_schedule'] and result.get('interface_audit', {}).get('valid')),
            'planning_algorithm_id': planner_id, 'planning_algorithm_name': spec['name'],
            'planning_interface_schema_version': 1}, problem
