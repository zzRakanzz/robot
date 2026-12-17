"""Compare allocation methods using the same ABB screening costs."""

from math import isfinite


ALGORITHMS = {
    'rail_greedy': {
        'id': 'rail_greedy', 'name': '轨道感知贪心分配',
        'description': '按胶路长度排序，逐条选取使四机最大估算负荷最小的建议归属。',
    },
    'rail_milp': {
        'id': 'rail_milp', 'name': '轨道感知混合整数分配',
        'description': '使用 HiGHS 求解整段胶路的二元归属，联合最小化四机最大估算负荷。',
    },
    'gluegats_abb': {
        'id': 'gluegats_abb', 'name': 'GlueGATS（ABB适配）',
        'description': '四机器人对照方法。已有 GlueGATS 方法的 ABB 场景适配，使用原图注意力权重与 CP-SAT 完成分配。',
        'method_origin': 'third_party_supplied_method',
        'paper_role': 'baseline',
        'supported_robot_counts': [4],
        'capability_description': '四机器人对照方法',
    },
    'route1026_abb': {
        'id': 'route1026_abb', 'name': '1026 双层分配（ABB适配）',
        'description': '复用原 1026 自适应大邻域搜索，对 ABB 整段胶路反复拆除与重分配。',
    },
    'cpsat_abb': {
        'id': 'cpsat_abb', 'name': 'CP-SAT 整段分配（ABB适配）',
        'description': '使用原 CP-SAT 分配模型思路与 ABB 代价，优化四机最大估算负荷。',
    },
}
# The application explicitly distinguishes provisional ownership relaxation
# from evidence-backed joint-risk scheduling for this research method.
RESEARCH_ALGORITHMS = {
    'scenario_risk_abb': {
        'id': 'scenario_risk_abb', 'name': '情景耦合风险约束分配与调度',
        'description': '研究原型，以完整轨迹和共同扰动情景选择机器人与开工时刻，最小化末机时间；须在同一轨迹证据条件下评估。',
        'method_origin': 'project_research_prototype',
        'paper_role': 'research_candidate',
        'requires_complete_risk_context_for_execution': True,
    },
}
def catalog(robot_count):
    if type(robot_count) is not int or robot_count < 1:
        raise ValueError('A positive execution robot count is required')
    return [dict(item, enabled=(item.get('supported_robot_counts') is None
                 or robot_count in item['supported_robot_counts']))
            for item in (*ALGORITHMS.values(), *RESEARCH_ALGORITHMS.values())]


SCOPE = 'verified_route_duration_plus_provisional_rail_screening_cost'
TIME_LIMIT_S = 2.5
NODE_LIMIT = 4000
RELATIVE_GAP = .003


def _loads(fixed, assignments):
    loads = dict(fixed)
    for choice in assignments.values():
        loads[choice['robot_id']] += choice['screening_cost']
    return loads


def _greedy(options, fixed):
    loads, assigned = dict(fixed), {}
    for seam, choices in options.items():
        chosen = min(choices, key=lambda c: (max(max(loads.values()), loads[c['robot_id']] + c['screening_cost']),
                                             loads[c['robot_id']] + c['screening_cost'], c['robot_id']))
        loads[chosen['robot_id']] += chosen['screening_cost']
        assigned[seam] = chosen
    return assigned, {'status': 'HEURISTIC_FEASIBLE'}


def _milp(options, fixed):
    from kinematics import np  # Initialise the station's packaged numerical dependencies.
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    robots = {robot: index for index, robot in enumerate(fixed)}
    columns = [(seam, choice) for seam in options for choice in options[seam]]
    seam_rows = {seam: index for index, seam in enumerate(options)}
    count = len(columns)
    seam_count = len(options)
    robot_count = len(robots)
    row_indices, col_indices, coefficients = [], [], []
    for column, (seam, choice) in enumerate(columns):
        row_indices.extend((seam_rows[seam], seam_count + robots[choice['robot_id']]))
        col_indices.extend((column, column))
        coefficients.extend((1., choice['screening_cost']))
    for robot_index in robots.values():
        row_indices.append(seam_count + robot_index)
        col_indices.append(count)
        coefficients.append(-1.)
    matrix = coo_matrix((coefficients, (row_indices, col_indices)), shape=(seam_count + robot_count, count + 1)).tocsc()
    lower = np.r_[np.ones(seam_count), np.full(robot_count, -np.inf)]
    upper = np.r_[np.ones(seam_count), [-fixed[robot] for robot in robots]]
    result = milp(np.r_[np.zeros(count), 1.], integrality=np.r_[np.ones(count, dtype=int), 0],
                  bounds=Bounds(np.zeros(count + 1), np.r_[np.ones(count), np.inf]),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={'time_limit': TIME_LIMIT_S, 'node_limit': NODE_LIMIT, 'mip_rel_gap': RELATIVE_GAP})
    details = {'solver': 'scipy.optimize.milp/HiGHS', 'solver_message': str(result.message),
               'time_limit_s': TIME_LIMIT_S, 'node_limit': NODE_LIMIT, 'relative_gap_target': RELATIVE_GAP}
    if result.x is None or result.status not in (0, 1):
        return {}, {**details, 'status': 'NO_INCUMBENT' if result.status == 1 else 'SOLVER_ERROR'}
    assigned = {}
    selected = result.x[:count]
    if not np.isfinite(result.x).all() or np.any(abs(selected - np.round(selected)) > 1e-6):
        return {}, {**details, 'status': 'SOLVER_ERROR', 'solver_message': 'No valid integer incumbent.'}
    for index, value in enumerate(selected):
        if value < .5:
            continue
        seam, choice = columns[index]
        if seam in assigned:
            return {}, {**details, 'status': 'SOLVER_ERROR', 'solver_message': 'Multiple choices for one seam.'}
        assigned[seam] = choice
    if len(assigned) != seam_count or max(_loads(fixed, assigned).values()) > result.x[-1] + 1e-6:
        return {}, {**details, 'status': 'SOLVER_ERROR', 'solver_message': 'Incomplete or inconsistent incumbent.'}
    gap = getattr(result, 'mip_gap', None)
    gap = float(gap) if gap is not None and isfinite(gap) else None
    bound = getattr(result, 'mip_dual_bound', None)
    bound = float(bound) if bound is not None and isfinite(bound) else None
    status = 'FEASIBLE_BUDGET' if result.status == 1 else 'OPTIMAL_WITHIN_GAP' if gap and gap > 1e-9 else 'OPTIMAL'
    return assigned, {**details, 'status': status, 'optimality_gap': gap, 'lower_bound_s': bound}


def _solve(algorithm_id, options, fixed, gluegats_context):
    if algorithm_id == 'rail_milp':
        return _milp(options, fixed)
    if algorithm_id == 'gluegats_abb':
        from legacy_gluegats import solve_gluegats
        return solve_gluegats(options, fixed, **gluegats_context)
    from legacy_optimizers import solve_1026, solve_cpsat
    return (solve_1026 if algorithm_id == 'route1026_abb' else solve_cpsat)(options, fixed)


def assign(algorithm_id, options, fixed, *, gluegats_context=None, risk_context=None):
    if algorithm_id not in ALGORITHMS and algorithm_id not in RESEARCH_ALGORITHMS:
        raise ValueError(f'Unknown allocation algorithm: {algorithm_id}')
    risk_method = algorithm_id == 'scenario_risk_abb'
    if risk_method:
        from scenario_risk import solve_risk_allocation
        assigned, details = solve_risk_allocation(options, fixed, risk_context=risk_context)
    elif not options:
        assigned, details = {}, {'status': 'NO_PROVISIONAL_TASKS'}
    elif algorithm_id == 'rail_greedy':
        assigned, details = _greedy(options, fixed)
    else:
        try:
            assigned, details = _solve(algorithm_id, options, fixed, gluegats_context)
            if assigned and (assigned.keys() != options.keys() or any(
                choice not in options[seam] for seam, choice in assigned.items()
            )):
                assigned, details = {}, {'status': 'SOLVER_ERROR', 'solver_message': 'Invalid assignment candidates.'}
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            assigned, details = {}, {'status': 'SOLVER_ERROR', 'solver_message': str(exc)}
    loads = _loads(fixed, assigned)
    complete = len(assigned) == len(options)
    return assigned, {**details, 'scope': details.get('scope', SCOPE), 'maximum_robot_load_s': max(loads.values()) if complete else None,
                      'robot_loads_s': loads if complete else None, 'fixed_verified_loads_s': fixed,
                      'provisional_count': len(assigned), 'provisional_requested_count': len(options)}
