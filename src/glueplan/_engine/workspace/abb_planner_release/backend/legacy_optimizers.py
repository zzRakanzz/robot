"""Apply the supplied allocation optimizers to ABB screening loads."""

from bisect import bisect_left
from functools import lru_cache
from math import fsum, isfinite
from pathlib import Path
import sys
from time import perf_counter

from vendor.cpsat_handoff.process_load import solve_process_load
from vendor.route1026.model import Choice
from vendor.route1026.solver import Config, _BudgetEnd, _Search


ROUTE1026_SOURCE = 'gluing_release_065_20261028/backend/car_welding_demo/allocation_vendor/route1026/solver.py'
CPSAT_SOURCE = 'gluing_release_065_20261028/backend/car_welding_demo/allocation_vendor/cpsat_handoff/process_load.py'
TIME_LIMIT_S = 2.5


def _choices(options, fixed):
    if not fixed or any(not isfinite(v) or v < 0. for v in fixed.values()):
        raise ValueError('Fixed robot workloads must be finite and nonnegative.')
    result = {}
    for seam, choices in options.items():
        if not choices:
            raise ValueError(f'No screening choices for {seam}.')
        robots = set()
        for row in choices:
            robot, cost = row['robot_id'], row['screening_cost']
            if robot not in fixed or robot in robots or not isfinite(cost) or cost <= 0.:
                raise ValueError(f'Invalid or duplicate screening choice for {seam}.')
            robots.add(robot)
            result[seam, robot] = row
    return result


class ScreeningModel:
    """Structural interface to the original ALNS search, separate from its verified-path schema."""

    def __init__(self, options, fixed, originals):
        self.seams, self.robots = tuple(options), tuple(fixed)
        self.fixed = {}
        self.options = {sid: [Choice(rid, sid, 'abb_screening', 'forward', row['screening_cost'])
                              for (seam, rid), row in originals.items() if seam == sid] for sid in self.seams}

    def constraints_ok(self, sequences):
        return all(choice in self.options[choice.seam] and choice.robot == robot
                   for robot, choices in zip(self.robots, sequences) for choice in choices)


class ScreeningLoad:
    def __init__(self, fixed):
        self.fixed = fixed

    @lru_cache(maxsize=8192)
    def route(self, robot, choices, *, estimated=False):
        return self.fixed[robot] + fsum(c.process for c in choices)


class ScreeningSearch(_Search):
    def repair(self, base, order):
        """Collapse equivalent insertion positions for the additive load model."""
        sequences = tuple(tuple(group) for group in base)
        for seam in order:
            self.check()
            best = None
            for choice in self.eligible(seam):
                index = self.model.robots.index(choice.robot)
                group = sequences[index]
                position = bisect_left([c.key for c in group], choice.key)
                candidate = list(sequences)
                candidate[index] = group[:position] + (choice,) + group[position:]
                candidate = tuple(candidate)
                score = self.score(candidate)
                if best is None or score < best[0]:
                    best = score, candidate
            if best is None:
                return None
            sequences = best[1]
        return sequences


def solve_1026(options, fixed):
    originals = _choices(options, fixed)
    began = perf_counter()
    config = Config(mode='alns', seed=1026, time_limit_s=TIME_LIMIT_S, iterations=80)
    model = ScreeningModel(options, fixed, originals)
    oracle = ScreeningLoad(fixed)
    search = ScreeningSearch(model, oracle, config, None, began)
    initializations = 0
    budget_exhausted = False
    try:
        for i in range(2):
            order = sorted(model.seams, key=lambda sid: (len(model.options[sid]),
                           -min(c.process for c in model.options[sid]), sid))
            if i:
                search.rng.shuffle(order)
            candidate = search.repair(tuple(() for _ in model.robots), order)
            if candidate is not None and search.consider(candidate):
                initializations += 1
        search.alns()
    except _BudgetEnd:
        budget_exhausted = True
    finally:
        oracle.route.cache_clear()
    details = {'status': 'FEASIBLE_BUDGET' if search.best is not None else 'NO_INCUMBENT',
               'solver': '1026 ALNS', 'legacy_source': ROUTE1026_SOURCE,
               'method': 'original_adaptive_destroy_repair_with_abb_additive_load_oracle',
               'time_limit_s': TIME_LIMIT_S, 'seed': config.seed, 'budget_exhausted': budget_exhausted,
               'evaluated_count': search.evaluations, 'improvements': search.improvements,
               'completed_destroy_repair_iterations': max(0, search.evaluations - initializations),
               'solver_wall_s': perf_counter() - began, 'native_execution_accepted': False}
    if search.best is None:
        return {}, {**details, 'solver_message': '1026 ALNS did not find a complete screening assignment within budget.'}
    return {c.seam: originals[c.seam, c.robot] for group in search.best for c in group}, details


def _solver_dependencies():
    # Importing kinematics locates the portable station's pinned NumPy and SciPy.
    import kinematics

    local = kinematics.ROOT.parent / 'weldgats_adaptation_20261026' / 'cp_sat_deps'
    if local.is_dir() and str(local) not in sys.path:
        sys.path.append(str(local))


def solve_cpsat(options, fixed, *, preferences=None):
    originals = _choices(options, fixed)
    _solver_dependencies()
    choices = [{'seam_id': seam, 'robot_id': robot, 'process_time_s': row['screening_cost']}
               for (seam, robot), row in originals.items()]
    request = {'robot_ids': list(fixed), 'seam_ids': list(options), 'choices': choices,
               'time_limit_s': TIME_LIMIT_S, 'seed': 20261027, 'fixed_loads_s': fixed}
    if preferences is not None:
        request['preferences'] = [preferences.get((c['seam_id'], c['robot_id']), 0.) for c in choices]
    solved = solve_process_load(request)
    details = {'solver': 'OR-Tools CP-SAT', 'legacy_source': CPSAT_SOURCE,
               'time_limit_s': TIME_LIMIT_S, 'native_execution_accepted': False}
    if solved['status'] not in ('OPTIMAL', 'FEASIBLE'):
        phases = solved['phases']
        failure = phases[0]['status'] if phases else 'NOT_RUN_TIME_LIMIT'
        return {}, {**details, 'status': 'SOLVER_ERROR' if failure in ('MODEL_INVALID', 'INFEASIBLE') else 'NO_INCUMBENT',
                    'solver_message': solved['message'], 'phases': phases}
    diag = solved['diagnostics']
    selected = {}
    for index in solved['selected_choice_indices']:
        c = choices[index]
        seam, robot = c['seam_id'], c['robot_id']
        if seam in selected:
            return {}, {**details, 'status': 'SOLVER_ERROR', 'solver_message': 'Nonunique CP-SAT selection.'}
        selected[seam] = originals[seam, robot]
    if set(selected) != set(options):
        return {}, {**details, 'status': 'SOLVER_ERROR', 'solver_message': 'Incomplete CP-SAT selection.'}
    optimum, bound = diag['estimated_process_makespan_s'], diag['primary_bound_s']
    gap = max(0., optimum - bound) / max(1e-9, optimum)
    status = ('OPTIMAL' if diag['primary_optimal'] else 'OPTIMAL_WITHIN_GAP' if diag['primary_status'] == 'OPTIMAL'
              else 'FEASIBLE_BUDGET')
    return selected, {**diag, **details, 'status': status, 'lower_bound_s': bound, 'optimality_gap': gap,
                      'solver_wall_s': diag['solver_wall_seconds']}
