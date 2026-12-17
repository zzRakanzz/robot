"""One-process performance fixture; all geometry evidence here is synthetic.

No CAD is loaded and these inputs must never be added to station evidence.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'realistic_station_20261104'))

from allocation import assign
import scenario_risk


def fixture(count):
    scenarios = ('nominal', 'shared_vehicle_y_positive', 'shared_vehicle_y_negative')
    candidates, options = [], {}
    for index in range(count):
        seam = f'S{index:03}'
        options[seam] = []
        for rank, robot in enumerate((f'R{index % 4 + 1}', f'R{(index + 1) % 4 + 1}')):
            seconds = 2 + index % 4 + rank
            cid = f'{seam}.{robot}'
            candidates.append({'id': cid, 'seam_id': seam, 'robot_id': robot,
                'approach_s': 1., 'process_s': seconds - 1.5, 'exit_s': .5,
                'certificate': {'method': 'sampled_geometry',
                    'evidence_ref': 'SYNTHETIC_PERFORMANCE_NOT_CAD:' + cid,
                    'returns_to_fixed_park_and_checks_other_parks': True,
                    'full_process_pose_checked': True,
                    'by_scenario': dict(zip(scenarios, (.025, .019, .018)))}})
            options[seam].append({'robot_id': robot, 'screening_cost': float(seconds)})
    horizon = sum(min(c['screening_cost'] for c in choices) for choices in options.values())
    pairs = []
    for a, b in combinations(candidates, 2):
        if a['robot_id'] == b['robot_id'] or a['seam_id'] == b['seam_id']:
            continue
        pairs.append({'a': a['id'], 'b': b['id'], 'method': 'sampled_geometry',
            'checked_clearance_m': .01, 'evidence_ref': 'SYNTHETIC_PERFORMANCE_NOT_CAD:all_relative_offsets',
            'by_scenario': {s: {'offset_bounds': [-int(horizon), int(horizon)], 'forbidden': []} for s in scenarios}})
    return {'schema_version': 1, 'scene_id': f'synthetic_performance_{count}_not_station',
        'required_seams': list(options), 'tick_s': 1., 'horizon_ticks': int(horizon),
        'warning_distance_m': .01, 'scenarios': {'nominal': scenarios[0], 'robust': list(scenarios)},
        'scenario_weight_source': 'synthetic_performance_design_only',
        'candidates': candidates, 'pair_certificates': pairs}, options


def baseline_schedule(raw, selected):
    candidates = {(row['seam_id'], row['robot_id']): row for row in raw['candidates']}
    ends, rows = dict.fromkeys(('R1', 'R2', 'R3', 'R4'), 0), []
    for sid, choice in selected.items():
        robot = choice['robot_id']
        c = candidates[sid, robot]
        start = ends[robot]
        duration = int(sum(c[k] for k in ('approach_s', 'process_s', 'exit_s')))
        ends[robot] += duration
        rows.append({'seam_id': sid, 'robot_id': robot, 'candidate_id': c['id'],
                     'start_tick': start, 'end_tick': start + duration})
    return rows


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    np, *_ = scenario_risk._dependencies()  # Warm the same numerical runtime for all timed methods.
    dependency_loader = scenario_risk._dependencies
    solver_calls = []

    def measured_dependencies():
        dependencies = list(dependency_loader())
        actual_milp = dependencies[3]

        def measured_milp(*args, **kwargs):
            began = perf_counter()
            try:
                return actual_milp(*args, **kwargs)
            finally:
                solver_calls.append(perf_counter() - began)
        dependencies[3] = measured_milp
        return dependencies

    scenario_risk._dependencies = measured_dependencies
    rows, details = [], []
    for count in (32, 64, 164):
        raw, options = fixture(count)
        for method in ('rail_greedy', 'rail_milp', 'scenario_risk_abb'):
            began = perf_counter()
            call_index = len(solver_calls)
            if method == 'scenario_risk_abb':
                result = scenario_risk.solve_problem(raw, time_limit_s=2.5, node_limit=4000)
                selected_rows = result['assignments']
                status = result['status']
                result_details = result
            else:
                chosen, estimate = assign(method, options, dict.fromkeys(('R1', 'R2', 'R3', 'R4'), 0.))
                selected_rows = baseline_schedule(raw, chosen) if len(chosen) == count else None
                status, result_details = estimate['status'], estimate
            elapsed = perf_counter() - began
            audit = scenario_risk.audit_schedule(raw, selected_rows) if selected_rows else None
            record = {'tasks': count, 'robots': 4, 'candidates': len(raw['candidates']),
                'pair_certificates': len(raw['pair_certificates']), 'method': method, 'status': status,
                'has_complete_schedule': bool(selected_rows),
                'makespan_s': audit['makespan_ticks'] if audit else None,
                'empirical_violation_mass': audit['empirical_violation_mass'] if audit else None,
                'independent_audit_valid': audit['valid'] if audit else None,
                'algorithm_wall_s': elapsed,
                'highs_call_wall_s': sum(solver_calls[call_index:]) if method == 'scenario_risk_abb' else None,
                'variable_count': result_details.get('variable_count'),
                'constraint_count': result_details.get('constraint_count'),
                'optimality_gap': result_details.get('optimality_gap'),
                'full_disjunctive_milp_run': result_details.get('full_disjunctive_milp_run'),
                'incumbent_source': result_details.get('incumbent_source'),
                'seed_independently_audited': result_details.get('initial_incumbent', {}).get('independently_risk_audited'),
                'seed_load_variables': result_details.get('initial_incumbent', {}).get('load_relaxation_variable_count'),
                'seed_load_constraints': result_details.get('initial_incumbent', {}).get('load_relaxation_constraint_count'),
                'source': 'synthetic_full_schema_not_workstation_not_CAD'}
            rows.append(record)
            details.append({'summary': record, 'audit': audit, 'solver_details': result_details})
            print(json.dumps(record, ensure_ascii=False), flush=True)
            (output / 'progress.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    (output / 'details.json').write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'README.txt').write_text(
        'Synthetic full-schema performance fixtures only. No CAD was loaded. No station geometry was certified.\n'
        'Each task has two robot candidates; every candidate has all three scenario clearances, process and fixed-park flags.\n'
        'All cross-robot relative offsets are declared safe by the synthetic fixture; therefore there are no cross-pair disjunctions.\n'
        'Same-robot exclusivity is still modelled. Default risk budget is zero.\n'
        'algorithm_wall_s excludes dependency warmup but includes model assembly and in-method verification.\n'
        'highs_call_wall_s separately instruments the real SciPy/HiGHS call for the research method.\n'
        'Baseline owner choices are expanded into serial per-robot schedules and independently audited against the SAME fixture.\n'
        'These timing and makespan results are not physical workstation performance.\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
