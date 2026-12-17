"""Convert current pose-bound full-route receipts to the research scheduler.

All selected tasks remain required, including ones with missing evidence. No
screening estimate is promoted to a geometric certificate.
"""

from math import ceil

from evidence import SCENARIOS, TICK_S, WARNING_M, eligible


def current_problem(scene_id, selected, routes, pairs, mode):
    if mode != 'robust':
        raise ValueError('The research risk method requires the declared robust scenario set.')
    candidates = [candidate for candidate, _, _ in routes.values()
                  if candidate['seam_id'] in selected and eligible(candidate, 'nominal')]
    ids = {c['id'] for c in candidates}
    worst = {}
    for candidate in candidates:
        ticks = ceil(sum(candidate[k] for k in ('approach_s', 'process_s', 'exit_s')) / TICK_S)
        worst[candidate['seam_id']] = max(worst.get(candidate['seam_id'], 0), ticks)
    scenarios = list(SCENARIOS)
    return {'schema_version': 1, 'scene_id': scene_id, 'required_seams': list(selected),
            'tick_s': TICK_S, 'horizon_ticks': max(1, sum(worst.values()) + len(selected) + 1),
            'warning_distance_m': WARNING_M,
            'scenarios': {'nominal': SCENARIOS[0], 'robust': scenarios},
            'candidates': candidates,
            'pair_certificates': [p for p in pairs if p['a'] in ids and p['b'] in ids],
            'risk_budget': 0., 'uncertainty_scope': 'declared_correlated_design_scenarios_not_calibrated_probability'}


def solve_current(scene_id, selected, routes, pairs, mode):
    from scenario_risk import solve_problem

    # Reuse complete receipts for the already bound owners, while keeping the
    # unknown remainder explicit. A subset certificate never authorises the
    # full selected batch to play or silently changes the assigned owners.
    checked = [sid for sid in selected if any(c['seam_id'] == sid and eligible(c, mode)
               for c, _, _ in routes.values())]
    missing = [sid for sid in selected if sid not in checked]
    raw = current_problem(scene_id, checked or selected, routes, pairs, mode)
    raw['batch_required_seams'] = list(selected)
    result = solve_problem(raw, time_limit_s=3., relative_gap=.003)
    if missing:
        result = {**result, 'has_complete_schedule': False,
                  'status': 'PARTIAL' if result.get('assignments') else 'PENDING_ROUTE_EVIDENCE',
                  'reason_code': 'PENDING_ROUTE_EVIDENCE',
                  'schedule_scope': 'certified_subset_not_full_batch',
                  'missing_required_seams': missing,
                  'batch_requested_count': len(selected),
                  'verified_seam_ids': [r['seam_id'] for r in result.get('assignments') or []]}
    return result, raw
