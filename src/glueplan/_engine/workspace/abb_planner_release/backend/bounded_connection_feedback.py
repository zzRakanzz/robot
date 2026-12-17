"""Bounded gun-off connection repair driven by an actual collision witness.

The caller owns geometry and persistence. No robot identity, task identity,
portal angle or collision answer is built into this module.
"""
from copy import deepcopy
from itertools import combinations
import math
import numpy as np

from bounded_portal_subspace import search_two_axis_portal
from collision_motion_dependencies import relative_motion_axes


def _coordinate_grid(mandatory, optional, lower, upper):
    """Keep exact endpoint coordinates; merge only optional near-duplicates."""
    values = sorted(set(float(v) for v in mandatory))
    tolerance = 64. * np.finfo(float).eps * max(1., abs(lower), abs(upper))
    for value in optional:
        value = float(value)
        if lower <= value <= upper and not any(abs(value - old) <= tolerance for old in values):
            values.append(value)
    return sorted(values)


def run_bounded_connection_feedback(request, *, observe, transforms_at,
        edge_check, budget_available, on_record=lambda row: None):
    """Repair one original-endpoint air reference with the caller's real oracle.

    Required request fields: request_id, robot_id, tool_symbol, profile_id,
    physical_scene, source_q7, target_q7, reference_states, axis_limits,
    axis_speeds, witness={q7,pair,observation_id,observation_file}.
    `observe(q)` returns an actual valid flag and observation receipt.
    `edge_check(a,b)` returns valid, duration_s, and the actual sampling receipt.
    It must never return valid for a partly checked or budget-truncated edge.
    `transforms_at(q)` supplies actual part transforms, including a stationary
    obstacle transform when the witnessed pair contains a body part.
    Optional axis_pair_rank selects one finite, sensitivity-ranked active-axis
    pair. A rank past the end remains pending; it never silently wraps.
    """
    required = ('request_id', 'robot_id', 'tool_symbol', 'profile_id',
        'physical_scene', 'source_q7', 'target_q7', 'reference_states',
        'axis_limits', 'axis_speeds', 'witness')
    missing = [key for key in required if key not in request]
    if missing:
        raise ValueError('Missing bounded feedback input: '+', '.join(missing))
    bounds = np.asarray(request['axis_limits'], float)
    speeds = np.asarray(request['axis_speeds'], float)
    reference = np.asarray(request['reference_states'], float)
    source, target = np.asarray(request['source_q7'], float), np.asarray(request['target_q7'], float)
    witness = request['witness']
    pair_rank = request.get('axis_pair_rank', 0)
    if not isinstance(pair_rank, int) or isinstance(pair_rank, bool) or pair_rank < 0:
        raise ValueError('axis_pair_rank must be a nonnegative integer')
    failure_q = np.asarray(witness['q7'], float)
    if (bounds.shape != (7, 2) or speeds.shape != (7,) or source.shape != (7,)
            or target.shape != (7,) or failure_q.shape != (7,)
            or reference.ndim != 2 or reference.shape[1:] != (7,) or len(reference) < 2
            or not all(np.isfinite(v).all() for v in (bounds, speeds, source, target, reference, failure_q))
            or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(speeds <= 0)
            or not np.array_equal(reference[0], source) or not np.array_equal(reference[-1], target)
            or np.any(reference < bounds[:, 0]) or np.any(reference > bounds[:, 1])
            or np.any(failure_q < bounds[:, 0]) or np.any(failure_q > bounds[:, 1])):
        raise ValueError('Expected finite original-endpoint seven-axis reference and registered bounds')
    if not isinstance(witness.get('pair'), (list, tuple)) or len(witness['pair']) != 2:
        raise ValueError('An actual two-part collision witness is required')
    if 'observation_id' not in witness or not witness.get('observation_file'):
        raise ValueError('The collision witness requires a persistent observation reference')
    for field in ('robot_id', 'tool_symbol', 'physical_scene'):
        if field in witness and witness[field] != request[field]:
            raise ValueError('The actual witness differs from the requested '+field)
    binding = {key: deepcopy(request[key]) for key in
        ('robot_id', 'tool_symbol', 'profile_id', 'physical_scene', 'source_q7', 'target_q7')}
    answer = dict(schema='bounded_connection_feedback/v1', status='pending',
        request_id=request['request_id'], binding=binding,
        active_axis_indices=[], selected_axis_indices=[], dependency=None,
        selected_axis_pair_rank=pair_rank, axis_pair_count=0,
        completed_paths=[], verified_prefixes=[], verified_edges=[], failures=[],
        counts=dict(point_callback_calls=0, edge_callback_calls=0, reused_edge_answers=0,
                    portal_expanded_nodes=0, portal_queried_edges=0),
        termination_reason=None, original_process_curve_changed=False,
        joint_verified=False, accepted=False, physical_unreachability_proven=False)
    cache = {}
    def record(kind, **values):
        row = dict(kind=kind, request_id=request['request_id'], **values)
        on_record(deepcopy(row))
        return row
    def available():
        return not answer['completed_paths'] and bool(budget_available())
    def checked(a, b):
        key = (tuple(map(float, a)), tuple(map(float, b)))
        if key in cache:
            answer['counts']['reused_edge_answers'] += 1
            return cache[key]
        if not available():
            return dict(valid=False, reason='budget_pending', duration_s=0.)
        row = deepcopy(edge_check(list(a), list(b)))
        answer['counts']['edge_callback_calls'] += 1
        if not isinstance(row.get('valid'), (bool, np.bool_)):
            raise ValueError('The full-edge oracle must return a boolean valid flag')
        if row['valid']:
            duration = float(row['duration_s'])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError('A passed moving edge requires its actual positive duration')
            item = dict(q7=[list(a), list(b)], time_s=[0., duration],
                robot_id=request['robot_id'], tool_symbol=request['tool_symbol'],
                glue_on=False, receipt=row, body_self_verified=True,
                accepted=False, joint_verified=False)
            answer['verified_edges'].append(item)
            record('verified_edge', edge=item)
        else:
            failure = dict(source_q7=list(a), target_q7=list(b), receipt=row)
            answer['failures'].append(failure)
            record('failed_edge', failure=failure)
        cache[key] = row
        return row
    def path(states, receipts, *, complete=False):
        times = [0.]
        for row in receipts:
            times.append(times[-1] + float(row['duration_s']))
        return dict(q7=[list(q) for q in states], time_s=times,
            tool_symbols=[request['tool_symbol']] * len(states),
            glue_on=[False] * len(states), edge_receipts=deepcopy(receipts),
            original_endpoints_preserved=complete,
            completes_requested_connection=complete, body_self_verified=True,
            joint_verified=False, accepted=False)
    def finish(states, receipts):
        if states[0] != source.tolist() or states[-1] != target.tolist():
            raise ValueError('A complete repair must close the actual original endpoints')
        answer['completed_paths'].append(path(states, receipts, complete=True))
        answer.update(status='complete', termination_reason='original_endpoints_connected')
        record('connection_completed', path=answer['completed_paths'][-1])
    if not available():
        answer['termination_reason'] = 'budget_exhausted'
        return answer
    start_row = deepcopy(observe(source.tolist()))
    answer['counts']['point_callback_calls'] += 1
    record('source_observation', observation=start_row)
    if not start_row.get('valid', False):
        answer['failures'].append(dict(source_q7=source.tolist(), receipt=start_row))
        answer['termination_reason'] = 'source_not_verified'
        return answer
    states = [source.tolist()]
    receipts = []
    failed_index = None
    first_failure_q = failure_q
    for index, q in enumerate(reference[1:], 1):
        if q.tolist() == states[-1]:
            continue
        row = checked(states[-1], q.tolist())
        if not row['valid']:
            failed_index = index
            actual_q = np.asarray((row.get('witness') or {}).get('q7', failure_q), float)
            if actual_q.shape == (7,) and np.isfinite(actual_q).all():
                first_failure_q = actual_q
            break
        states.append(q.tolist()); receipts.append(row)
    if failed_index is None:
        finish(states, receipts)
        return answer
    if len(states) > 1:
        answer['verified_prefixes'].append(path(states, receipts))
    if not available():
        answer['termination_reason'] = 'budget_exhausted'
        return answer
    dependency = relative_motion_axes(failure_q, witness['pair'], transforms_at, bounds)
    answer['dependency'] = dependency
    active = dependency['active_axis_indices']
    answer['active_axis_indices'] = active
    if len(active) < 2:
        answer['termination_reason'] = 'insufficient_two_axis_dependency'
        return answer
    ordered = sorted((r for r in dependency['axes'] if r['active']),
        key=lambda r: (-r['relative_pose_sensitivity'], r['axis_index']))
    pairs = sorted(combinations(ordered, 2), key=lambda pair:
        (-sum(row['relative_pose_sensitivity'] for row in pair),
         -min(row['relative_pose_sensitivity'] for row in pair),
         tuple(row['axis_index'] for row in pair)))
    answer['axis_pair_count'] = len(pairs)
    if pair_rank >= len(pairs):
        answer['termination_reason'] = 'finite_axis_pairs_exhausted'
        return answer
    axes = [r['axis_index'] for r in pairs[pair_rank]]
    answer['selected_axis_indices'] = axes
    frontier = np.asarray(states[-1], float)
    suffix_indices = sorted(set([failed_index,
        min(len(reference)-1, failed_index+1),
        (failed_index+len(reference)-1)//2, len(reference)-1]))
    groups = {}
    for index in suffix_indices:
        q = frontier.copy(); q[axes] = reference[index, axes]
        groups.setdefault(tuple(q[axes]), []).append(index)
    goals = []
    for values, indices in groups.items():
        q = frontier.copy(); q[axes] = values
        goals.append(dict(goal_id='reference_suffix_'+str(indices[-1]), q7=q.tolist()))
    goal_indices = {g['goal_id']: groups[tuple(np.asarray(g['q7'])[axes])] for g in goals}
    grid = []
    local_steps = {}
    for axis in axes:
        knots = [frontier[axis], failure_q[axis], *reference[suffix_indices, axis]]
        span = max(float(np.ptp(knots)), .05 * (bounds[axis, 1]-bounds[axis, 0]))
        lo = max(bounds[axis, 0], min(knots)-span)
        hi = min(bounds[axis, 1], max(knots)+span)
        step = abs(float(first_failure_q[axis]-frontier[axis]))
        tolerance = 64. * np.finfo(float).eps * max(1., abs(lo), abs(hi))
        local = []
        if step > tolerance:
            local = [frontier[axis]+sign*factor*step
                for sign in (-1., 1.) for factor in (.5, 1., 2., 4.)]
            local_steps[str(axis)] = step
        mandatory = [frontier[axis], *[g['q7'][axis] for g in goals]]
        grid.append(_coordinate_grid(mandatory,
            [*np.linspace(lo, hi, 7), *knots, *local], lo, hi))
    answer['finite_grid'] = dict(axes=axes, values=grid,
        source='actual_frontier_failure_reference_and_registered_limits',
        local_step_source='frontier_to_first_actual_failed_observation',
        first_actual_failure_q7=first_failure_q.tolist(), local_axis_steps=local_steps,
        exact_source_and_goal_coordinates_preserved=True,
        optional_near_duplicate_coordinates_merged=True)
    def on_goal(found):
        local_states = found['q7']
        local_receipts = []
        for a, b in zip(local_states, local_states[1:]):
            row = checked(a, b)
            if not row['valid']:
                return
            local_receipts.append(row)
        prefix_states = states + local_states[1:]
        prefix_receipts = receipts + local_receipts
        if len(local_states) > 1:
            answer['verified_prefixes'].append(path(prefix_states, prefix_receipts))
        for index in reversed(goal_indices[found['goal_id']]):
            trial_states, trial_receipts = list(prefix_states), list(prefix_receipts)
            valid = True
            for q in reference[index:]:
                if q.tolist() == trial_states[-1]:
                    continue
                row = checked(trial_states[-1], q.tolist())
                if not row['valid']:
                    valid = False
                    break
                trial_states.append(q.tolist()); trial_receipts.append(row)
            if valid:
                finish(trial_states, trial_receipts)
                return
    portal = search_two_axis_portal(frontier, axes, grid, goals, speeds[axes],
        checked, budget_available=available, on_goal=on_goal)
    answer['counts'].update(portal_expanded_nodes=portal['expanded_nodes'],
        portal_queried_edges=portal['queried_edges'])
    answer['portal_result'] = portal
    if not answer['completed_paths']:
        answer['termination_reason'] = 'budget_exhausted' if not budget_available() else 'finite_portal_or_suffix_not_connected'
    return answer
