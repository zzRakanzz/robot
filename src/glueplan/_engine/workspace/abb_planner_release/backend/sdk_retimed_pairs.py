"""Recheck only changed robot pairs on a new, fully sampled common clock."""
from itertools import combinations
from math import isfinite

from sdk_tail_evidence import _events, _validate
from shared_route_common_time import fingerprint

_CACHE_LIMIT = 25000
_SAMPLING = ('maximum_period_s', 'maximum_joint_step_rad', 'maximum_rail_step_m')


def _samples(clock, robots):
    """Match commands to their exact sample without retaining a time-to-pair cache."""
    streams = {r: iter(events) for r, events in _events(clock, robots).items()}
    heads = {r: next(events) for r, events in streams.items()}
    previous = -1.
    for row in clock['rows']:
        time = row['time_s']
        if time <= previous or (previous >= 0 and time - previous > clock['maximum_period_s'] + 1e-10):
            raise ValueError('Non-increasing or incomplete common clock')
        previous = time
        controls = {}
        for robot, state in row['robots'].items():
            if (len(state['q7']) != 7 or not all(map(isfinite, state['q7'])) or
                    not state['tool_symbol'] or type(state['glue_on']) is not bool):
                raise ValueError('Missing robot pose, tool or gun state')
            event = heads[robot]
            while event is not None and event['time_s'] <= time:
                if event['time_s'] != time:
                    raise ValueError('Original command missing from dense clock')
                # Global sequence numbers can change when another arm adds a
                # wait. Preserve the order of all coincident events on this arm.
                controls.setdefault(robot, []).append(dict(event, sequence=0))
                event = next(streams[robot], None)
                heads[robot] = event
        yield time, row['robots'], controls
    if any(heads.values()):
        raise ValueError('Original commands remain after the common clock ends')


def _parent_bound(clock, pairs, robots, required, threshold):
    selected = pairs['selected_pair_result']
    lower = selected['minimum_lower_bound_m']
    if (pairs['status'] != 'pair_schedule_complete' or
            pairs['pair_schedule_verified'] is not True or
            pairs['selected_clock_sha256'] != clock['clock_sha256'] or
            selected['status'] != 'sampled_pair_clear' or selected['all_pairs_checked'] is not True or
            sorted(selected['robot_ids']) != robots or selected['checked_pairs'] != required or
            selected['expected_pairs'] != required or not isfinite(lower) or lower < 0.):
        raise ValueError('A complete parent pair receipt bound to the source clock is required')
    # The complete parent minimum is a lower bound on every subset of its
    # samples. Older full-clock receipts only report this proven minimum.
    if lower >= threshold and all(threshold <= rec.get('threshold_m', threshold) <= lower
                                  for rec in (pairs, selected)):
        return lower
    return None


def check_retimed_pairs(parent_clock, child_clock, parent_pairs, oracle, *,
                        source_physical, current_physical, on_record=None):
    """Return a publication pair receipt, never static or controller approval.

    Require the published parent pair result and independently bound physical
    components. Merge clocks in order; a time present only in the new clock
    requires a fresh check of every pair, including parked arms. The callback
    receives only fresh checks. Old evidence is never shifted in time.
    """
    robots = sorted(parent_clock['robot_ids'])
    identity = fingerprint(current_physical)
    threshold = oracle.threshold
    if (not source_physical or source_physical != current_physical or
            parent_pairs.get('physical_components_sha256', identity) != identity or
            not parent_clock['profile_id'] == child_clock['profile_id'] == oracle.profile.profile_id or
            sorted(getattr(oracle.profile, 'robot_ids', robots)) != robots or
            not isfinite(threshold) or threshold <= 0.):
        raise ValueError('Physical station, profile or pair threshold mismatch')
    parent_count = _validate(parent_clock, robots)
    required = _validate(child_clock, robots)
    bound = _parent_bound(parent_clock, parent_pairs, robots, parent_count, threshold)
    eligible = bound is not None and all(parent_clock[k] == child_clock[k] for k in _SAMPLING)
    counts = [dict(robot_a=a, robot_b=b, inherited_pairs=0, fresh_pair_checks=0)
              for a,b in combinations(robots, 2)]
    cache = getattr(oracle, 'results', None)
    if cache is not None and len(cache) > _CACHE_LIMIT:
        cache.clear()
    calls, hits = oracle.queries, oracle.reused
    old_rows = _samples(parent_clock, robots)
    old = next(old_rows)
    witness = minimum = None
    inherited = fresh = prefix = 0
    for index, (time, current, controls) in enumerate(_samples(child_clock, robots)):
        while old is not None and old[0] < time:
            old = next(old_rows, None)
        unchanged = set()
        if eligible and old is not None and old[0] == time:
            unchanged = {r for r in robots if old[1][r] == current[r]
                         and old[2].get(r) == controls.get(r)}
        if len(unchanged) == len(robots) and index == prefix:
            prefix += 1
        for row in counts:
            a,b = row['robot_a'], row['robot_b']
            if a in unchanged and b in unchanged:
                row['inherited_pairs'] += 1
                inherited += 1
                continue
            answer = oracle(a, current[a], b, current[b])
            if cache is not None and len(cache) > _CACHE_LIMIT:
                cache.clear()
            fresh += 1
            row['fresh_pair_checks'] += 1
            lower = answer['lower_bound_m']
            clear = answer['status'] == 'clear'
            if not isfinite(lower) or (clear and (lower < threshold or answer.get('contact'))):
                raise ValueError('Invalid clearance evidence from pair oracle')
            minimum = lower if minimum is None else min(minimum, lower)
            if on_record or not clear:
                record = dict(time_s=time, robot_a=a, robot_b=b, state_a=current[a],
                              state_b=current[b], answer=answer)
                if on_record:
                    on_record(record)
                if not clear:
                    witness = record
                    break
        if witness is not None:
            break
    if witness is None:
        # Validate parent boundaries after the new makespan too, even though
        # those samples do not contribute to the revised check count.
        for _ in old_rows:
            pass
    if inherited:
        minimum = bound if minimum is None else min(minimum, bound)
    passed = witness is None and fresh + inherited == required
    result = dict(status='sampled_pair_clear' if passed else witness['answer']['status'],
                  checked_pairs=fresh+inherited, expected_pairs=required, robot_ids=robots,
                  minimum_lower_bound_m=minimum, all_pairs_checked=passed)
    if witness is not None:
        result['witness'] = witness
    accounting = dict(native_calls=oracle.queries-calls, exact_reuse=oracle.reused-hits,
                      scope='same-time identical pair samples and complete changed-pair checks',
                      inherited_pairs=inherited, fresh_pair_checks=fresh, per_pair_counts=counts)
    return dict(status='pair_schedule_complete' if passed else 'pending_temporal_or_route_repair',
                method='identical_timed_pair_reuse', pair_schedule_verified=passed,
                selected_pair_result=result, selected_clock_sha256=child_clock['clock_sha256'],
                source_clock_sha256=parent_clock['clock_sha256'], source_pair_sha256=fingerprint(parent_pairs),
                physical_components_sha256=identity, threshold_m=threshold,
                prefix_rows=prefix, inherited_pairs=inherited, fresh_pair_checks=fresh,
                geometry_queries=accounting['native_calls'], reused_pair_queries=accounting['exact_reuse'],
                pair_query_accounting=accounting, static_sampling_completion_required=True,
                accepted=False, joint_verified=False)
