"""Verify a revised common-clock suffix against a complete parent pair result.

Static body and self checks remain independent inputs to prepare_publication.
Only identical rows preceding the first changed command can use the old bound.
"""
from hashlib import sha256
from itertools import zip_longest
import json
from math import inf, isfinite

from schedule_current_execution import check_pairs
from shared_route_common_time import expected_pair_checks, fingerprint


def _clock_digest(clock):
    """Reproduce fingerprint(clock without its digest) without a second clock-sized JSON string."""
    digest = sha256()
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                          allow_nan=False).encode('ascii')
    digest.update(b'{')
    for index, name in enumerate(sorted(clock.keys() - {'clock_sha256'})):
        if index:
            digest.update(b',')
        digest.update(encode(name))
        digest.update(b':')
        value = clock[name]
        if name not in ('original_events', 'rows'):
            digest.update(encode(value))
            continue
        digest.update(b'[')
        for i in range(0, len(value), 512):
            if i:
                digest.update(b',')
            digest.update(encode(value[i:i+512])[1:-1])
        digest.update(b']')
    digest.update(b'}')
    return digest.hexdigest()


def _validate(clock, robots):
    count = expected_pair_checks(clock, robots)
    if (not count or clock['schema'] != 'shared_route_master_common_clock/v1' or
            not clock['rail_check']['kinematic_shared_rail_constraints_passed'] or
            clock['all_original_boundaries_included'] is not True or
            clock['terminal_holds_included'] is not True or
            not 0 < clock['maximum_period_s'] <= .025 or
            not 0 < clock['maximum_joint_step_rad'] <= .01 or
            not 0 < clock['maximum_rail_step_m'] <= .004 or
            clock['original_event_count'] != len(clock['original_events']) or
            clock['rows'][0]['time_s'] != 0. or clock['rows'][-1]['time_s'] != clock['Cmax_s'] or
            clock['clock_sha256'] != _clock_digest(clock)):
        raise ValueError('A complete unmodified dense common clock is required')
    return count


def _events(clock, robots):
    by_robot = {r: [] for r in robots}
    for event in clock['original_events']:
        by_robot[event['robot_id']].append(event)
    if not all(by_robot.values()):
        raise ValueError('Missing original robot controls')
    return by_robot


def _prefix(parent, child, robots):
    old = _events(parent, robots)
    new = _events(child, robots)
    stop = inf
    for rid in robots:
        for a,b in zip_longest(old[rid],new[rid]):
            # Global sequence numbers for later robots shift when one chain
            # changes length. Within each chain command order must still match.
            if a == b:
                continue
            if a and b and dict(a, sequence=0) == dict(b, sequence=0):
                continue
            stop = min(stop, (a or b)['time_s'], (b or a)['time_s'])
            break
    length = 0
    for a,b in zip(parent['rows'],child['rows']):
        if a['time_s'] >= stop or a != b:
            break
        length += 1
    return length


def check_tail_pairs(parent_clock, child_clock, parent_pairs, oracle, *,
                     source_physical, current_physical, on_record=None):
    """Return a schedule receipt. on_record is called only for new checks.

    Pass the published parent pair result and its independently bound physical
    components. A lower bound for the entire parent is also a conservative
    lower bound for its prefix. Never copy a pass to a changed sample.
    """
    robots = sorted(parent_clock['robot_ids'])
    threshold = oracle.threshold
    identity = fingerprint(current_physical)
    if (not source_physical or source_physical != current_physical or
            parent_pairs.get('physical_components_sha256',identity) != identity or
            parent_clock['profile_id'] != child_clock['profile_id'] or
            oracle.profile.profile_id != child_clock['profile_id'] or
            not isfinite(threshold) or threshold <= 0.):
        raise ValueError('Pair geometry, profile or threshold is invalid for reuse')
    parent_count = _validate(parent_clock, robots)
    required = _validate(child_clock, robots)
    previous = parent_pairs['selected_pair_result']
    bound = previous['minimum_lower_bound_m']
    if (parent_pairs['status'] != 'pair_schedule_complete' or
            parent_pairs['pair_schedule_verified'] is not True or
            parent_pairs['selected_clock_sha256'] != parent_clock['clock_sha256'] or
            previous['status'] != 'sampled_pair_clear' or previous['all_pairs_checked'] is not True or
            sorted(previous['robot_ids']) != robots or
            previous['checked_pairs'] != parent_count or previous['expected_pairs'] != parent_count or
            not isfinite(bound) or bound < 0.):
        raise ValueError('Parent pair receipt does not cover the verified clock')
    # Legacy schedule receipts store only the proven minimum clearance.
    eligible = bound >= threshold and all(
        threshold <= rec.get('threshold_m',threshold) <= bound for rec in (parent_pairs,previous))
    prefix = _prefix(parent_clock,child_clock,robots) if eligible else 0
    inherited = prefix*len(robots)*(len(robots)-1)//2
    def query(a,sa,b,sb):
        answer = oracle(a,sa,b,sb)
        if answer['status'] == 'clear' and (not isfinite(answer['lower_bound_m']) or
                answer['lower_bound_m'] < threshold or answer.get('contact')):
            raise ValueError('Pair oracle returned a clear status without the required clearance')
        return answer
    calls, hits = oracle.queries, oracle.reused
    if prefix < len(child_clock['rows']):
        result = check_pairs(dict(rows=child_clock['rows'][prefix:]),query,on_record=on_record)
        if inherited:
            result['minimum_lower_bound_m'] = min(bound,result['minimum_lower_bound_m'])
    else:
        result = dict(status='sampled_pair_clear', checked_pairs=0, robot_ids=robots,
                      minimum_lower_bound_m=bound, all_pairs_checked=True)
    fresh = result['checked_pairs']
    result.update(checked_pairs=inherited+fresh,expected_pairs=required)
    passed = (result['status'] == 'sampled_pair_clear' and result['all_pairs_checked']
              and result['checked_pairs'] == required)
    result['all_pairs_checked'] = passed
    return dict(status='pair_schedule_complete' if passed else 'pending_temporal_or_route_repair',
                method='identical_control_prefix_and_dense_suffix', pair_schedule_verified=passed,
                selected_pair_result=result,selected_clock_sha256=child_clock['clock_sha256'],
                source_clock_sha256=parent_clock['clock_sha256'],source_pair_sha256=fingerprint(parent_pairs),
                physical_components_sha256=identity,threshold_m=threshold,
                prefix_rows=prefix,inherited_pairs=inherited,fresh_pair_checks=fresh,
                geometry_queries=oracle.queries-calls,reused_pair_queries=oracle.reused-hits,
                static_sampling_completion_required=True,accepted=False,joint_verified=False)
