"""Common clock and complete-roster pair gate for the shared-rail master.

The caller supplies an actual pair oracle. No CAD is loaded by this module.
Preserves original motion nodes and glue events, with explicit final holds.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
import math
import time

from shared_rail_station_profile import SharedRailStationProfile


class CommonTimeError(ValueError):
    pass


def fingerprint(value):
    # Preserve the exact canonical JSON digest without allocating two
    # whole-clock byte strings at once. Other objects use the original path.
    if isinstance(value,dict) and any(isinstance(value.get(k),list) and len(value[k])>4096
                                      for k in ('rows','original_events')):
        h=sha256()
        def encode(part):
            return json.dumps(part,sort_keys=True,separators=(',',':'),ensure_ascii=True,
                              allow_nan=False).encode('ascii')
        h.update(b'{')
        for i,key in enumerate(sorted(value)):
            if i:h.update(b',')
            h.update(encode(key));h.update(b':')
            items=value[key]
            if isinstance(items,list) and len(items)>4096:
                h.update(b'[')
                for j in range(0,len(items),4096):
                    if j:h.update(b',')
                    h.update(encode(items[j:j+4096])[1:-1])
                h.update(b']')
            else:
                h.update(encode(items))
        h.update(b'}')
        return h.hexdigest()
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=True, allow_nan=False).encode('ascii')).hexdigest()


def motion_path_id(robot, path):
    tools = path.get('tool_symbols', [path.get('tool_symbol','ECCO_0_50_NEW')]*len(path['q7']))
    return 'static_motion:'+fingerprint(dict(robot_id=robot,q7=path['q7'],time_s=path['time_s'],tool_symbols=tools))


def require(ok, text):
    if not ok:
        raise CommonTimeError(text)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def expected_pair_checks(clock, robot_ids):
    """Bind every clock sample to the complete caller-selected execution set.

    The caller supplies the actual profile/component identities, including
    idle robots. A reservation subset is never a whole-plan qualification.
    """
    robots=tuple(robot_ids)
    require(robots and all(isinstance(r,str)and r for r in robots)
            and len(set(robots))==len(robots),'Explicit unique execution robot identities required')
    recorded=clock['robot_ids'];rows=clock['rows']
    require(isinstance(recorded,list)and len(recorded)==len(robots)
            and set(recorded)==set(robots),'Clock execution roster differs from current input')
    require(isinstance(rows,list)and rows,'A nonempty sampled execution clock is required')
    require(all(set(row['robots'])==set(robots)for row in rows),
            'Every common-clock sample must include every execution robot, including holds')
    return len(rows)*len(robots)*(len(robots)-1)//2


def _state(nodes, t, times=None):
    if times is None:
        times = [n['time_s'] for n in nodes]
    i = bisect_right(times, t) - 1
    require(i >= 0, 'Clock precedes initial state')
    a = nodes[i]
    if i == len(nodes)-1 or times[i] == t:
        q = a['q7']
    else:
        b = nodes[i+1]
        fraction = (t-times[i])/(times[i+1]-times[i])
        q = [x+fraction*(y-x) for x, y in zip(a['q7'], b['q7'])]
    return dict(q7=list(q), tool_symbol=a['tool_symbol'], glue_on=a['glue_on'],
                owner_id=a['owner_id'], phase=a['phase'],
                seam_id=a.get('seam_id'), operation_index=a.get('operation_index'))


def build_common_clock(request, profile, *, maximum_samples=1000000, rejection_curves=False,
                       maximum_period_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004):
    """Original boundaries plus requested affine subdivisions; execution defaults to 25ms/.01rad/4mm.

    Coincident process/off boundaries remain in events; state uses the last
    event at a boundary. Original chains themselves are never simplified.
    """
    require(type(profile) is SharedRailStationProfile, 'Shared profile required')
    unsigned = dict(request)
    expected = unsigned.pop('request_sha256', None)
    require(expected == fingerprint(unsigned), 'Request changed')
    require(request.get('schema') == 'shared_route_master_common_time_request/v1', 'Wrong request schema')
    require(request['profile_id'] == profile.profile_id and request['shared_profile'] == profile.to_dict(),
            'Current profile differs')
    robot_ids=profile.robot_ids
    assignment = request['assignment']
    a = dict(assignment); aid = a.pop('assignment_id', None)
    require(aid == request['assignment_id'] == fingerprint(a), 'Assignment changed')
    require(set(assignment['robot_chains']) == set(robot_ids), 'One explicit chain per execution robot is required')
    cmax = assignment['objectives']['Cmax_s']
    require(finite(cmax) and cmax >= 0, 'Finite makespan required')
    boundaries = {0., cmax}; events = []; commands = {}; nodes_by_robot = {}
    for rid in robot_ids:
        chain = assignment['robot_chains'][rid]
        nodes = chain['original_clock_nodes']
        require(nodes and nodes[0]['time_s'] == 0., 'Chain must start at zero')
        previous = None
        for node in nodes:
            q, t = node['q7'], node['time_s']
            require(len(q) == 7 and all(finite(x) for x in q) and finite(t) and 0 <= t <= cmax,
                    'Finite original q7 and clock required')
            require(type(node['glue_on']) is bool and isinstance(node['tool_symbol'], str),
                    'Explicit tool and gun state required')
            if previous:
                require(t >= previous['time_s'], 'Original clock reversed')
                require(t != previous['time_s'] or q == previous['q7'], 'Instant pose jump')
            previous = node
            boundaries.add(t)
            events.append(dict(robot_id=rid, **node))
        hold = chain['terminal_hold']
        require(hold['from_s'] == nodes[-1]['time_s'] == chain['completion_time_s'] and
                hold['until_s'] == cmax and hold['q7'] == nodes[-1]['q7'] and
                hold['tool_symbol'] == nodes[-1]['tool_symbol'] and nodes[-1]['glue_on'] is False,
                'Final gun-off hold differs from chain')
        require(tuple(nodes[0]['q7']) == profile.initial_q7(rid), 'Registered initial differs')
        nodes_by_robot[rid] = nodes
        commands[rid] = dict(q7=[n['q7'] for n in nodes], time_s=[n['time_s'] for n in nodes])
    rail = profile.check_trajectories(commands)
    if rejection_curves:
        # Screening reconstructs states from the original event curves in
        # bounded time blocks. Only a surviving candidate needs dense rows.
        screen = dict(schema='original_time_curve_screen/v1', profile_id=profile.profile_id,
            Cmax_s=cmax, robot_ids=list(robot_ids), original_events=events,
            request_sha256=request['request_sha256'], rail_check=rail,
            rejection_time_curves_only=True, accepted=False, joint_verified=False)
        screen['clock_sha256'] = fingerprint(screen)
        return screen
    node_times = {r:[n['time_s'] for n in nodes_by_robot[r]] for r in robot_ids}
    original = sorted(boundaries); sample_times = [0.]
    for ta, tb in zip(original, original[1:]):
        count = max(1, math.ceil((tb-ta)/maximum_period_s))
        for rid, nodes in nodes_by_robot.items():
            qa, qb = _state(nodes, ta, node_times[rid])['q7'], _state(nodes, tb, node_times[rid])['q7']
            count = max(count, math.ceil(abs(qb[0]-qa[0])/maximum_rail_step_m),
                        *(math.ceil(abs(x-y)/maximum_joint_step_rad) for x, y in zip(qa[1:], qb[1:])))
        require(len(sample_times)+count <= maximum_samples, 'Common clock sample budget exceeded')
        sample_times.extend(ta+(tb-ta)*i/count for i in range(1, count))
        sample_times.append(tb)
    rows = [dict(time_s=t, robots={r:_state(nodes_by_robot[r], t, node_times[r]) for r in robot_ids}) for t in sample_times]
    for row in rows:
        for rid in robot_ids:
            if row['time_s'] >= assignment['robot_chains'][rid]['completion_time_s']:
                row['robots'][rid].update(phase='hold', glue_on=False)
    output = dict(schema='shared_route_master_common_clock/v1', profile_id=profile.profile_id,
        robot_ids=list(robot_ids),
        request_sha256=request['request_sha256'], assignment_id=aid,
        command_clock_sha256=assignment['command_clock_sha256'], Cmax_s=cmax,
        rows=rows, original_events=events, original_event_count=len(events),
        all_original_boundaries_included=True, rail_check=rail,
        maximum_period_s=maximum_period_s, maximum_joint_step_rad=maximum_joint_step_rad,
        maximum_rail_step_m=maximum_rail_step_m,
        terminal_holds_included=True, joint_verified=False, accepted=False)
    output['clock_sha256'] = fingerprint(output)
    return output


def verify_common_pairs(clock, pair_oracle, *, wall_seconds=3600., monotonic=time.perf_counter,
                        on_record=None):
    """Every execution-robot pair at every sample, with the original bounds.

    Oracle input includes both real q7 and tools and a request hash. Its reply
    must bind that hash. `source_CAD` flags distinguish real from analytic tests.
    A narrow gap without a contact or strict upper-bound witness is unresolved.
    """
    unsigned = dict(clock); expected = unsigned.pop('clock_sha256', None)
    require(expected == fingerprint(unsigned), 'Common clock changed')
    clock = deepcopy(clock)
    require(finite(wall_seconds) and wall_seconds > 0, 'Positive budget required')
    started = monotonic(); deadline = started+wall_seconds
    robot_ids=tuple(clock['robot_ids'])
    expected_checks=expected_pair_checks(clock,robot_ids)
    records = []; failures = []; count = 0; minimum = None
    source = getattr(pair_oracle, 'source_CAD', False) is True
    base = dict(schema='shared_route_common_pair_verification/v2', clock_sha256=expected,
        profile_id=clock['profile_id'], assignment_id=clock['assignment_id'],
        robot_ids=list(robot_ids),expected_pairs=expected_checks, source_CAD=source,
        threshold_m=.007, continuous_time_collision_proof=False,
        physical_execution_authorized=False)
    def result(status, reason=None):
        if status == 'sampled_pass' and monotonic() >= deadline:
            status, reason = 'unresolved', 'finalization_wall_budget'
        out = dict(base, status=status, reason=reason, checked_pairs=count,
            all_pairs_at_all_samples=count == base['expected_pairs'],
            minimum_lower_bound_m=minimum, records=records, failures=failures,
            elapsed_s=monotonic()-started, joint_verified=source and status == 'sampled_pass',
            accepted=source and status == 'sampled_pass')
        out['verification_sha256'] = fingerprint(out)
        if out['status'] == 'sampled_pass' and monotonic() >= deadline:
            out.update(status='unresolved', reason='finalization_wall_budget',
                       accepted=False, joint_verified=False, elapsed_s=monotonic()-started)
            out.pop('verification_sha256')
            out['verification_sha256'] = fingerprint(out)
        return out
    if not clock['rail_check']['kinematic_shared_rail_constraints_passed']:
        return result('failed_shared_rail', 'Shared rail order, gap or endpoints violated')
    for row in clock['rows']:
        for a, b in combinations(robot_ids, 2):
            if monotonic() >= deadline:
                return result('unresolved', 'wall_budget')
            request = dict(profile_id=clock['profile_id'], clock_sha256=expected,
                time_s=row['time_s'], robot_a=a, robot_b=b,
                state_a=deepcopy(row['robots'][a]), state_b=deepcopy(row['robots'][b]))
            request['request_sha256'] = fingerprint(request)
            frozen_request = deepcopy(request)
            answer = pair_oracle(request)
            count += 1
            if request != frozen_request:
                return result('unresolved', 'Oracle mutated query input')
            answer = deepcopy(answer)
            record = dict(request=frozen_request, answer=deepcopy(answer), late=monotonic() >= deadline)
            records.append(record)
            if on_record is not None:
                on_record(deepcopy(record))
            if record['late'] or monotonic() >= deadline:
                return result('unresolved', 'atomic_late_pair_query')
            require(isinstance(answer, dict) and answer.get('request_sha256') == request['request_sha256'],
                    'Pair reply does not match current query')
            lower = answer.get('lower_bound_m')
            require(finite(lower) and lower >= 0, 'Finite conservative lower bound required')
            minimum = lower if minimum is None else min(minimum, lower)
            if lower >= .007:
                continue
            contact = answer.get('contact_confirmed') is True
            upper = answer.get('upper_bound_m')
            if contact or (finite(upper) and lower <= upper < .007):
                failures.append(record)
                return result('failed_pair', 'Confirmed forbidden pair at current fixed clock')
            return result('unresolved', 'Pair lower bound insufficient; original surface refinement needed')
    return result('sampled_pass')


