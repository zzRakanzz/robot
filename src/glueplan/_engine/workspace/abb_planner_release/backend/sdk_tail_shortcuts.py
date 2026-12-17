"""Generate non-overlapping alternatives inside single-port air motions."""
from bisect import bisect_left
from itertools import pairwise
from time import perf_counter
from sdk_rail_turns import turn_candidates, qualify_chord
from sdk_gate_exchange import _tools


def duration_candidates(path, limits, *, steps=20, protected=()):
    """Group by endpoint bands so the largest reversal cannot exhaust the search."""
    ts, qs, labels = path['time_s'], path['q7'], _tools(path)
    split = {0, len(qs)-1, *protected}
    for i,(a,b) in enumerate(pairwise(labels)):
        if a!=b:
            split.update((i,i+1))
    rail = [0.]
    for a,b in pairwise(qs):
        rail.append(rail[-1]+abs(b[0]-a[0]))
    turns = turn_candidates(path, protected=protected, steps=steps)
    options = {(q['first'],q['last']):q for q in turns}
    for l,h in pairwise(sorted(split)):
        if h-l < 2:
            continue
        points = sorted({bisect_left(ts,ts[l]+(ts[h]-ts[l])*i/steps,l,h) for i in range(steps)}|{h})
        for pos,j in enumerate(points):
            for i in points[:pos]:
                if j-i<2:
                    continue
                options[i,j] = dict(first=i,last=j,previous_duration_s=ts[j]-ts[i],
                    rail_saved_m=max(0.,rail[j]-rail[i]-abs(qs[i][0]-qs[j][0])),tool=labels[i])
    ranked = []
    for (i,j),q in options.items():
        minimum = max(abs(a-b)/v for a,b,v in zip(qs[i],qs[j],limits,strict=True))
        gain = q['previous_duration_s'] - minimum
        if gain > 0. and minimum>0.:
            ranked.append((gain,q))
    return sorted(ranked,key=lambda z:-z[0])


def propose_shortcuts(arm_for, robot, path, limits, air_speed, deadline, *, protected=(), keep=48):
    """Exact speed certificates before body or moving-peer checks."""
    best = []
    for gain,q in duration_candidates(path,limits,protected=protected):
        if perf_counter()>=deadline or (len(best)>=keep and gain < best[-1]['time_saved_s']):
            break
        item = qualify_chord(arm_for(robot,q['tool']),robot,path,q,limits=limits,air_speed=air_speed,
                             deadline_s=deadline)
        if item and item['time_saved_s'] > 1e-6:
            best.append(item)
            best.sort(key=lambda a:(-a['time_saved_s'],-a['rail_saved_m']))
            del best[keep:]
    return best


def compress_air_time(robot, path, groups, arm_for, limits, air_speed, deadline_s, *,
                      max_gain_s):
    """Return (new_path, evidence) or None. Original node numbers and all wait anchors survive.

    groups is TailReview.groups, arm_for is the bound geometry source.arm.
    Original and result still require a scene-bound static receipt plus an independent joint clock.
    """
    from math import ceil
    import numpy as np
    from retained_air_timing import qualify_retained_air_segment
    from sdk_transfer_static import _edges
    from shared_route_common_time import fingerprint, motion_path_id
    if not path or len(path['q7']) < 2 or max_gain_s <= 0:
        return None
    ts, qs, tools = path['time_s'], path['q7'], _tools(path)
    edges = list(_edges(robot, path, groups))
    limits = np.asarray(limits, float)
    times = [ts[0]]
    changes = []
    saved = 0.
    for i, edge in enumerate(edges):
        a, b = np.asarray(qs[i]), np.asarray(qs[i+1])
        dt = ts[i+1] - ts[i]
        end = ts[i+1] - saved
        remaining = max_gain_s - saved
        if (tools[i] == tools[i+1] and dt > .004
                and remaining > 1.e-7 and perf_counter() < deadline_s):
            direction = b - a
            minimum = float(np.max(np.abs(direction) / limits))
            # Keep n unchanged if the old subdivision was governed by time.
            spatial = max(1, ceil(abs(direction[0])/.004), *(ceil(abs(v)/.01) for v in direction[1:]))
            keep_dt = (edge[-1]-1)*.025 + 1.e-8 if edge[-1] > spatial else 0.
            floor = max(keep_dt, dt - remaining)
            if minimum > 0. and max(minimum * 1.01, floor) < dt-1.e-7:
                arm = arm_for(robot, tools[i])
                # A finite difference can lower-bound required time but cannot approve an edge.
                steps = 16 if dt > .15 else 3
                points = np.array([arm.process_point(q)[0] for q in np.linspace(a,b,steps+1)])
                minimum = max(minimum, float(np.linalg.norm(np.diff(points,axis=0),axis=1).max())
                              * steps / air_speed)
                previous = 0.
                for mult in (1.01, 1.04, 1.12, 1.3, 1.6):
                    target = max(floor, minimum * mult)
                    if target >= dt-1.e-7 or perf_counter() >= deadline_s:
                        break
                    if target <= previous+1.e-9:
                        continue
                    previous = target
                    finish = times[-1] + target
                    duration = finish - times[-1]  # certify the actual represented interval
                    proof = qualify_retained_air_segment(arm, a, b, duration,
                        robot_id=robot, tool_symbol=tools[i], rail_speed_m_s=limits[0],
                        joint_speed_limits_rad_s=limits[1:], air_tcp_speed_limit_m_s=air_speed,
                        budget_available=lambda: perf_counter()<deadline_s)
                    if proof['certified']:
                        end = finish
                        saved = ts[i+1] - end
                        changes.append(dict(segment_index=i, original_duration_s=dt, duration_s=duration,
                            fraction=duration/dt, intervals=edge[-1], certificate_id=proof['certificate_id'],
                            maximum_axis_speed_ratio=proof['maximum_axis_speed_ratio'],
                            max_speed_upper_m_s=proof['max_speed_upper_m_s']))
                        break
        if end <= times[-1]:
            return None
        times.append(end)
    if not changes:
        return None
    revised = dict(path, time_s=times, source_slices=[], source_node_indices=list(range(len(ts))),
        accepted=False, joint_verified=False, body_self_verified=False, current_connection_verified=False,
        old_peer_evidence_inherited=False, static_component=None, candidate_kind='fixed_grid_air_retiming')
    revised['nozzle_selection_events'] = [dict(time_s=times[i], q7=qs[i], from_tool=tools[i-1],
        to_tool=tools[i], gun_on=False) for i in range(1,len(ts)) if tools[i] != tools[i-1]]
    revised['proposal_id'] = 'retime:' + motion_path_id(robot, revised)
    fresh = list(_edges(robot, revised, groups))
    if fresh != edges:
        return None
    evidence = dict(robot_id=robot, saved_s=ts[-1]-times[-1], rail_saved_m=0.,
        source_motion_id=motion_path_id(robot,path), revised_motion_id=motion_path_id(robot,revised),
        identical_edge_tuples=True, before_edges_sha256=fingerprint(edges),
        after_edges_sha256=fingerprint(fresh), edge_count=len(edges),
        intervals=sum(e[-1] for e in edges), changes=changes, joint_verified=False, accepted=False)
    return revised, evidence


def terminal_candidates(components, execution, robot, review, *, arm_for, limits,
                        air_speed, deadline_s, progress, retime=False):
    """Remove rail detours after the final dispensing of the other robots.

    Time gained here cannot shorten a common dispensing interval. Hold
    positions are kept on the native command graph. A static pass only
    permits submission to the independent, moving-peer review.
    """
    from sdk_gate_exchange import paths_of
    from shared_route_common_time import fingerprint
    from sdk_rail_turns import apply_chord
    from sdk_slack_overlap import _intervals
    from sdk_tail_order import _duration, _rail
    from sdk_air_shortcut import remap_air_wait_nodes
    from copy import deepcopy
    _, spans, ends = _intervals(execution)
    ops = components['robot_chains'][robot]
    n = len(ops)
    if not n or len(spans[robot]) != n:
        return []
    last = max((h for r, runs in spans.items() if r != robot for _, h in runs), default=0.)
    peer_end = max(v for r, v in ends.items() if r != robot)
    paths = paths_of(components, robot)
    starts = [execution['start_delays_s'].get(robot, 0.), *(h for _, h in spans[robot])]
    owners = ['air:'+robot+':'+o['task_id'] for o in ops]+['exit:'+robot]
    holds = execution['air_node_waits_s'].get(robot, {})
    changes = {}
    saved = 0.
    companion = None
    protected_until = last
    if retime:
        # With at most one other robot still dispensing, changing a return
        # cannot alter higher-order glue overlap. Check the two-arm overlap
        # explicitly for every prefix of changes below.
        other = sorted((r for r in ends if r != robot), key=ends.get, reverse=True)
        peer = other[0]
        protected_until = max((h for r in other[1:] for _,h in spans[r]), default=0.)
        if spans[peer] and spans[peer][-1][1] >= protected_until:
            exit_path = paths_of(components,peer)[-1]
            option = compress_air_time(peer,exit_path,review.groups,arm_for,limits,air_speed,
                                       deadline_s,max_gain_s=ends[peer]-protected_until)
            if option:
                revised, cert = option
                companion = peer, revised, dict(cert,operation='exit:'+peer)
                peer_end = max([ends[peer]-cert['saved_s'],*(ends[r] for r in other[1:])])
    for k in range(n, -1, -1):
        if starts[k] < protected_until or perf_counter() >= deadline_s or ends[robot]-saved <= peer_end:
            break
        air = paths[k]
        if not air or len(air['q7']) < 3 or _duration(air) <= 0.:
            continue
        protected = tuple(map(int, holds.get(owners[k], {})))
        if retime:
            allowance = ends[robot] - peer_end - saved
            progress(dict(stage='terminal_retime', robot_id=robot, operation=owners[k],
                          message=f'{robot} 按原空间路径复核关胶运动速度'))
            option = compress_air_time(robot, air, review.groups, arm_for, limits, air_speed,
                                       deadline_s, max_gain_s=allowance)
            if option:
                revised, certificate = option
                changes[k] = revised, dict(certificate, operation=owners[k])
                saved += certificate['saved_s']
            continue
        progress(dict(stage='terminal_shortcut', robot_id=robot, operation=owners[k],
                      message=f'{robot} 核查关胶移动中可缩短的绕行'))
        options = propose_shortcuts(arm_for, robot, air, limits, air_speed,
                                    deadline_s, protected=protected, keep=96)
        for tried, option in enumerate(options, 1):
            if perf_counter() >= deadline_s:
                break
            symbol = option['tool']
            group = review.groups[symbol]
            a,b = (tuple(air['q7'][option[key]]) for key in ('first','last'))
            proof = review.check((robot, a, b, group, group, option['intervals']), symbol, deadline_s)
            if proof['status'] != 'passed':
                continue
            revised = apply_chord(air, option)
            gain = _duration(air)-_duration(revised)
            changes[k] = revised, dict(operation=owners[k], tried=tried,
                first=option['first'], last=option['last'], saved_s=gain,
                rail_saved_m=_rail(air)-_rail(revised), tool=symbol,
                speed_certificate=option['certificate'])
            saved += gain
            break
    if not changes:
        return []
    # A rejected combination must not discard an independent exit improvement.
    subsets = [tuple(changes)]
    if retime:
        from sdk_exchange_search import _concurrency
        base = _concurrency(spans,{})
        subsets = []
        keys = tuple(changes)
        for count in range(len(keys),0,-1):
            ids = keys[:count]
            shift = 0.
            moved = []
            for i,(a,b) in enumerate(spans[robot]):
                if i in ids:
                    shift += changes[i][1]['saved_s']
                moved.append((a-shift,b-shift))
            overlap = _concurrency({**spans,robot:moved},{})
            if all(overlap[k]+1e-8 >= base[k] for k in base if k >= 2):
                subsets.append(ids)
    elif len(changes)>1:
        subsets.extend((j,) for j in sorted(changes,key=lambda j:-changes[j][1]['saved_s']))
    choices = []
    for indices in subsets:
        chain = list(ops)
        exits = components['final_exits']
        waits = deepcopy(execution['air_node_waits_s'])
        records = []
        for k in indices:
            path, record = changes[k]
            records.append(record)
            if k == n:
                exits = [dict(row,path=path) if row['robot_id']==robot else row for row in exits]
            else:
                chain[k] = dict(ops[k],incoming_air_path=path)
            if holds.get(owners[k]):
                waits[robot][owners[k]] = remap_air_wait_nodes(holds[owners[k]],path['source_node_indices'])
        choice = dict(changed_robot=robot,first_index=min(min(indices),n-1),
            prefix_end_s=starts[min(indices)], saved_s=sum(x['saved_s'] for x in records),
            rail_saved_m=sum(x['rail_saved_m'] for x in records),
            order=[op['task_id'] for op in ops], source_assignment_id=components['assignment_id'],
            source_run_id=components['run_id'], accepted=False,joint_verified=False,
            air_shortcuts=records, last_peer_dispense_end_s=last)
        if companion and ends[robot]-choice['saved_s'] < ends[companion[0]]-1e-8:
            peer,path,receipt = companion
            exits = [dict(row,path=path) if row['robot_id']==peer else row for row in exits]
            choice['concurrent_exit'] = receipt
            choice['prefix_end_s'] = min(choice['prefix_end_s'],spans[peer][-1][1])
        trial = dict(choice,robot_chains={**components['robot_chains'],robot:chain},final_exits=exits,
                     requires_new_assignment=True,run_id='terminal_probe_'+fingerprint(choice))
        controls = dict(start_delays_s=execution['start_delays_s'],air_node_waits_s=waits)
        choices.append((trial,choice,controls))
    return choices

