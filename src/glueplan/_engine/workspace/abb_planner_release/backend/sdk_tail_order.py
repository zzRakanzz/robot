"""Reorder a critical arm's suffix on verified, directed, gun-off edges.

All prefix reservations and process commands remain fixed. Search results
require fresh common-clock checks, including interactions with parked arms.
"""
from collections import defaultdict
from copy import deepcopy
from heapq import heappop, heappush
from math import ceil, fsum, inf, isfinite, nextafter
from time import perf_counter
from uuid import uuid4

from sdk_arm_transfer import _trace
from sdk_suffix_milp import solve_suffixes
from sdk_exchange_assignment import _bind_join
from sdk_gate_exchange import _tools, paths_of
from shared_route_common_time import fingerprint


def _duration(path):
    return path['time_s'][-1] - path['time_s'][0]


def _rail(path):
    q = path['q7']
    return fsum(abs(a[0] - b[0]) for a,b in zip(q, q[1:]))


def _routes(paths, first, deadline):
    """Shortest directed travel, with ties broken by total rail travel."""
    graph = defaultdict(list)
    for k,p in enumerate(paths):
        q, ts, flags = p['q7'], p['time_s'], p['glue_on']
        if (not q or not len(q) == len(ts) == len(_tools(p)) or
                (flags is not False and (len(q) != len(flags) or any(flags)))):
            raise ValueError('Expected complete gun-off commands')
        for i,(x,y) in enumerate(zip(q,q[1:])):
            dt = ts[i+1] - ts[i]
            if dt <= 0 or not isfinite(dt):
                raise ValueError('Non-increasing travel clock')
            if x != y:
                graph[tuple(x)].append((tuple(y), dt, abs(y[0]-x[0]), k, i))
    routes = {}
    for a in range(first, len(paths)):
        if perf_counter() >= deadline:
            return {}
        root = tuple(paths[a]['q7'][0])
        costs, pred, queue = {root: (0., 0.)}, {}, [(0., 0., root)]
        while queue:
            t, rail, x = heappop(queue)
            if (t, rail) != costs[x]:
                continue
            for y, dt, distance, k, i in graph.get(x, ()):
                pair = t + dt, rail + distance
                if pair < costs.get(y, (inf, inf)):
                    costs[y], pred[y] = pair, (x, k, i)
                    heappush(queue, (*pair, y))
        for b in range(first, len(paths)):
            end = tuple(paths[b]['q7'][-1])
            if a == b+1 or end not in costs:
                continue
            t, rail = costs[end]
            if a == b and abs(_duration(paths[a])-t) < 1e-9 and abs(_rail(paths[a])-rail) < 1e-9:
                routes[a,b] = (t, rail, None)
                continue
            # Store contiguous runs, not a full copy of the trajectory per arc.
            runs = []
            while end != root:
                end, k, i = pred[end]
                if runs and runs[-1][0] == k and runs[-1][1] == i+1:
                    runs[-1] = k, i, runs[-1][2]
                else:
                    runs.append((k, i, i+1))
            routes[a,b] = t, rail, runs[::-1]
    return routes


def _materialize(paths, routes, a, b):
    runs = routes[a,b][2]
    if runs is None:
        return paths[a]
    steps = [(k,i) for k,lo,hi in runs for i in range(lo,hi)]
    p = _trace(paths, steps, paths[a]['q7'][0], paths[b]['q7'][-1], _tools(paths[b])[-1])
    # Floating-point addition can move an exact 25 ms interval above a
    # subdivision boundary. Retain the original time sampling lattice.
    times = p['time_s']
    for index,(k,i) in enumerate(steps):
        old = paths[k]['time_s']
        dt = old[i+1] - old[i]
        start = times[index]
        end = start + dt
        if ceil((end-start)/.025) != ceil(dt/.025):
            end = nextafter(end, start if end-start > dt else inf)
        times[index+1] = end
    p.update(candidate_kind='tail_order_probe', source_slices=runs)
    return p


def tail_orders(components, execution, robot, *, physical_groups, earliest_s=0., max_tasks=24,
                keep=5, deadline_s=inf, precedences=()):
    """Return (trial, proposal) pairs retaining all prior waits and releases."""
    ops = components['robot_chains'][robot]
    n = len(ops)
    if not n or max_tasks < 1 or keep < 1:
        return []
    paths = paths_of(components, robot)
    waits = execution.get('air_node_waits_s', {}).get(robot, {})
    if waits.get('exit:'+robot) or any(not p for p in paths):
        return []
    labels = {o['tool_symbol'] for o in ops}
    labels.update(t for p in paths for t in _tools(p))
    if not labels <= physical_groups.keys() or len({physical_groups[t] for t in labels}) != 1:
        return []
    clock = execution.get('start_delays_s', {}).get(robot, 0.)
    boundaries = []
    first = max(0,n-max_tasks)
    for i, op in enumerate(ops):
        boundaries.append(clock)
        waiting = waits.get('air:'+robot+':'+op['task_id'], {})
        if clock < earliest_s or waiting:
            first = max(first, i+1)
        clock += _duration(paths[i]) + fsum(waiting.values()) + _duration(op['process'])
    if first >= n:
        return []
    routes = _routes(paths, first, deadline_s)
    if not routes:
        return []
    options = {}
    ids={op['task_id']:i for i,op in enumerate(ops)}
    required=[(ids[a],ids[b]) for a,b in precedences if a in ids and b in ids]
    # Shorter suffixes keep original edges before each new boundary, even
    # when a shortcut exists but cannot be synchronized with another robot.
    widths = {n-first, n-first-2, *(range(4, n-first, 4)), 1}
    for width in sorted(widths,reverse=True):
        if width <= 0 or perf_counter() >= deadline_s:
            break
        start=n-width
        bound=fsum(_duration(p) for p in paths[start:])
        distance=fsum(_rail(p) for p in paths[start:])
        orders=solve_suffixes(routes,start,n,bound,distance,deadline_s,
                              keep=keep if start==first else 1,precedences=required)
        for time,rail,suffix in orders:
            order=tuple(range(start))+suffix
            k=start
            while k<n and order[k]==k and routes[k,k][2] is None:
                k+=1
            if k==n:
                k-=1
            options[order,k]=bound-time,distance-rail
    result = []
    indexed = [dict(p, tool_symbols=_tools(p)) for p in paths]
    for (order,k),(saved,reduced) in sorted(options.items(), key=lambda item:(round(item[1][0],8), item[1][1]), reverse=True)[:keep]:
        chain = list(ops[:k])
        a = k
        for j in order[k:]:
            p = _materialize(indexed, routes, a, j) if routes[a,j][2] is not None else paths[j]
            chain.append(dict(ops[j], order=len(chain)+1, incoming_air_path=p))
            a = j+1
        exit_path = _materialize(indexed, routes, a, n) if routes[a,n][2] is not None else paths[n]
        exits = [dict(x, path=exit_path, task_id=chain[-1]['task_id']) if x['robot_id'] == robot else x
                 for x in components['final_exits']]
        proposal = dict(changed_robot=robot, first_index=k, prefix_end_s=boundaries[k],
                        saved_s=saved, rail_saved_m=reduced, order=[o['task_id'] for o in chain],
                        source_assignment_id=components['assignment_id'], source_run_id=components['run_id'],
                        joint_verified=False, accepted=False)
        trial = dict(proposal, robot_chains={**components['robot_chains'], robot:chain}, final_exits=exits,
                     requires_new_assignment=True, run_id='tail_probe_'+fingerprint(proposal))
        result.append((trial, proposal))
    return result


def _bound_path(raw, robot, previous, following):
    q, t, flags = raw['q7'], raw['time_s'], raw['glue_on']
    if (not q or not len(q) == len(t) == len(_tools(raw)) or raw.get('robot_id', robot) != robot
            or (flags is not False and (len(flags) != len(q) or any(flags)))
            or not all(map(isfinite, t)) or any(a >= b for a,b in zip(t,t[1:]))):
        raise ValueError('Invalid tail travel')
    path = dict(q7=q, time_s=t, tool_symbols=_tools(raw), glue_on=[False]*len(q),
                candidate_kind='directed_tail_order', source_slices=raw.get('source_slices', []),
                body_self_verified=False, joint_verified=False, accepted=False,
                current_connection_verified=False, old_peer_evidence_inherited=False)
    _bind_join(path, robot, previous, following)
    source = previous['tool_symbol']
    if path['tool_symbols'][0] != source:
        path['nozzle_selection_events'].insert(0, dict(time_s=t[0], q7=q[0], from_tool=source,
                                                        to_tool=path['tool_symbols'][0], gun_on=False))
    path['source_tool_symbol'] = source
    path['proposal_id'] = 'tail_order:' + fingerprint([previous['mode_id'], following['mode_id'],
                                                     source, path['proposal_id']])
    return path


def _check_interval_binding(components, trial):
    """Each selected duration change must correspond to a certified source edge set."""
    from shared_route_common_time import motion_path_id
    selection = trial['interval_selection']
    proofs = {(x['robot_id'],x['operation_index']):x for x in trial['air_shortcuts']}
    keys = {(r,i) for r,ids in selection.items() for i in ids}
    for r,credit in trial.get('released_starts',{}).items():
        from math import isclose
        if (tuple(selection.get(r,())) != (0,) or (r,0) in proofs or
                r in trial.get('released_holds',{}) or not 0. <= credit['after_s'] < credit['before_s']
                or not isclose(credit['before_s']-credit['after_s'],trial['saved_s'],abs_tol=1.e-9)):
            raise ValueError('Inconsistent start release')
        keys.remove((r,0))
    # Only a shorter motion needs a new speed certificate. An unchanged
    # trajectory can move earlier by reducing an explicit reservation.
    for r,credit in trial.get('released_holds',{}).items():
        from math import isclose
        ids = selection.get(r,())
        if len(ids)!=1 or r not in components['robot_chains'] or not 0<=ids[0]<len(components['robot_chains'][r]):
            raise ValueError('Unbound wait release')
        i=ids[0]
        op=components['robot_chains'][r][i]
        gain=proofs.get((r,i),{}).get('saved_s',0.)
        released=credit['by_node_s']
        if (credit['operation']!='air:'+r+':'+op['task_id'] or not released
                or not all(dt>0 for dt in released.values())
                or not isclose(sum(released.values()),credit['saved_s'],abs_tol=1.e-9)
                or not isclose(credit['saved_s']+gain,trial['saved_s'],abs_tol=1.e-9)):
            raise ValueError('Inconsistent wait release')
        if (r,i) not in proofs:
            keys.remove((r,i))
    if (len(proofs)!=len(trial['air_shortcuts']) or set(proofs)!=keys or
            not selection.get(trial['changed_robot']) or not selection.keys()<=components['robot_chains'].keys()):
        raise ValueError('Incomplete paired motion evidence')
    seen = set()
    for r,old in components['robot_chains'].items():
        new = trial['robot_chains'][r]
        if len(old)!=len(new) or any(a['task_id']!=b['task_id'] for a,b in zip(old,new)):
            raise ValueError('Retiming cannot change task order')
        if not old:
            continue
        for i,(a,b) in enumerate(zip(paths_of(components,r),paths_of(trial,r),strict=True)):
            if a==b:
                continue
            proof = proofs.get((r,i))
            if (not proof or proof['source_motion_id']!=motion_path_id(r,a)
                    or proof['revised_motion_id']!=motion_path_id(r,b)
                    or a['q7']!=b['q7'] or _tools(a)!=_tools(b) or any(b['glue_on'])
                    or _duration(a)<=_duration(b) or not proof['identical_edge_tuples']
                    or proof['before_edges_sha256']!=proof['after_edges_sha256']):
                raise ValueError('Unbound paired motion')
            seen.add((r,i))
    if seen!=keys:
        raise ValueError('Paired motion missing')


def compile_tail(components, master, trial, constraint):
    """Bind a suffix permutation and optional gun-off refinements to a new allocation."""
    robot, start = trial['changed_robot'], trial['first_index']
    original, chains = components['robot_chains'], trial['robot_chains']
    profile = components['profile_id']
    if (not original.keys() == chains.keys() == master['robot_chains'].keys()
            or trial['source_assignment_id'] != components['assignment_id']
            or master.get('assignment_id', components['assignment_id']) != components['assignment_id']
            or trial['source_run_id'] != components['run_id']
            or constraint.get('planning_profile_id', profile) != profile
            or not 0 <= start < len(original[robot]) or trial['accepted'] or trial['joint_verified']):
        raise ValueError('Stale tail order')
    exits = {x['robot_id']:x for x in trial['final_exits']}
    if len(exits) != len(trial['final_exits']) or set(exits) != {r for r,ops in chains.items() if ops}:
        raise ValueError('Invalid tail exit roster')
    paired = 'interval_selection' in trial
    if paired:
        _check_interval_binding(components, trial)
    updated = deepcopy(master)
    groups = updated.get('mode_component_ids', {})
    selected, assignments, pending, final = {}, [], [], []
    for r,old in original.items():
        ops = chains[r]
        rows = updated['robot_chains'][r]
        if (len(old) != len(ops) or len(old) != len(rows)
                or any(row['task_id'] != op['task_id'] or row['mode_id'] != op['mode_id']
                       or row['robot_id'] != r for row,op in zip(rows, old))):
            raise ValueError('Master differs from source components')
        if not old:
            continue
        old_paths = paths_of(components,r)
        paths = paths_of(trial,r)
        locked = (min(trial['interval_selection'].get(r,()), default=len(ops)) if paired
                  else start if r == robot else len(ops))
        if ops[:locked] != old[:locked] or exits[r]['task_id'] != ops[-1]['task_id']:
            raise ValueError('Tail changed the retained prefix or another robot')
        if not paired and r != robot and paths[-1] != old_paths[-1]:
            from shared_route_common_time import motion_path_id
            proof = trial.get('concurrent_exit',{})
            prior, revised = old_paths[-1], paths[-1]
            if (proof.get('robot_id') != r or proof.get('source_motion_id') != motion_path_id(r,prior)
                    or proof.get('revised_motion_id') != motion_path_id(r,revised)
                    or revised['q7'] != prior['q7'] or _tools(revised) != _tools(prior)
                    or _duration(revised) >= _duration(prior)):
                raise ValueError('Unbound concurrent return motion')
        source = {o['task_id']: (i,o) for i,o in enumerate(old)}
        if len(source) != len(ops):
            raise ValueError('Ambiguous task in source')
        initial = dict(task_id='@initial', mode_id='initial:'+r,
                       tool_symbol=old_paths[0].get('source_tool_symbol') or _tools(old_paths[0])[0])
        previous, clock, chain = initial, 0., []
        for i, (op, raw) in enumerate(zip([*ops, initial], paths)):
            if op is initial:
                j = len(ops)
            else:
                if op['task_id'] not in source:
                    raise ValueError('Task owner changed or task repeated')
                j, original_op = source.pop(op['task_id'])
                if any(op[k] != original_op[k] for k in
                       ('robot_id','mode_id','process','tool_symbol','static_component')):
                    raise ValueError('Tail modified a process command')
            q = raw['q7']
            begin = old_paths[0]['q7'][0] if i == 0 else previous['process']['q7'][-1]
            end = old_paths[-1]['q7'][-1] if op is initial else op['process']['q7'][0]
            if not q or q[0] != begin or q[-1] != end:
                raise ValueError('Disconnected suffix')
            prior = old[j-1] if j else initial
            path = (old_paths[j] if prior['mode_id'] == previous['mode_id'] and raw == old_paths[j]
                    else _bound_path(raw, r, previous, op))
            key = path['proposal_id']
            if not key or selected.setdefault(key, path) != path:
                raise ValueError('Duplicate air path identity')
            link = dict(path_id=key, path_available=True, full_current_connection_verified=False,
                        rail_distance_m=_rail(path), duration_s=_duration(path), duration_kind='directed_air_path',
                        source_task_id=previous['task_id'], target_task_id=op['task_id'],
                        source_component_id=groups.get(previous['mode_id'], previous['mode_id']),
                        target_component_id=groups.get(op['mode_id'], op['mode_id']))
            if op is initial:
                final.append(dict(link, task_id=previous['task_id'], robot_id=r,
                                  status='retained_exit_path_pending_joint'))
                updated['robot_estimated_completion_s'][r] = clock
                updated['robot_estimated_complete_cycle_s'][r] = clock + link['duration_s']
                break
            pending.append(dict(link, robot_id=r))
            clock += link['duration_s']
            duration = _duration(op['process'])
            row = rows[j]
            row.update(transfer=link, process_start_s=clock, process_end_s=clock+duration,
                       processing_duration_s=duration, current_joint_verified=False)
            row.pop('working_region_overlap_score', None)
            chain.append(row)
            assignments.append(dict(row, order=i+1, processing_status='已有沿胶可达路线',
                                    transfer_status='尾段换序后待共同时间核验'))
            previous = op
            clock += duration
        updated['robot_chains'][r] = chain
    aid = fingerprint(dict(profile=profile, assignments=assignments, constraint=constraint))
    if aid == components['assignment_id']:
        raise ValueError('No change of allocation')
    updated.update(assignment_id=aid, run_id=uuid4().hex, accepted=False, joint_verified=False,
                   pending_connections=pending, pending_final_exits=final, final_exit_path_available_count=len(final),
                   estimated_process_chain_makespan_s=max(updated['robot_estimated_completion_s'].values()),
                   estimated_complete_cycle_makespan_s=max(updated['robot_estimated_complete_cycle_s'].values()))
    for key in ('directed_route_search','joint_sequence_refinement_moves','initial_chain_score','refined_chain_score','timed_pair_feedback'):
        updated.pop(key, None)
    return updated, assignments, list(selected.values())
