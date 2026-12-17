"""Reachability-first assignment/order with task-pair occupancy costs.

Only supplied reachable whole modes enter the assignment. Existing directed
air paths are used when available; missing connections remain planning work.
Projected working-region overlap guides ordering and is never collision proof.
"""
from collections import defaultdict
from heapq import heappop, heappush
from math import dist, isfinite
from numbers import Real
from collections.abc import Mapping


def expand_retained_transfer_graph(modes, transfers, *, transit_modes, rail_bounds_by_robot, auxiliary_air_paths=(), initial_states=None,
                                   tool_geometry_groups=None):
    """Connect retained paths through identical physical seven-axis states.

    modes selects the processing endpoints. transit_modes supplies all current
    qualified process paths that remain available for gun-off travel.
    A previously processed curve can be traversed gun-off in either direction.
    Each geometric edge and its original duration is retained; the processing
    order of any actual task is unchanged. No straight-line shortcut is added.
    """
    graphs = defaultdict(lambda:defaultdict(list))
    by_group = defaultdict(list)
    tool_geometry_groups = tool_geometry_groups or {}

    def within(robot,pose):
        lo,hi=rail_bounds_by_robot[robot]
        return lo<=pose[0]<=hi

    def group(robot, tool):
        return robot,tool_geometry_groups.get(tool,tool)

    def add(group, path, reference):
        poses, times = path['q7'], path['time_s']
        if not poses or len(poses) != len(times):
            return
        for i,(qa,qb) in enumerate(zip(poses,poses[1:])):
            if not(within(group[0],qa)and within(group[0],qb)):
                continue
            duration = times[i+1]-times[i]
            a,b = tuple(qa),tuple(qb)
            piece = dict(q7=[qa,qb],time_s=[0.,duration])
            origin = dict(reference,first_source_node=i,last_source_node=i+1)
            graphs[group][a].append((b,duration,piece,False,origin))
            graphs[group][b].append((a,duration,piece,True,origin))

    # Invalid whole modes cannot gain execution eligibility from legal first
    # and last nodes. Their individually legal gun-off edges remain reusable.
    def unique_modes(values):
        # The same qualified mode may be supplied by several evidence providers.
        # Keep its first occurrence, preserving the original tie-breaking order.
        # Repeated IDs with different motion are malformed, not cache hits.
        seen = {}
        for mode in values:
            signature = (mode['robot_id'], mode['tool_symbol'], mode['task_id'],
                         tuple(map(tuple,mode['process']['q7'])), tuple(mode['process']['time_s']))
            identity = mode['mode_id']
            if identity in seen:
                if seen[identity] != signature:
                    raise ValueError('Repeated mode ID refers to different physical commands: '+identity)
                continue
            seen[identity] = signature
            yield mode

    endpoints = [m for m in unique_modes(modes) if all(within(m['robot_id'],q)for q in m['process']['q7'])]
    for robot,state in (initial_states or {}).items():
        if not within(robot,state['q7']):
            raise ValueError('Registered initial state is outside current rail bounds: '+robot)
        endpoints.append(dict(robot_id=robot,tool_symbol=state['tool_symbol'],task_id='@initial',
                              mode_id='initial:'+robot,process=dict(q7=[state['q7']],time_s=[0.])))
    for mode in unique_modes(transit_modes):
        key = group(mode['robot_id'],mode['tool_symbol'])
        add(key,mode['process'],dict(kind='process_geometry_traversed_gun_off',mode_id=mode['mode_id'],
                                    source_tool_symbol=mode['tool_symbol']))
    for mode in endpoints:
        by_group[group(mode['robot_id'],mode['tool_symbol'])].append(mode)
    for path in transfers:
        if path.get('time_s') is not None:
            add(group(path['robot_id'],path['tool_symbol']),path,
                dict(kind='retained_transfer',path_id=path.get('proposal_id',path.get('materialized_id')),
                     source_tool_symbol=path['tool_symbol']))
    for path in auxiliary_air_paths:
        add(group(path['robot_id'],path['tool_symbol']),path,
            dict(kind='retained_air_corridor',path_id=path.get('path_id',path.get('air_path_id')),
                 source=path.get('source',path.get('source_binding')),source_tool_symbol=path['tool_symbol']))
    output = []
    for key, members in by_group.items():
        robot = key[0]
        graph = graphs[key]
        for source in members:
            origin = tuple(source['process']['q7'][-1])
            costs,previous = {origin:0.},{}
            heap = [(0.,origin)]
            while heap:
                value,node = heappop(heap)
                if value != costs[node]:
                    continue
                for target,duration,path,reverse,reference in graph[node]:
                    candidate = value+duration
                    if candidate < costs.get(target,float('inf')):
                        costs[target] = candidate
                        previous[target] = node,path,reverse,reference
                        heappush(heap,(candidate,target))
            for target in members:
                if target['task_id'] == source['task_id']:
                    continue
                node = tuple(target['process']['q7'][0])
                if node not in costs:
                    continue
                pieces = []
                while node != origin:
                    ancestor,path,reverse,reference = previous[node]
                    pieces.append((path,reverse,reference))
                    node = ancestor
                poses,times,slices = [list(origin)],[0.],[]
                tools = [source['tool_symbol']]
                selections = []
                for path,reverse,reference in reversed(pieces):
                    q = list(reversed(path['q7'])) if reverse else path['q7']
                    dt = [b-a for a,b in zip(path['time_s'],path['time_s'][1:])]
                    if reverse:
                        dt.reverse()
                    port = reference['source_tool_symbol']
                    if tools[-1] != port:
                        selections.append(dict(time_s=times[-1],q7=poses[-1],
                                               from_tool=tools[-1],to_tool=port,gun_on=False))
                        tools[-1] = port
                    for pose,duration in zip(q[1:],dt):
                        poses.append(list(pose))
                        times.append(times[-1]+duration)
                        tools.append(port)
                    slices.append(dict(reference,reversed_as_air=reverse))
                if tools[-1] != target['tool_symbol']:
                    selections.append(dict(time_s=times[-1],q7=poses[-1],from_tool=tools[-1],
                                           to_tool=target['tool_symbol'],gun_on=False))
                    tools[-1] = target['tool_symbol']
                output.append(dict(robot_id=robot,tool_symbol=target['tool_symbol'],
                    source_tool_symbol=source['tool_symbol'],tool_symbols=tools,nozzle_selection_events=selections,
                    source_task_id=source['task_id'],target_task_id=target['task_id'],
                    source_mode_id=source['mode_id'],target_mode_id=target['mode_id'],
                    q7=poses,time_s=times,glue_on=[False]*len(poses),
                    proposal_id='retained_graph:'+source['mode_id']+'->'+target['mode_id'],
                    source_slices=slices,candidate_kind='shortest_retained_spatial_path',
                    static_geometry_path_reused=True,current_connection_verified=False,
                    old_peer_evidence_inherited=False,joint_verified=False))
    return output


def _process_duration(mode):
    times = mode['process']['time_s']
    return times[-1] - times[0]


def _axis_vector(values, label, *, positive=False):
    result = tuple(values)
    if not result or any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v)
                         or (positive and v<=0) for v in result):
        raise ValueError(label + ': finite ' + ('positive ' if positive else '') + 'axis values required')
    return result


def _axis_time(a, b, axis_speeds):
    first=_axis_vector(a,'initial axis state');last=_axis_vector(b,'terminal axis state')
    speeds=_axis_vector(axis_speeds,'axis speed limits',positive=True)
    if not len(first)==len(last)==len(speeds):
        raise ValueError('Initial, terminal and speed vectors must have the same axis count')
    duration=max(abs(y-x)/v for x,y,v in zip(first,last,speeds,strict=True))
    if not isfinite(duration):raise ValueError('Axis-time lower bound must be finite')
    return duration


def _working_region(points, padding):
    # X-Z projection describes where opposing arms enter the same section of
    # the vehicle. It does not mirror or change the actual processing targets.
    return (min(p[0] for p in points)-padding, max(p[0] for p in points)+padding,
            min(p[2] for p in points)-padding, max(p[2] for p in points)+padding)


def _region_overlap(a, b):
    area = max(0., min(a[1], b[1])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[2], b[2]))
    denominator = min((a[1]-a[0])*(a[3]-a[2]), (b[1]-b[0])*(b[3]-b[2]))
    return area/denominator if denominator else 0.


def _closed_chains(robots, modes, forward, paths, round_trip, rebuild, incumbent, budget, allow_subset):
    """Search simple task chains, closing one arm at a time on retained edges.

    A return through a task consumed by another arm is not a valid exit.
    Reverse reachability is a necessary filter. Only a disjoint cover with
    actual final edges can replace the incumbent. The search budget counts
    expanded prefixes; a cutoff gives no infeasibility certificate.
    """
    bit = {t: 1 << i for i, t in enumerate(sorted({m['task_id'] for m in modes.values()}))}
    full = (1 << len(bit)) - 1
    task_bits = {mid:bit[m['task_id']] for mid,m in modes.items() if mid in round_trip}
    suffix = [0] * (len(robots)+1)
    available = dict.fromkeys(robots, 0)
    for mid, mask in task_bits.items():
        available[modes[mid]['robot_id']] |= mask
    for i in reversed(range(len(robots))):
        suffix[i] = suffix[i+1] | available[robots[i]]
    options = {}
    for start, neighbors in forward.items():
        moves = []
        for mid in neighbors:
            if mid not in task_bits:
                continue
            t = paths[start, mid]['time_s']
            moves.append((t[-1]-t[0]+_process_duration(modes[mid]), mid))
        options[start] = sorted(moves)
    expanded = leaves = 0
    best = incumbent
    best_size = 0 if incumbent is None else sum(map(len, incumbent[0].values()))
    required = max(1, best_size) if allow_subset else len(bit)
    # Explicit stack also supports long jobs without a recursion limit.
    stack = [(0, 0, (), 0.)] if full and suffix[0].bit_count() >= required else []
    while stack and expanded < budget:
        i, used, orders, elapsed = stack.pop()
        expanded += 1
        capacity = (used | suffix[i]).bit_count()
        if capacity < required:
            continue
        if i == len(robots):
            leaves += 1
            result = rebuild(dict(zip(robots, orders)))
            if result is not None and (capacity > best_size or best is None or result[2] < best[2]):
                best = result
                best_size = required = capacity
            continue
        root = 'initial:'+robots[i]
        if len(orders) == i:
            orders += ((),)
        tail = orders[-1][-1] if orders[-1] else root
        # Do not prune a longer schedule when it could cover more routes.
        bound = best[2][0] + 1e-9 if best is not None and capacity == best_size else float('inf')
        may_close = (used | suffix[i+1]).bit_count() >= required
        if may_close and tail != root:
            edge = paths.get((tail, root))
            may_close = edge is not None and elapsed + edge['time_s'][-1]-edge['time_s'][0] <= bound
        # Explore both ending a chain and extending it, without using a task
        # twice or passing through another task's dispensing mode as air travel.
        if may_close and orders[-1]:
            stack.append((i+1, used, orders, 0.))
        for dt, mid in reversed(options.get(tail, ())):
            mask = task_bits[mid]
            if used & mask or elapsed+dt > bound:
                continue
            stack.append((i, used | mask, orders[:-1]+(orders[-1]+(mid,),), elapsed+dt))
        if may_close and not orders[-1]:
            stack.append((i+1, used, orders, 0.))
    return best, dict(prefixes=expanded, closed_orders=leaves, budget=budget,
                      truncated=bool(stack), replaced=best is not incumbent)


def plan_reachable_tasks(modes, transfers, task_points, robot_regions, *,
                         axis_speed_limits_by_robot,
                         initial_q7=None, pair_clearance=None, air_speed_m_s=1.,
                         region_padding_m=.15, failed_modes=(), failed_connections=(),
                         retained_paths_only=False):
    """Build a proposed multi-arm assignment from actual whole-mode evidence.

    ``robot_regions`` maps each robot to {side, interval_m}; robot names and
    rail lengths are not built into the algorithm. ``pair_clearance`` may
    supply an evaluated forbidden-overlap result for a proposed task pair:
    {status:'blocked', release_after_s:...}, {status:'allowed'}, or unknown.
    Unknown never removes a reachable mode. Actual geometric feedback targets
    one mode/connection or timed pair, rather than deleting the entire task.
    """
    if not isinstance(axis_speed_limits_by_robot,Mapping) or set(axis_speed_limits_by_robot)!=set(robot_regions):
        raise ValueError('Explicit full-axis speed limits are required for every robot')
    speeds={r:_axis_vector(axis_speed_limits_by_robot[r],r+' axis speed limits',positive=True)
            for r in robot_regions}
    if not isinstance(initial_q7,Mapping) or set(initial_q7)!=set(robot_regions):
        raise ValueError('An initial axis state is required for every robot')
    def check_state(robot,values,label):
        if robot not in speeds:raise ValueError('Axis state belongs to an unknown robot: '+robot)
        state=_axis_vector(values,label)
        if len(state)!=len(speeds[robot]):raise ValueError(label+': state/speed axis counts differ')
    for robot,values in initial_q7.items():check_state(robot,values,robot+' initial state')
    excluded = set(failed_modes)
    forbidden_edges = {tuple(v) for v in failed_connections}
    by_task = defaultdict(list)
    for m in modes:
        if m.get('new_numeric_process_pass') and m['mode_id'] not in excluded:
            poses=m['process']['q7']
            if not poses:raise ValueError('A process mode must contain axis states')
            check_state(m['robot_id'],poses[0],m['mode_id']+' process start')
            check_state(m['robot_id'],poses[-1],m['mode_id']+' process end')
            by_task[m['task_id']].append(m)
    regions = {t:_working_region(task_points[t], region_padding_m) for t in by_task}
    # Resolve directed endpoints only among selected, axis-valid modes. A
    # missing mode label is unambiguous only up to the exact physical state.
    endpoints = defaultdict(list)
    roots = {'initial:'+r for r in robot_regions}
    for r, q in initial_q7.items():
        for end in ('source', 'target'):
            endpoints[r, '@initial', end, tuple(q)].append('initial:'+r)
    for options in by_task.values():
        for m in options:
            for end, node in (('source', -1), ('target', 0)):
                q = m['process']['q7'][node]
                endpoints[m['robot_id'], m['task_id'], end, tuple(q)].append(m['mode_id'])

    def matches(edge, end, node):
        key = edge['robot_id'], edge[end+'_task_id'], end, tuple(edge['q7'][node])
        label = edge.get(end+'_mode_id')
        return [mid for mid in endpoints.get(key, ()) if label is None or label == mid]

    def link_duration(edge):
        return edge['time_s'][-1] - edge['time_s'][0]

    paths = {}
    forward, backward = defaultdict(set), defaultdict(set)
    for edge in transfers:
        key = edge['robot_id'], edge['source_task_id'], edge['target_task_id']
        if edge.get('time_s') is None or key in forbidden_edges or key[1] == key[2]:
            continue
        for a in matches(edge, 'source', 0):
            for b in matches(edge, 'target', -1):
                old = paths.get((a, b))
                if old is None or link_duration(edge) < link_duration(old):
                    paths[a, b] = edge
                forward[a].add(b)
                backward[b].add(a)

    def known_edge(robot, previous, following):
        a = previous['mode_id'] if previous else 'initial:'+robot
        b = following['mode_id'] if following else 'initial:'+robot
        return paths.get((a, b))

    def visit(graph, starts):
        seen = set(starts)
        todo = list(starts)
        while todo:
            for mid in graph.get(todo.pop(), ()):
                if mid not in seen:
                    seen.add(mid)
                    todo.append(mid)
        return seen

    ingress = visit(forward, roots)
    egress = visit(backward, roots)
    round_trip = ingress & egress
    # Weak components are only for grouping pending geometric bridge requests.
    components = {}
    all_nodes = roots | {m['mode_id'] for options in by_task.values() for m in options}
    for mid in sorted(all_nodes):
        if mid in components:
            continue
        components[mid] = mid
        todo = [mid]
        while todo:
            node = todo.pop()
            for neighbor in forward[node] | backward[node]:
                if neighbor not in components:
                    components[neighbor] = mid
                    todo.append(neighbor)

    deferred_mode_options = []
    connection_gaps = []
    for task, options in by_task.items():
        connected = [m for m in options if m['mode_id'] in round_trip]
        for m in options:
            mid = m['mode_id']
            if mid not in round_trip:
                issue = dict(task_id=task, mode_id=mid, robot_id=m['robot_id'],
                             missing_ingress=mid not in ingress, missing_return=mid not in egress)
                connection_gaps.append(issue)
                if connected:
                    deferred_mode_options.append(dict(issue, reason='directed_alternative_available'))
        if connected:
            by_task[task] = connected

    def contiguous_regions(order):
        blocks=[]
        for mode_id in order:
            region=components[mode_id]
            if not blocks or blocks[-1]!=region:blocks.append(region)
        return len(blocks)==len(set(blocks))
    chains = {r:[] for r in robot_regions}
    ready = {r:0. for r in robot_regions}
    excluded_pairs = []

    def exit_cost(robot, mode):
        edge = known_edge(robot,mode,None)
        if edge is not None:
            return edge['time_s'][-1]-edge['time_s'][0]
        return _axis_time(mode['process']['q7'][-1],initial_q7[robot],speeds[robot])

    terminal_cost = {robot:0. for robot in chains}

    def connection(robot, previous, mode):
        target = mode['task_id']
        origin = previous['task_id'] if previous else '@initial'
        if (robot, origin, target) in forbidden_edges:
            return None
        edge = known_edge(robot,previous,mode)
        if edge is not None:
            return dict(source_task_id=origin, target_task_id=target,
                        duration_s=edge['time_s'][-1]-edge['time_s'][0],
                        duration_kind='retained_path_time',
                        path_id=edge.get('proposal_id', edge.get('materialized_id')),
                        path_available=True,
                        source_component_id=components[previous['mode_id'] if previous else 'initial:'+robot],
                        target_component_id=components[mode['mode_id']],
                        full_current_connection_verified=edge.get('current_connection_verified') is True,
                        rail_distance_m=sum(abs(b[0]-a[0]) for a,b in zip(edge['q7'],edge['q7'][1:])))
        q0 = previous['process']['q7'][-1] if previous else initial_q7.get(robot)
        q1 = mode['process']['q7'][0]
        if q0 is None:
            return None
        duration = _axis_time(q0,q1,speeds[robot])
        if previous:
            duration = max(duration, dist(task_points[origin][-1], task_points[target][0])/air_speed_m_s)
        return dict(source_task_id=origin, target_task_id=target, duration_s=duration,
                    duration_kind='motion_lower_bound_pending_path', path_id=None,
                    source_component_id=components[previous['mode_id'] if previous else 'initial:'+robot],
                    target_component_id=components[mode['mode_id']],
                    path_available=False, full_current_connection_verified=False,
                    rail_distance_m=abs(q1[0]-q0[0]))

    def place(mode, earliest, schedule, lookup):
        # A release can move the candidate into a different arm's reservation.
        # Restart after each shift, including previously visited arms.
        start = earliest
        duration = _process_duration(mode)
        robot = mode['robot_id']
        for _ in range(2 + 2*sum(len(seq) for seq in schedule.values())):
            cost = 0.
            shift = None
            for other, operations in schedule.items():
                if other == robot:
                    continue
                for op in operations:
                    overlap = min(start+duration, op['process_end_s'])-max(start, op['process_start_s'])
                    if overlap <= 0:
                        continue
                    if pair_clearance is not None:
                        answer = pair_clearance(mode, start, lookup[op['mode_id']], op['process_start_s'])
                        if answer and answer.get('status') == 'blocked':
                            release = answer.get('release_after_s')
                            if release is None or not isfinite(release) or release <= start:
                                return None, dict(mode_id=mode['mode_id'], other_mode_id=op['mode_id'], start_s=start)
                            shift = release
                            break
                    if robot_regions[robot]['side'] != robot_regions[other]['side']:
                        cost += overlap*_region_overlap(regions[mode['task_id']], regions[op['task_id']])
                if shift is not None:
                    break
            if shift is None:
                return start, cost
            start = shift
        return None, dict(mode_id=mode['mode_id'], start_s=start, reason='release_limit')

    mode_lookup = {m['mode_id']:m for ms in by_task.values() for m in ms}
    remaining = set(by_task)
    while remaining:
        proposals = []
        tails = {r: seq[-1]['mode_id'] if seq else 'initial:'+r for r, seq in chains.items()}
        known = {mid for tail in tails.values() for mid in forward[tail]
                 if mid in mode_lookup and mode_lookup[mid]['task_id'] in remaining}
        # Without a timing veto a retained edge dominates any hypothetical
        # bridge. Avoid scoring unreachable successors at every prefix.
        only_known = bool(known) and pair_clearance is None
        in_region = set() if only_known else {
            m['robot_id'] for task in remaining for m in by_task[task]
            if components[m['mode_id']] == components[tails[m['robot_id']]]}
        tasks = {mode_lookup[mid]['task_id'] for mid in known} if only_known else remaining
        for task in sorted(tasks):
            for mode in by_task[task]:
                robot = mode['robot_id']
                if only_known and mode['mode_id'] not in known:
                    continue
                if robot in in_region and components[mode['mode_id']] != components[tails[robot]]:
                    continue
                previous = mode_lookup[tails[robot]] if chains[robot] else None
                link = connection(robot, previous, mode)
                if link is None:
                    continue
                start, pair_cost = place(mode, ready[robot]+link['duration_s'], chains, mode_lookup)
                if start is None:
                    excluded_pairs.append(pair_cost)
                    continue
                duration = _process_duration(mode)
                finish = start+duration
                cmax = max(finish+exit_cost(robot,mode),
                           max((v+terminal_cost[r] for r,v in ready.items() if r != robot),default=0.))
                # A missing path is not assigned zero setup time. Path search
                # follows this proposal within the same allocation operation.
                score = (not link['path_available'], cmax, pair_cost, link['rail_distance_m'], finish, task, robot)
                proposals.append((score, mode, start, finish, link, pair_cost))
        if not proposals:
            break
        _, mode, start, finish, link, pair_cost = min(proposals,key=lambda x:x[0])
        task, robot = mode['task_id'], mode['robot_id']
        row = dict(task_id=task, seam_id=task, robot_id=robot, mode_id=mode['mode_id'],
                   tool_symbol=mode['tool_symbol'], process_start_s=start,process_end_s=finish,
                   processing_duration_s=_process_duration(mode), transfer=link,
                   working_region_overlap_score=pair_cost,
                   whole_process_reachable=True, current_joint_verified=False)
        chains[robot].append(row)
        ready[robot] = finish
        terminal_cost[robot] = exit_cost(robot,mode)
        remaining.remove(task)
    # Refine task pairing through sequence moves. Evaluate the four complete
    # chains together so that changing one robot's order changes which tasks
    # overlap on the opposite side. This uses actual task positions, with no
    # assumed geometric mirror or matching task names.
    def rebuild(sequences):
        out = {r:[] for r in chains}
        completion = {r:0. for r in chains}
        rail_distance = occupancy = 0.
        cycle_completion = dict(completion)
        for rid, sequence in sequences.items():
            if not contiguous_regions(sequence):
                return None
            previous = None
            for mid in sequence:
                mode = mode_lookup[mid]
                link = connection(rid, previous, mode)
                if link is None:
                    return None
                start, cost = place(mode, completion[rid]+link['duration_s'], out, mode_lookup)
                if start is None:
                    return None
                finish = start+_process_duration(mode)
                out[rid].append(dict(task_id=mode['task_id'], seam_id=mode['task_id'],
                    robot_id=rid, mode_id=mid, tool_symbol=mode['tool_symbol'],
                    process_start_s=start, process_end_s=finish, working_region_overlap_score=cost,
                    processing_duration_s=_process_duration(mode),transfer=link,
                    whole_process_reachable=True,current_joint_verified=False))
                completion[rid] = finish
                occupancy += cost
                rail_distance += link['rail_distance_m']
                previous = mode
            if previous is not None:
                cycle_completion[rid] = completion[rid] + exit_cost(rid, previous)
                edge = known_edge(rid, previous, None)
                q = edge['q7'] if edge else [previous['process']['q7'][-1], initial_q7[rid]]
                rail_distance += sum(abs(b[0]-a[0]) for a,b in zip(q,q[1:]))
        return out,completion,(max(cycle_completion.values(),default=0.),occupancy,rail_distance)

    def closed(rid, seq):
        return not seq or ((seq[-1]['mode_id'], 'initial:'+rid) in paths
                           and all(op['transfer']['path_available'] for op in seq))

    def order_gaps(rid, order):
        if not order:
            return 0
        home = 'initial:'+rid
        return sum((a,b) not in paths for a,b in zip([home]+order,order+[home]))
    sequences = {r:[o['mode_id'] for o in ops] for r,ops in chains.items()}
    original = rebuild(sequences)
    current = original
    moves = 0
    # Adjacent swaps and moving an operation to the end both preserve each
    # complete processing path. End relocation is important when the final
    # gun-off exit is long; local swaps alone cannot expose a better endpoint.
    if current is not None:
        for _ in range(2):
            best = current
            gaps = {r: order_gaps(r, seq) for r, seq in sequences.items()}
            best_gaps = sum(gaps.values())
            best_sequences = None
            for rid, order in sequences.items():
                blocks=[]
                for mode_id in order:
                    if not blocks or components[blocks[-1][0]]!=components[mode_id]:blocks.append([])
                    blocks[-1].append(mode_id)
                block_orders=[]
                for index in range(len(blocks)-1):
                    adjacent=list(blocks);adjacent[index],adjacent[index+1]=adjacent[index+1],adjacent[index]
                    last=list(blocks);last.append(last.pop(index))
                    block_orders.extend([[m for block in groups for m in block] for groups in (adjacent,last)])
                for index in range(len(order)-1):
                    adjacent = list(order)
                    adjacent[index],adjacent[index+1] = adjacent[index+1],adjacent[index]
                    last = list(order)
                    last.append(last.pop(index))
                    block_orders.extend((adjacent,last))
                for changed_order in block_orders:
                    count = sum(gaps.values()) - gaps[rid] + order_gaps(rid, changed_order)
                    if count > best_gaps:
                        continue
                    trial = dict(sequences)
                    trial[rid] = changed_order
                    result = rebuild(trial)
                    if result is not None and (count, result[2]) < (best_gaps, best[2]):
                        best, best_gaps, best_sequences = result, count, trial
            if best_sequences is None:
                break
            sequences,current = best_sequences,best
            moves += 1
        chains,ready,_ = current

    # The local order can use a different arm for the only way out. Search
    # alternate allocations jointly with their directed paths before requesting
    # new geometric connections. Dense, already complete batches keep the
    # local schedule when the order space exceeds the refinement budget.
    has_cover = not remaining and all(closed(r,seq) for r,seq in chains.items())
    search = dict(prefixes=0, closed_orders=0, truncated=False, replaced=False)
    if not has_cover or (current is not None and len(by_task) <= 12):
        incumbent = current if has_cover else None
        # Keep already closed arms even if the branch budget is exhausted
        # before an alternative for a broken arm can be found.
        if retained_paths_only and not has_cover:
            kept = {r: [op['mode_id'] for op in seq] if closed(r,seq) else []
                    for r,seq in chains.items()}
            if any(kept.values()):
                incumbent = rebuild(kept)
        proposal, search = _closed_chains(list(chains), mode_lookup, forward, paths, round_trip,
                                         rebuild, incumbent, max(512, 120000//max(1,len(by_task))),
                                         retained_paths_only)
        if proposal is not None and (search['replaced'] or not has_cover):
            search['replaced'] = True
            current = proposal
            chains, ready, _ = current
            remaining = set(by_task) - {op['task_id'] for seq in chains.values() for op in seq}
    closed_ids = sorted(op['task_id'] for r,seq in chains.items() if closed(r,seq) for op in seq)
    search.update(missing_directions=connection_gaps, closed_task_ids=closed_ids,
                  closed_task_count=len(closed_ids),
                  complete_retained_chains=bool(by_task) and len(closed_ids) == len(by_task))
    pending = [dict(robot_id=r,**operation['transfer']) for r,ops in chains.items()
               for operation in ops if not operation['transfer']['full_current_connection_verified']]
    # The final exit contributes to the objective once per complete sequence.
    # A missing exit uses a nonzero motion lower bound and remains unresolved.
    exits = []
    cycle_completion = dict(ready)
    for robot,sequence in chains.items():
        if not sequence:
            continue
        task = sequence[-1]['task_id']
        edge = known_edge(robot,mode_lookup[sequence[-1]['mode_id']],None)
        if edge is None:
            mode = mode_lookup[sequence[-1]['mode_id']]
            duration = exit_cost(robot,mode)
            exits.append(dict(robot_id=robot,task_id=task,status='exit_path_required',
                              duration_s=duration,duration_kind='motion_lower_bound_pending_path'))
        else:
            duration = edge['time_s'][-1]-edge['time_s'][0]
            exits.append(dict(robot_id=robot,task_id=task,status='retained_exit_path_pending_joint',
                              path_id=edge.get('proposal_id'),duration_s=duration,duration_kind='retained_path_time'))
        cycle_completion[robot] += duration
    return dict(schema='reachable_task_coupled_allocation/v1',
                method='reachability_filtered_list_scheduling_with_pair_occupancy',
                robot_chains=chains,assigned_task_count=sum(map(len,chains.values())),
                directed_route_search=search,
                reachable_task_count=len(by_task),pending_task_ids=sorted(remaining),
                estimated_process_chain_makespan_s=max(ready.values(),default=0.),
                estimated_complete_cycle_makespan_s=max(cycle_completion.values(),default=0.),
                robot_estimated_completion_s=ready,
                robot_estimated_complete_cycle_s=cycle_completion,
                estimate_excludes_final_exit=False,estimated_times_are_execution_measurements=False,
                axis_cost_model=dict(kind='maximum_axis_displacement_over_registered_speed',
                    axis_speed_limits_by_robot={r:list(v)for r,v in speeds.items()},
                    axis_count_by_robot={r:len(v)for r,v in speeds.items()},
                    applies_to='unplanned_connection_and_exit_lower_bounds',
                    retained_path_times_recomputed=False,path_qualification_claimed=False),
                pending_connections=pending,pending_final_exits=exits,
                final_exit_path_available_count=sum('path_id' in e for e in exits),
                timed_pair_feedback=excluded_pairs,
                mode_component_ids=components,
                deferred_disconnected_mode_options=deferred_mode_options,
                component_contiguous_ordering=True,
                unconnected_component_pairs=sorted({tuple(sorted((p['source_component_id'],p['target_component_id'])))
                    for p in pending if not p['path_available']}),
                joint_sequence_refinement_moves=moves,
                initial_chain_score=list(original[2]) if original is not None else None,
                refined_chain_score=list(current[2]) if current is not None else None,
                pair_score_scope='projected_working_region_priority_not_collision_clearance',
                objective_order=['reachable_coverage','estimated_makespan','pair_region_overlap','rail_motion'],
                process_geometry_modified=False,per_task_initial_reset=False,
                accepted=False,joint_verified=False,requires_integrated_path_completion=True)
