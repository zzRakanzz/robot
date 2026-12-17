"""Enumerate directed suffix orders under travel-time and rail budgets.

Use the same route keys as sdk_tail_order._routes. Source i is the pose
after process i-1, except for the frozen prefix boundary first. Destination
j is the entry pose of process j, except n which is the fixed final exit.
The MILP never changes a process or inserts an unverified directed edge.
"""
from math import fsum, inf, isfinite
from time import perf_counter


def _walk(first, n, order):
    return tuple(zip((first, *(j+1 for j in order)), (*order, n)))


def _cycles(assignment, first, n):
    # Closing the fixed exit onto the frozen boundary gives a cycle cover.
    # Only a single cycle contains every task on the start-to-exit walk.
    remaining = set(range(first,n+1))
    cycles = []
    while remaining:
        node = min(remaining)
        cycle = []
        while node in remaining:
            remaining.remove(node)
            cycle.append(node)
            end = assignment[node]
            node = first if end == n else end+1
        cycles.append(cycle)
    return cycles


def solve_suffixes(routes, first, n, time_limit, rail_limit, deadline, *,
                   keep=5, prior=(), precedences=()):
    """Return distinct (travel_seconds, rail_metres, task_order) candidates.

    first and n bound a half-open process index range. Both resource bounds
    apply only to its gun-off travel, including the final exit. deadline is
    absolute perf_counter time. prior contains previously tried suffix orders;
    optional (before, after) indices refer to this arm's original task list.
    All candidates still require static and common-clock verification.
    """
    if keep < 1 or first >= n or perf_counter() >= deadline:
        return []
    if first < 0 or not (time_limit > 0. and rail_limit >= 0. and deadline > 0.):
        raise ValueError('Invalid suffix index, travel budget or deadline')
    width = n-first
    required = set()
    for before,after in precedences:
        if not (0 <= before < n and 0 <= after < n):
            raise ValueError('Precedence must reference processes of this arm')
        if before == after or (after < first and before >= after):
            return []
        if before >= first:
            required.add((before,after))
    edges = sorted((i,j) for i,j in routes if first <= i <= n and first <= j <= n
                   and i != j+1 and (i,j) != (first,n))
    nodes = range(first,n+1)
    if any({edge[k] for edge in edges} != set(nodes) for k in (0,1)):
        return []
    duration = [routes[e][0] for e in edges]
    rail = [routes[e][1] for e in edges]
    if not all(isfinite(x) and x >= 0. for x in (*duration,*rail)):
        raise ValueError('Directed travel costs must be finite and nonnegative')

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    edge_count = len(edges)
    at = {e:k for k,e in enumerate(edges)}
    # Rank variables are needed only when a process order has been specified.
    rank = {j:edge_count+j-first for j in range(first,n)} if required else {}
    columns = edge_count + len(rank)
    objective = np.zeros(columns)
    objective[:edge_count] = duration
    integer = np.zeros(columns,dtype=np.uint8)
    integer[:edge_count] = 1
    upper = np.ones(columns)
    upper[edge_count:] = width-1
    bounds = Bounds(0.,upper)
    rows, cols, values, lower, higher = [], [], [], [], []

    def add(terms, high, low=-inf):
        for column,value in terms:
            rows.append(len(lower))
            cols.append(column)
            values.append(value)
        lower.append(low)
        higher.append(high)

    # Exactly one incoming and one outgoing connection per process, a single
    # departure from the frozen prefix and a single arrival at the final exit.
    for side in (0,1):
        for node in nodes:
            add(((k,1.) for k,e in enumerate(edges) if e[side] == node),1.,1.)
    if isfinite(time_limit):
        add(enumerate(duration),time_limit-1e-8)
    if isfinite(rail_limit):
        add(enumerate(rail),rail_limit+1e-9)
    if required:
        for k,(i,j) in enumerate(edges):
            if i != first and j != n:
                add(((rank[i-1],1.),(rank[j],-1.),(k,width)),width-1)
        for before,after in sorted(required):
            add(((rank[before],1.),(rank[after],-1.)),-1.)

    def exclude(order):
        walk = _walk(first,n,order)
        if all(edge in at for edge in walk):
            add(((at[e],1.) for e in walk),len(walk)-1)

    for order in prior:
        if sorted(order) != list(range(first,n)):
            raise ValueError('Expected a complete suffix order to exclude')
        exclude(order)

    results = []
    while len(results) < keep and perf_counter() < deadline:
        matrix = coo_matrix((values,(rows,cols)),shape=(len(lower),columns)).tocsc()
        constraints = LinearConstraint(matrix,lower,higher)
        remaining = deadline-perf_counter()
        if remaining <= 0.:
            break
        options = dict(mip_rel_gap=0.)
        if isfinite(remaining):
            options['time_limit'] = remaining
        solution = milp(objective,integrality=integer,bounds=bounds,
                        constraints=constraints,options=options)
        if not solution.success or perf_counter() >= deadline:
            break
        assignment = {i:j for (i,j),value in zip(edges,solution.x) if value > .5}
        if len(assignment) != width+1 or set(assignment.values()) != set(nodes):
            raise ValueError('Invalid integral assignment')
        cycles = _cycles(assignment,first,n)
        if len(cycles) > 1:
            for cycle in cycles:
                members = set(cycle)
                add(((k,1.) for k,(i,j) in enumerate(edges)
                     if i in members and (first if j == n else j+1) in members),len(cycle)-1)
            continue
        order = tuple(node-1 for node in cycles[0][1:])
        exclude(order)
        # Recompute the physical costs before accepting a solver-tolerance tie.
        time = fsum(routes[e][0] for e in assignment.items())
        distance = fsum(routes[e][1] for e in assignment.items())
        if time >= time_limit-1e-8:
            break
        if distance <= rail_limit+1e-9:
            results.append((time,distance,order))
    return sorted(results)
