"""Align a reserved group with its peers through shared gun-off holds."""
from bisect import bisect_right
from collections import Counter
from math import isfinite
def first_reserved_conflict(start, local_times, peer_clocks, distances, *,
                            clearance_m, max_step_s=.05):
    """Return (peer, local_time) at the first failed common-clock sample.

    distances(peer, local, absolute) receives NumPy time arrays for the
    proposed motion and the fixed reservation. The caller evaluates all
    relevant moving and parked geometry and returns lower bounds in metres.
    Use in fit_idle_slot's check callback. No new conflict interval is
    inferred. A clear result covers only the sampled times for this motion.
    """
    import numpy as np
    if (not isfinite(start) or start < 0 or not isfinite(max_step_s) or
            max_step_s <= 0 or not isfinite(clearance_m) or clearance_m <= 0):
        raise ValueError("Invalid time or clearance")
    local = np.asarray(local_times, float)
    if (local.ndim != 1 or len(local) < 2 or local[0] != 0 or
            not np.isfinite(local).all() or (np.diff(local) <= 0).any()):
        raise ValueError("Expected a strictly increasing time grid from zero")
    clocks = [start + local]
    end = clocks[0][-1]
    for values in peer_clocks.values():
        t = np.asarray(values, float)
        if (t.ndim != 1 or not t.size or not np.isfinite(t).all()
                or (np.diff(t) <= 0).any()):
            raise ValueError("Invalid peer reservation")
        clocks.append(t[(t >= start) & (t <= end)])
    grid = np.unique(np.concatenate(clocks))
    spans = np.diff(grid)
    counts = np.ceil(spans / max_step_s).astype(int)
    extra = [np.linspace(grid[i], grid[i+1], counts[i]+1)[1:-1]
             for i in np.flatnonzero(counts > 1)]
    if extra:
        grid = np.sort(np.concatenate([grid, *extra]))
    relative = np.clip(grid - start, 0., local[-1])
    relative[0] = 0.
    relative[-1] = local[-1]
    first = None
    stop = len(grid)
    for peer in peer_clocks:
        gap = np.asarray(distances(peer, relative[:stop], grid[:stop]), float)
        if gap.shape != (stop,) or not np.isfinite(gap).all():
            raise ValueError("Expected one finite gap per reservation sample")
        bad = np.flatnonzero(gap < clearance_m)
        if bad.size:
            stop = int(bad[0])
            first = (peer, float(relative[stop]))
            if stop == 0:
                break
    return first


def fit_idle_slot(starts, check, revisit):
    """Test starts in priority order, rejecting only witnessed conflicts.

    check(start) returns None for a feasible insertion or (peer, local_time).
    revisit(start, peer, local_time) checks the same moving pose against the
    peer's actual position at the proposed new time. No conflict interval
    is extrapolated from a single pose. Call again after changing a peer.
    """
    tested=[]
    witnesses=[]
    skipped=[]
    for t in dict.fromkeys(starts):
        if not isfinite(t) or t<0:
            raise ValueError("Invalid start time")
        hit=next(((peer,tau) for peer,tau in reversed(witnesses)
                  if revisit(t,peer,tau)),None)
        if hit is not None:
            skipped.append((t,*hit))
            continue
        tested.append(t)
        hit=check(t)
        if hit is None:
            return dict(start=t, tested=tested, skipped=skipped, conflicts=witnesses)
        peer,tau=hit
        if not isfinite(tau) or tau<0:
            raise ValueError("Expected a local conflict time")
        witnesses.append((peer,tau))
    return dict(start=None, tested=tested, skipped=skipped, conflicts=witnesses)

def active(intervals):
    events=Counter()
    for chain in intervals.values():
        for a,b in chain:
            if not isfinite(a+b) or a>=b: raise ValueError("Invalid process duration")
            events[a]+=1;events[b]-=1
    n=0;previous=None
    for t in sorted(events):
        if n and t>previous:yield previous,t,n
        n+=events[t];previous=t

def spectrum(rows,peers,levels,cap):
    # For each pair of disjoint process runs, intersection length as a
    # function of relative delay is a trapezoid. Store changes in slope.
    jumps={}
    for a,b,n in rows:
        for u,v,m in peers:
            if u-b>cap:break
            if v-a<0:continue
            for k,h in enumerate(levels):
                delta=int(n+m>=h)-int(n>=h)-int(m>=h)
                if delta:
                    for x,sign in ((u-b,1),(u-a,-1),(v-b,-1),(v-a,1)):
                        if x<=cap:jumps.setdefault(x,Counter())[k]+=delta*sign
    return jumps

def align(free,peers,stops,budget,*,floor=.001,forbidden=None):
    """Lexicographically maximize full group overlap, then lower orders.
    stops marks the earliest time of each joint dwell on the no-wait clock.
    At least floor of the original hold remains to keep event order.
    forbidden contains intervals of total delay rejected by geometry.
    """
    if len(stops)==0 or stops[0]!=0 or not peers or not free or set(free)&set(peers):raise ValueError('Two disjoint groups and initial hold required')
    if not all(map(isfinite,stops)) or not isfinite(floor):raise ValueError("Nonfinite timing")
    if floor<0 or budget<len(stops)*floor or not isfinite(budget+floor):raise ValueError("Insufficient horizon")
    if any(b<=a for a,b in zip(stops,stops[1:])):raise ValueError("Nonmonotone stops")
    for intervals in (free,peers):
        for seq in intervals.values():
            if any(a<0 for a,b in seq) or any(u<b for (a,b),(u,v) in zip(seq,seq[1:])):
                raise ValueError('Per-robot processes must be ordered and disjoint')
    for idx,holes in (forbidden or {}).items():
        if idx not in range(len(stops)) or any(not isfinite(a+b) or a>=b for a,b in holes):
            raise ValueError('Expected indexed open forbidden intervals')
    windows=[[]for _ in stops]
    for a,b,n in active(free):
        i=bisect_right(stops,a+1.e-9)-1
        if i<0 or i+1<len(stops)and b>stops[i+1]+1.e-8:raise ValueError('Wait inside active process')
        windows[i].append((a,b,n))
    side=list(active(peers))
    levels=tuple(range(len(free)+len(peers),1,-1))
    cap=budget-len(stops)*floor
    breaks=[spectrum(row,side,levels,budget) for row in windows]
    # Subtract minimum cumulative waits. All stages can now share one grid.
    xs={0.,cap}
    for i,changes in enumerate(breaks):
        offset=(i+1)*floor
        xs.update(t-offset for t in changes if 0<t-offset<cap)
        for a,b in (forbidden or {}).get(i,[]):
            xs.update(x-offset for x in (a,b) if 0<x-offset<cap)
    xs=sorted(xs)
    import numpy as np
    prev=np.zeros((len(xs),len(levels)))
    valid=np.ones(len(xs),bool)
    pred=[]
    for i,changes in enumerate(breaks):
        offset=(i+1)*floor
        x=np.array(xs)+offset
        if changes:
            ts=sorted(changes)
            steps=np.array([[changes[t][k]for k in range(len(levels))]for t in ts])
            ids=np.searchsorted(ts,x,side='right')
            slope=np.vstack([np.zeros(len(levels)),steps.cumsum(axis=0)])
            bias=np.vstack([np.zeros(len(levels)),(steps*np.array(ts)[:,None]).cumsum(axis=0)])
            cost=slope[ids]*x[:,None]-bias[ids]
        else:cost=np.zeros_like(prev)
        if i:
            perm=np.lexsort(tuple(np.round(prev[:,k],8) for k in reversed(range(len(levels)))))
            # Prefix maximum implements the nondecreasing cumulative delay constraint.
            rank=np.empty(len(xs),int);rank[perm]=np.arange(len(xs));rank[~valid]=-1
            m=np.maximum.accumulate(rank);valid=m>=0;ids=perm[m]
            pred.append(ids);prev=prev[ids]
        for a,b in (forbidden or {}).get(i,[]):valid&=~((a<x)&(x<b))
        if not valid.any():return None
        prev=prev+cost
    best=max(np.flatnonzero(valid),key=lambda k:tuple(np.round(prev[k],8)))
    indexes=[best]
    for link in reversed(pred):indexes.append(link[indexes[-1]])
    return [float(xs[k]+(i+1)*floor)for i,k in enumerate(reversed(indexes))]

def propose(free,peers,stops,*,motion_end,deadline,min_dwell=.001,forbidden=None):
    """Align complete process intervals; do not change task ownership.

    All times are relative to the station clock. free uses the active
    group's local motion time with its joint holds removed. motion_end
    includes return. peers contains the fixed reservations on the station
    clock. A geometric witness may exclude an open interval of cumulative
    delay for the affected stage. No geometric feasibility is implied.
    """
    if len(stops)==0 or not 0<=motion_end<=deadline or not isfinite(deadline):
        raise ValueError("Invalid completion horizon")
    if (stops[-1]>motion_end or
        any(end>motion_end for rows in free.values() for _,end in rows)
        or any(end>deadline for rows in peers.values() for _,end in rows)):
        raise ValueError("Requested processing outside the clock horizon")
    shifts=align(free,peers,stops,deadline-motion_end,floor=min_dwell,forbidden=forbidden)
    if shifts is None:return None
    times={}
    for robot,rows in free.items():
        times[robot]=[]
        for a,b in rows:
            d=shifts[bisect_right(stops,a+1.e-9)-1]
            times[robot].append((a+d,b+d))
    runs=list(active({**times,**peers}))
    simultaneous={n:sum(b-a for a,b,k in runs if k>=n) for n in range(1,len(free)+len(peers)+1)}
    return dict(cumulative_delay_s=shifts,
        dwell_s=[b-a for a,b in zip([0.,*shifts[:-1]],shifts)],
        process_intervals=times,overlap_s=simultaneous,
        group_return_s=motion_end+shifts[-1],accepted=False,joint_verified=False)


def align_motion_group(windows, processing, group, *, forbidden=()):
    """Shift whole reserved motions together without extending the batch.

    windows maps each robot to (first movement, final arrival), with times
    relative to any common origin. processing maps the same IDs to ordered
    gun-on intervals. forbidden contains open intervals of *signed* shifts
    ruled out by inter-group geometry. All within-group offsets are fixed.
    The caller must recheck the proposed common clock.
    """
    moving = set(group)
    if (set(processing) != set(windows) or not moving or
            not moving < set(windows)):
        raise ValueError("Expected one nonempty proper group of the roster")
    for robot, (start, end) in windows.items():
        if (not isfinite(start) or not isfinite(end) or start > end or
                any(not start <= a < b <= end for a, b in processing[robot])):
            raise ValueError("Process outside the motion envelope")
    origin = min(a for a, b in windows.values())
    deadline = max(b for a, b in windows.values())
    left = min(windows[r][0] for r in moving)
    right = max(windows[r][1] for r in moving)
    free = {}
    peers = {}
    for r, rows in processing.items():
        if r in moving:
            free[r] = [(a-left, b-left) for a, b in rows]
        else:
            peers[r] = [(a-origin, b-origin) for a, b in rows]
    forbidden = tuple(forbidden)
    holes = [(a + (left-origin), b + (left-origin)) for a, b in forbidden]
    answer = propose(free, peers, [0.], motion_end=right-left,
                     deadline=deadline-origin, min_dwell=0., forbidden={0: holes})
    if answer is None:
        return None
    delta = answer["cumulative_delay_s"][0] - (left-origin)
    if not any(a < 0 < b for a, b in forbidden):
        runs = list(active(processing))
        original = {n: sum(b-a for a, b, k in runs if k >= n)
                    for n in range(1, len(windows)+1)}
        if all(abs(x - answer["overlap_s"][n]) <= 1e-9 for n, x in original.items()):
            delta = 0.
            answer["overlap_s"] = original
    shifts = {r: (delta if r in moving else 0.) for r in windows}
    return dict(shifts_s=shifts, overlap_s=answer["overlap_s"],
                finish_s=max(b + shifts[r] for r, (a, b) in windows.items()),
                accepted=False, joint_verified=False)


def refine_chain(start, tasks, end, transfers, *, rail_s_per_m=0.):
    """Reorder whole processes between fixed reservations on one arm.

    transfers[(u,v)] = (seconds, absolute rail travel in m) for motion
    available to this arm. Missing directed connections are forbidden.
    During repair, minimize missing edges first, then penalized air time.
    Failed repair returns None. A proposed sequence needs fleet verification.
    """
    seq = tuple(tasks)
    if len(set(seq)) != len(seq) or start in seq or end in seq:
        raise ValueError("Each movable task must occur once outside the anchors")
    if not isfinite(rail_s_per_m) or rail_s_per_m < 0:
        raise ValueError("Invalid travel penalty")
    cost = {}
    for edge, (seconds, distance) in transfers.items():
        if not isfinite(seconds + distance) or min(seconds, distance) < 0:
            raise ValueError("Invalid air transfer")
        cost[edge] = (0, seconds + distance * rail_s_per_m, distance, seconds)

    def score(path):
        missing = travel = total = time = 0
        prev = start
        for nxt in (*path, end):
            m, c, d, t = cost.get((prev, nxt), (1, 0., 0., 0.))
            missing += m
            total += c
            travel += d
            time += t
            prev = nxt
        return missing, round(total, 10), round(travel, 10), round(time, 10)

    def moves(path):
        n = len(path)
        for i in range(n):
            for j in range(i + 2, n + 1):
                yield path[:i] + path[i:j][::-1] + path[j:]
            for length in range(1, min(3, n - i) + 1):
                block = path[i:i + length]
                rest = path[:i] + path[i + length:]
                for j in range(len(rest) + 1):
                    if j != i:
                        yield rest[:j] + block + rest[j:]

    best = score(seq)
    while True:
        winner = seq
        for path in moves(seq):
            value = score(path)
            if value < best:
                winner, best = path, value
        if winner == seq:
            break
        seq = winner
    if best[0]:
        return None
    return dict(sequence=list(seq), air_s=best[3], rail_m=best[2],
                accepted=False, joint_verified=False)


def idle_excursions(axes, dispensing, tools, *, rail_index=0, minimum_m=0.):
    """Find exact closed subpaths of a gun-off transfer, largest travel first.

    The tool sequence must already describe physical geometry groups. A tool
    change across physical groups breaks the search. Replacing the intervening
    axes by the common endpoint leaves the clock and nozzle events untouched.
    Every such hold still requires a fresh peer and station clearance check.
    """
    if not isfinite(minimum_m) or minimum_m < 0 or rail_index < 0:
        raise ValueError("Invalid rail coordinate or minimum travel")
    if len(axes) != len(dispensing) or len(axes) != len(tools):
        raise ValueError("Axis, dispensing and tool traces must align")
    found = []
    positions = {}
    travel = 0.
    for j, row in enumerate(axes):
        key = tuple(row)
        if rail_index >= len(key) or not all(map(isfinite, key)):
            raise ValueError("Invalid axis state")
        if j and (dispensing[j - 1] or tools[j - 1] != tools[j]):
            positions.clear()
            travel = 0.
        elif j:
            travel += abs(row[rail_index] - axes[j - 1][rail_index])
        if key in positions:
            i, prior = positions[key]
            if travel - prior > minimum_m:
                found.append((i, j, float(travel - prior)))
        else:
            positions[key] = j, travel
    return sorted(found, key=lambda item: (-item[2], item[0], item[1]))


def reservation_ranges(robots, windows, processing):
    """Locate opposed-arm reservations on a prior shared clock.

    Each robot supplies its rail_region and vehicle_side. Intervals describe
    motion including holds, while processing lists (task, on_s, off_s). Bracket the overlap
    using the nearest processes, including any unfinished process. No template IDs or
    fixed fleet size are used. All other pairs still need clearance tests.
    """
    if set(windows) != set(robots) or set(processing) != set(robots):
        raise ValueError("Inconsistent fleet")
    result = []
    for robot, (a, b) in windows.items():
        if not isfinite(a+b) or b < a:
            raise ValueError("Invalid motion window")
        prev = a
        for task, u, v in processing[robot]:
            if not prev <= u < v <= b:
                raise ValueError("Process windows must be ordered inside motion")
            prev = v
    for index, first in enumerate(robots):
        for second in list(robots)[index+1:]:
            f, s = robots[first], robots[second]
            if (f["rail_region"] != s["rail_region"] or
                    f["vehicle_side"] == s["vehicle_side"]):
                continue
            pair = sorted((first, second), key=lambda r: windows[r][0])
            lo = max(windows[r][0] for r in pair)
            hi = min(windows[r][1] for r in pair)
            if lo >= hi:
                continue
            simultaneous = [(u, v) for u, v, n in active({
                r: [(a, b) for _, a, b in processing[r]] for r in pair}) if n == 2]
            if not simultaneous:
                continue
            anchors = {}
            for r in pair:
                seq = processing[r]
                # Include the preceding or following task when a boundary lies in air.
                left = next(i for i, (_, a, b) in enumerate(seq) if b > lo)
                right = max(i for i, (_, a, b) in enumerate(seq) if a < hi)
                if seq[left][1] > lo and left:
                    left -= 1
                if seq[right][2] < hi and right + 1 < len(seq):
                    right += 1
                anchors[r] = (seq[left][0], seq[right][0])
            result.append(dict(robots=pair, motion_s=(lo, hi), active_s=simultaneous,
                               anchors=anchors))
    return result

