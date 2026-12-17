"""Move contiguous process blocks within two neighbouring transfer margins."""
from math import isfinite
from .reservation_alignment import active


def block_moves(processes, slack, *, max_shift_s, min_gain_s=1e-6):
    """Enumerate improving timing proposals with fixed assignment and return.

    slack[r] contains len(processes[r])+1 compressible durations, including
    launch and final return. Internal gaps include only removable air time.
    Increase in time with every robot processing is the primary objective.
    Ties favour higher lower-order overlap and smaller displacements.
    """
    import numpy as np
    if (len(processes) < 2 or processes.keys() != slack.keys() or
            not isfinite(max_shift_s) or max_shift_s <= 0 or
            not isfinite(min_gain_s) or min_gain_s < 0):
        raise ValueError('Expected one transfer budget per robot and a positive search radius')
    n = len(processes)
    proposals = []
    for robot, rows in processes.items():
        gaps = slack[robot]
        if len(gaps) != len(rows) + 1 or any(v < 0 or not isfinite(v) for v in gaps):
            raise ValueError('Expected a finite nonnegative margin for each transfer')
        end = 0.
        for i, (a, b) in enumerate(rows):
            if not isfinite(a+b) or a >= b or a-end < gaps[i]-1e-9:
                raise ValueError('Process order or transfer margin inconsistent')
            end = b
    for robot, rows in processes.items():
        if not rows:
            continue
        gaps = slack[robot]
        peers = list(active({r: seq for r, seq in processes.items() if r != robot}))
        if not peers or not any(k == n-1 for _, _, k in peers):
            continue
        # For a fixed time shift the change at concurrency level h depends
        # only on where exactly h-1 of the other robots are dispensing.
        windows = [np.array([(a,b) for a,b,k in peers if k == h-1], dtype=float).reshape(-1,2)
                   for h in range(n,1,-1)]
        def integral(intervals):
            if not len(intervals):
                return lambda t: np.zeros_like(t)
            u,v = intervals.T
            prefix = np.r_[0., np.cumsum(v-u)]
            def measure(t):
                j = np.searchsorted(v,t)
                return prefix[j] + np.maximum(0.,t-np.r_[u,np.inf][j])
            return measure
        measures = [integral(interval) for interval in windows]
        # Overlap is piecewise linear, so endpoints suffice for its maxima.
        # Include lower-order breakpoints and both transfer bounds on plateaus.
        edge = np.unique(np.array([(u,v) for u,v,_ in peers]).ravel())
        a,b = np.array(rows).T
        shifts = np.unique(np.r_[0., np.minimum(gaps,max_shift_s), -np.minimum(gaps,max_shift_s),
                                (edge[:,None]-np.r_[a,b]).ravel()])
        shifts = shifts[np.abs(shifts) <= max_shift_s]
        base = np.searchsorted(shifts,0.)
        prefix = []
        for measure in measures:
            durations = measure(b[:,None]+shifts)-measure(a[:,None]+shifts)
            prefix.append(np.vstack([np.zeros(len(shifts)),
                                     np.cumsum(durations-durations[:,base,None],axis=0)]))
        for start in range(len(rows)):
            left = np.searchsorted(shifts,-gaps[start])
            for stop in range(start+1,len(rows)+1):
                right = np.searchsorted(shifts,gaps[stop],side='right')
                if right-left <= 1:
                    continue
                gain = prefix[0][stop,left:right]-prefix[0][start,left:right]
                if not len(gain) or np.max(gain) <= max(1e-10,min_gain_s):
                    continue
                ids = np.flatnonzero(gain >= np.max(gain)-1e-10)+left
                for p in prefix[1:]:
                    scores = p[stop,ids]-p[start,ids]
                    ids = ids[scores >= scores.max()-1e-10]
                winner = ids[np.argmin(np.abs(shifts[ids]))]
                delta = float(shifts[winner])
                change = tuple(float(p[stop,winner]-p[start,winner]) for p in prefix)
                proposals.append(dict(robot=robot, start=start, stop=stop, shift_s=delta,
                                      gain_s=change, joint_verified=False))
    proposals.sort(key=lambda move: (tuple(-round(x,9) for x in move['gain_s']),
                                     move['stop']-move['start'],abs(move['shift_s'])))
    return proposals

def retime_block(clock, fastest, processes, end, move):
    """Translate a whole range of dispensing runs, [start, stop).

    clock and fastest are local time arrays on the same sequence of poses.
    fastest is the speed-limited reference with zero dwell allowed. processes
    consists of inclusive on and off node indices. end includes the return.
    The spatial commands, switch indices and outer endpoints stay fixed.
    """
    import numpy as np
    row = np.asarray(clock, dtype=float)
    floor = np.asarray(fastest, dtype=float)
    i, j, shift = move['start'], move['stop'], move['shift_s']
    if (row.ndim != 1 or row.shape != floor.shape or not 0 <= i < j <= len(processes)
            or not 0 < end < len(row) or not np.isfinite(shift)):
        raise ValueError('Inconsistent block or time arrays')
    prev = 0
    for begin, finish in processes:
        if not prev <= begin < finish <= end:
            raise ValueError('Invalid processing node order')
        prev = finish
    a = processes[i-1][1] if i else 0
    b, u = processes[i][0], processes[j-1][1]
    v = processes[j][0] if j < len(processes) else end
    if not shift:
        return row.copy()
    if a == b or u == v:
        raise ValueError('A transfer is required on both sides')
    section = slice(a, v+1)
    if (not np.isfinite(row[section]).all() or not np.isfinite(floor[section]).all()
            or np.any(np.diff(row[section]) <= 0) or np.any(np.diff(floor[section]) < 0)):
        raise ValueError('Invalid transfer clock')
    result = row.copy()
    for lo, hi, delta in ((a, b, shift), (u, v, -shift)):
        span = row[hi]-row[lo]
        spare = span-(floor[hi]-floor[lo])
        if (spare+delta < -1e-10 or span+delta <= 0 or
                np.min(np.diff(row[lo:hi+1])-np.diff(floor[lo:hi+1])) < -1e-10):
            raise ValueError('Insufficient speed or waiting margin')
        if spare > 1e-5:
            part = ((row[lo:hi]-row[lo])-(floor[lo:hi]-floor[lo]))/spare
            part = np.maximum.accumulate(np.clip(part, 0., 1.))
        elif delta >= 0:
            part = (row[lo:hi]-row[lo])/span
        else:
            raise ValueError('Transfer has no usable margin')
        result[lo:hi] = row[lo:hi]+delta*part+(shift if lo == u else 0.)
    result[b:u] = row[b:u]+shift
    # Keep the endpoints fixed even for closely spaced switch events.
    for k in np.flatnonzero(np.diff(result[section]) <= 0)+a:
        while k < v-1 and result[k] >= result[k+1]:
            result[k+1] = np.nextafter(result[k],np.inf)
            k += 1
    if np.any(np.diff(result[section]) <= 0):
        raise ValueError('Insufficient representable time for transfer')
    return result

def refine_blocks(clocks, fastest, process_nodes, end_nodes, *, screen,
                  max_shift_s, max_rounds, reserve_s, min_gain_s=1e-6):
    """Find fixed-deadline timing proposals by moving process blocks.

    Each clock starts at node zero. fastest is a speed-limited local clock
    with removable holds collapsed. screen(trial, robot, start_s, end_s)
    must return a bool for the changed interval against the current peers.
    A final all-pair and speed review is required on the realized commands.
    """
    import numpy as np
    robots = clocks.keys()
    if (any(m.keys() != robots for m in (fastest, process_nodes, end_nodes))
            or not isfinite(reserve_s) or reserve_s < 0 or not callable(screen)
            or not isinstance(max_rounds,int) or max_rounds < 1):
        raise ValueError('Invalid clock set, screening function or budget')
    current = {r: np.asarray(clocks[r],dtype=float) for r in robots}
    reference = {r: np.asarray(fastest[r],dtype=float) for r in robots}
    gaps = {}
    for r in robots:
        row, ref = current[r], reference[r]
        end = end_nodes[r]
        if (row.ndim != 1 or row.shape != ref.shape or not 0 < end < len(row)
                or not np.isfinite(row).all() or not np.isfinite(ref).all()
                or row[0] != 0 or np.any(np.diff(row) <= 0) or np.any(np.diff(ref) < 0)):
            raise ValueError('Invalid motion reference')
        gaps[r] = []
        prev = 0
        for a,b in process_nodes[r]:
            if not prev <= a < b <= end:
                raise ValueError('Invalid processing node order')
            gaps[r].append((prev,a))
            prev = b
        gaps[r].append((prev,end))

    def intervals():
        return {r:[(float(current[r][a]),float(current[r][b])) for a,b in process_nodes[r]]
                for r in robots}

    applied, rejected = [], []
    for _ in range(max_rounds):
        slack = {}
        for robot in robots:
            row, ref = current[robot], reference[robot]
            slack[robot] = [max(0.,float(row[b]-row[a]-(ref[b]-ref[a]))-reserve_s)
                            for a,b in gaps[robot]]
        choices = block_moves(intervals(),slack,max_shift_s=max_shift_s,min_gain_s=min_gain_s)
        for move in choices:
            r = move['robot']
            a,b = gaps[r][move['start']]
            u,v = gaps[r][move['stop']]
            if a == b or u == v:
                continue
            start,stop = float(current[r][a]),float(current[r][v])
            row = retime_block(current[r],reference[r],process_nodes[r],end_nodes[r],move)
            trial = {**current,r:row}
            passed = screen(trial,r,start,stop)
            if not isinstance(passed,(bool,np.bool_)):
                raise TypeError('Expected an explicit screening verdict')
            if not passed:
                rejected.append(move)
                continue
            current = trial
            applied.append(move)
            break
        else:
            break
    spans = intervals()
    runs = list(active(spans))
    return dict(clocks=current, process_intervals=spans, applied=applied, rejected=rejected,
                overlap_s={k:sum(b-a for a,b,n in runs if n>=k) for k in range(1,len(robots)+1)},
                joint_verified=False,accepted=False)

