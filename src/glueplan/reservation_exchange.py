"""Move a whole dispensing interval into time released by holds on one arm.

A tape has (time, axes, tool, job). Each row describes the start of the
following interval; "" means closed. Geometry is checked by the caller.
"""
import numpy as np


def holds(tape):
    t, q, z, job = tape
    idle = (job[:-1] == "") & (z[:-1] == z[1:]) & np.all(q[:-1] == q[1:], axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, idle, False]))
    return [(int(i), int(j)) for i, j in zip(edges[::2], edges[1::2])]


def _join(pieces):
    joined = []
    end = None
    at = 0.
    for t, q, z, job in pieces:
        if end is not None and not np.array_equal(end, q[0]):
            raise ValueError("Discontinuous axis values")
        if np.any(np.diff(t) <= 0):
            raise ValueError("Time must increase")
        joined.append(((t[:-1]-t[0])+at, q[:-1], z[:-1], job[:-1]))
        at += float(t[-1]-t[0])
        end = q[-1]
    joined.append((np.array([at]), q[-1:], z[-1:], job[-1:]))
    return tuple(np.concatenate(block) for block in zip(*joined))


def retime_holds(tape, changes, *, step=.025):
    """Replace specified complete stationary intervals by new durations."""
    t, q, z, jobs = tape
    if not changes:
        return tape
    if not np.isfinite(step) or step <= 0 or not set(changes).issubset(holds(tape)):
        raise ValueError("Only stationary, closed, fixed-tool holds may change")
    pieces = []
    lo = 0
    for (i, j), duration in sorted(changes.items()):
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("Invalid hold duration")
        pieces.append(tuple(v[lo:i+1] for v in tape))
        if duration:
            n = max(1, int(np.ceil(duration/step)))
            pieces.append((np.linspace(0., duration, n+1),
                           *[np.repeat(v[i:i+1], n+1, axis=0) for v in tape[1:]]))
        lo = j
    pieces.append(tuple(v[lo:] for v in tape))
    return _join(pieces)


def relocate(tape, anchor, task, outbound, inbound, *, before):
    """Move one job using two dry connectors and an existing motion segment.

    Take time from nearby holds on the selected side of the anchor. Preserve
    command order within the task and close the valve over its old path.
    Return None if the required hold time is unavailable. The caller must
    check speed, static geometry and peer reservations before accepting.
    """
    t, q, z, jobs = tape
    if anchor == task or not anchor or not task:
        raise ValueError("Expected different named tasks")
    def extent(label):
        idx = np.flatnonzero(jobs == label)
        if not len(idx) or idx[-1] >= len(t)-1 or idx[-1]-idx[0]+1 != len(idx):
            raise ValueError("Require one complete contiguous process")
        return int(idx[0]), int(idx[-1]+1)
    cut = extent(anchor)[0 if before else 1]
    a, b = extent(task)
    for link in (outbound, inbound):
        if np.any(link[3] != ""):
            raise ValueError("Connector has an open valve")
    loop = _join([outbound, tuple(v[a:b+1] for v in tape), inbound])
    if not np.array_equal(loop[1][0], q[cut]) or not np.array_equal(loop[1][-1], q[cut]):
        raise ValueError("Connection does not return to the anchor")
    left = loop[0][-1]
    changes = {}
    for i, j in sorted(holds(tape), reverse=before):
        if (before and j > cut) or (not before and i < cut):
            continue
        duration = t[j]-t[i]
        use = min(left, duration)
        changes[i, j] = duration-use
        left -= use
        if left <= 1.e-12:
            break
    if left > 1.e-10:
        return None
    # Retiming takes place before closing the original interval, so no
    # stationary part of a process is incorrectly counted as a wait.
    shift = sum((int(np.ceil(v/.025)) if v else 0)-(j-i)
                for (i,j),v in changes.items() if j <= cut)
    moved = retime_holds(tape, changes)
    cut += shift
    moved[3][moved[3] == task] = ""
    return _join([tuple(v[:cut+1] for v in moved), loop,
                  tuple(v[cut:] for v in moved)])


def rank_exchanges(preceding, following, task_of, *, risk_weight_s):
    """Rank disjoint changes around the same synchronization interval.

    Each proposal uses tags (action handles), gain (added seconds of full
    overlap on its side), and risk (a relative temporal model score).
    task_of returns an atomic job identifier for each action. Gains add
    only for nonoverlapping windows with the anchor kept fixed.
    """
    if not np.isfinite(risk_weight_s) or risk_weight_s < 0:
        raise ValueError("Invalid time weight")
    ranked = []
    for left in preceding:
        for right in following:
            tags = [*left["tags"], *right["tags"]]
            if len({task_of(k) for k in tags}) != len(tags):
                continue
            if any(not np.isfinite(v["gain"]) or not 0 <= v["risk"] <= 1
                   for v in (left, right)):
                raise ValueError("Invalid overlap or network score")
            risk = max(left["risk"], right["risk"])
            gain = left["gain"] + right["gain"]
            ranked.append(dict(tags=tags, gain=gain, risk=risk))
    return sorted(ranked, key=lambda v: risk_weight_s*v["risk"]-v["gain"])


def release_waits(fleet, anchor_s, group, *, keep_s=.002):
    """Propose shortening waits around a shared operation, without changing speeds.

    Before the anchor, take only time when every member of group is
    waiting. The remaining arms use an equal amount of initial idle time.
    After the anchor, remove equal time from one internal hold per arm.
    The output still needs a common-clock clearance check.
    """
    selected = set(group)
    if (not selected or not selected.issubset(fleet)
            or not np.isfinite(anchor_s) or not np.isfinite(keep_s)
            or anchor_s <= 0 or keep_s < 0):
        raise ValueError("Invalid group, anchor or residual hold")
    stops = {k: [(i,j) for i,j in holds(v) if v[0][j]-v[0][i] > keep_s]
             for k,v in fleet.items()}
    shared = [(0.,anchor_s)]
    for k in fleet:
        if k not in selected:
            continue
        t = fleet[k][0]
        shared = [(max(a,t[i]),min(b,t[j]))
                  for a,b in shared for i,j in stops[k]
                  if t[i] > 0 and t[j] < anchor_s
                  and min(b,t[j])-max(a,t[i]) > keep_s]
    leading = {}
    trailing = {}
    for k, tape in fleet.items():
        t = tape[0]
        if k not in selected:
            leading[k] = next((t[j]-t[i]-keep_s for i,j in stops[k] if i==0),0.)
        trailing[k] = max(((t[j]-t[i]-keep_s,i,j) for i,j in stops[k]
                           if t[i]>anchor_s and j<len(t)-1),default=(0.,0,0))
    budget = min(leading.values(),default=np.inf)
    tail = min(v[0] for v in trailing.values())
    cuts = []
    for a,b in reversed(shared):
        take = min(b-a-keep_s,budget)
        if take > 0:
            cuts.append((a,b,take))
            budget -= take
    early = sum(v[2] for v in cuts)
    schedules = {}
    for k,tape in fleet.items():
        t = tape[0]
        changes = {}
        if k in selected:
            for a,b,take in cuts:
                i,j = next((i,j) for i,j in stops[k] if t[i]<=a and b<=t[j])
                changes[i,j] = max(0.,changes.get((i,j), t[j]-t[i])-take)
        elif early:
            i,j = stops[k][0]
            changes[i,j] = max(0., t[j]-t[i]-early)
        if tail:
            _,i,j = trailing[k]
            changes[i,j] = max(0.,t[j]-t[i]-tail)
        schedules[k] = retime_holds(tape, changes)
    return schedules, dict(early_s=float(early), late_s=float(tail), joint_verified=False)
