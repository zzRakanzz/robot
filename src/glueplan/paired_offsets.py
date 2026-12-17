"""Propose paired shifts of continuous work between discretionary waits.

The overlap score is a time-grid estimate in seconds. An accepted candidate
requires original-time valve accounting and fleet geometry checks by the caller.
"""
from math import ceil, floor, isclose, isfinite

from .insertions import _check_clock
from .launch_alignment import overlap
from .reservation_blocks import _free_waits


def _glue(path):
    return [(e['start'], e['end']) for e in path['events'] if e['phase'] == 'glue']


def _slack(a, b):
    # Keep a positive wait so every original timestamp has a unique image.
    return max(0., b - a - .001)


def runs(path, cap):
    """Return (wait start, wait end, motion end, beads, lo, hi) per block.

    The first prefix through the first wait's start is immovable. Each
    subsequent offset is absolute relative to the input clock. Consecutive
    waits form one flexible interval, preserving all intermediate knots.
    """
    _check_clock(path)
    end = path['time_s'][-1]
    if not isfinite(cap) or cap < end:
        raise ValueError('Expected a horizon covering this path')
    waits = []
    for a, b in _free_waits(path):
        if waits and waits[-1][1] == a:
            a = waits.pop()[0]
        waits.append((a, b))
    # A terminal wait has no following movement. Keep its original duration.
    if waits and waits[-1][1] == end:
        waits.pop()
    strokes = iter(_glue(path))
    item = next(strokes, None)
    reserve = [max(0., b - a - .002) for a, b in waits]
    total = sum(reserve)
    result = []
    used = 0.
    for i, (a, b) in enumerate(waits):
        c = waits[i+1][0] if i+1 < len(waits) else end
        used += reserve[i]
        spans = []
        while item and item[1] <= c:
            if item[0] >= b:
                spans.append(item)
            item = next(strokes, None)
        result.append((a, b, c, spans, -used, (cap - end) + (total - used)))
    return result


def movable(paths):
    """Return arms with multiple independently timed portions, shortest duty first."""
    cap = max((p['time_s'][-1] for p in paths.values()), default=0.)
    return sorted((r for r, p in paths.items() if len(runs(p, cap)) >= 2),
                  key=lambda r: sum(b - a for a, b in _glue(paths[r])))


def _translate(path, blocks, offsets, cap):
    if len(blocks) != len(offsets):
        raise ValueError('One displacement per motion block required')
    previous = 0.
    for (a, b, *_), offset in zip(blocks, offsets):
        if not isfinite(offset) or previous - offset > _slack(a, b):
            raise ValueError('Insufficient discretionary wait')
        previous = offset
    if path['time_s'][-1] + previous > cap:
        raise ValueError('Shift exceeds the given cycle')
    if not any(offsets):
        return path

    # Apply one constant shift to each intact block. Interpolate the times
    # inside the waiting intervals only. The input joint arrays remain shared.
    clock = {}
    i, previous = 0, 0.
    for t in path['time_s']:
        while i < len(blocks) and t >= blocks[i][1]:
            previous = offsets[i]
            i += 1
        clock[t] = t + previous
        if i < len(blocks) and t > blocks[i][0]:
            a, b = blocks[i][:2]
            clock[t] += (offsets[i] - previous) * ((t - a) / (b - a))
    updated = dict(path, time_s=list(clock.values()),
                   events=[dict(e, start=clock[e['start']], end=clock[e['end']])
                           for e in path['events']])
    _check_clock(updated)
    return updated


def _pair(paths, arms):
    if len(arms) != 2 or arms[0] == arms[1] or any(r not in paths for r in arms):
        raise ValueError('Expected two distinct arms in this schedule')
    cap = max(p['time_s'][-1] for p in paths.values())
    return cap, {r: runs(paths[r], cap) for r in arms}


def shifts(paths, arms, cuts):
    """Materialize two offset sequences without changing any joint command."""
    cap, blocks = _pair(paths, arms)
    if len(cuts) != 2:
        raise ValueError('Expected two displacement sequences')
    proposal = dict(paths)
    for r, offsets in zip(arms, cuts):
        proposal[r] = _translate(paths[r], blocks[r], offsets, cap)
    return proposal


def _pack(spans, res):
    bits = 0
    for a, b in spans:
        i, j = round(a / res), round(b / res)
        bits |= ((1 << (j - i)) - 1) << i
    return bits


def _layers(blocks, fixed, step, res, scale):
    for a, b, _, spans, lo, hi in blocks:
        mask = _pack(spans, res)
        layer = {}
        for n in range(ceil(lo / step), floor(hi / step) + 1):
            shift = n * scale
            layer[n] = (mask << shift if shift >= 0 else mask >> -shift) & fixed
        yield layer


def _anchors(blocks, layers, step):
    """Shift one block or the entire movable suffix on the leading arm."""
    offsets = {(0,) * len(blocks)}
    for n in layers[0]:
        if n and all(n in layer for layer in layers):
            offsets.add((n,) * len(blocks))
    for i, layer in enumerate(layers):
        early = _slack(*blocks[i][:2])
        late = _slack(*blocks[i+1][:2]) if i+1 < len(blocks) else float('inf')
        for n in layer:
            if n and -early <= n * step <= late:
                offsets.add((0,) * i + (n,) + (0,) * (len(blocks) - i - 1))
    return sorted(offsets)


def _responses(mask, prefix, blocks, layers, step):
    """Prefix optimum for each terminal displacement in a precedence chain.

    For displacement n the previous displacement may be at most n plus
    the preceding wait's slack. Both domains are sorted, so the best
    feasible predecessor is maintained in one pass through each layer.
    """
    prior = [(0, (prefix & mask).bit_count(), 0, ())]
    for (a, b, *_), layer in zip(blocks, layers):
        slack = _slack(a, b)
        stage = []
        j, best, distance, parent = 0, -1, 0, ()
        for n, bits in layer.items():
            while j < len(prior) and (prior[j][0] - n) * step <= slack:
                _, score, cost, seq = prior[j]
                j += 1
                if score > best or (score == best and cost < distance):
                    best, distance, parent = score, cost, seq
            if best >= 0:
                stage.append((n, best + (mask & bits).bit_count(),
                              distance + abs(n), parent + (n,)))
        prior = stage
    return sorted(prior, key=lambda row: (-row[1], row[2]))


def opportunities(paths, arms, *, step=.25, res=.025, keep=8):
    """Return ranked ((offsets for arm A, offsets for arm B), overlap_s).

    Score both choices of leading arm. Grid coarsening bounds the number
    of bits per mask and the number of offset states on long schedules.
    No absolute pose, robot identity or task ID participates in scoring.
    """
    cap, blocks = _pair(paths, arms)
    if not (isfinite(step) and isfinite(res) and step > 0 and res > 0):
        raise ValueError('Expected positive finite time steps')
    scale = round(step / res)
    if scale < 1 or not isclose(scale * res, step, abs_tol=1.e-10):
        raise ValueError('Shift step must span an integer number of grid cells')
    if keep <= 0 or not all(blocks.values()):
        return []
    stride = max(1, ceil(cap / (65536 * res)))
    for seq in blocks.values():
        # Limit mask storage and also bound the number of offset tuples.
        count = len(seq)
        columns = min(1536 // count, 12288 // (count * count))
        if columns < 2:
            return []
        width = max(hi - lo for *_, lo, hi in seq)
        stride = max(stride, ceil(width / (step * (columns - 1))))
    step, res = step * stride, res * stride
    fixed = _pack([(0., cap)], res)
    for r, path in paths.items():
        if r not in arms:
            fixed &= _pack(_glue(path), res)
    if not fixed:
        return []

    baseline = overlap(paths)[0]
    prefix, layers = {}, {}
    for r in arms:
        spans = ((a, b) for a, b in _glue(paths[r]) if b <= blocks[r][0][0])
        prefix[r] = _pack(spans, res) & fixed
        layers[r] = list(_layers(blocks[r], fixed, step, res, scale))
    offered = {}
    for r, u in (arms, arms[::-1]):
        for xs in _anchors(blocks[r], layers[r], step):
            mask = prefix[r]
            for layer, n in zip(layers[r], xs):
                mask |= layer[n]
            if mask.bit_count() * res < baseline - 8 * res:
                continue
            used = set()
            for _, gain, _, ys in _responses(mask, prefix[u], blocks[u], layers[u], step):
                if gain * res < baseline - 6 * res or len(used) >= keep:
                    break
                # Retain options from different one-second delay neighborhoods.
                cell = tuple(round(n * step) for n in ys)
                if cell in used:
                    continue
                used.add(cell)
                slots = {r: tuple(n * step for n in xs), u: tuple(n * step for n in ys)}
                offered[tuple(slots[k] for k in arms)] = gain * res
    return sorted(offered.items(),
                  key=lambda z: (-z[1], sum(abs(x) for v in z[0] for x in v)))

