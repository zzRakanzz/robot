"""Propose valve-closed approaches via interior points of current-run strokes."""
import numpy as np


def interior_bridges(path, process, *, limit=12):
    """Return seed proposals for recover_trip. No geometry approval is implied."""
    t = np.asarray(path['time_s'])
    q = np.asarray(path['q7'])
    line = np.asarray(process['q7'])
    air = np.zeros(len(t), dtype=bool)
    for event in path['events']:
        if event['phase'] in ('air', 'enter', 'exit'):
            air |= (t >= event['start']) & (t <= event['end'])
    weights = np.array([.7, 1., 1., 1., .6, .6, .35])
    opts = []
    for event in path['events']:
        if event['phase'] != 'glue':
            continue
        a, b = t.searchsorted([event['start'], event['end']])
        if b-a < 2:
            continue
        x = q[a:b+1] * weights
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        for j in np.unique(np.linspace(0, len(line)-1, 7, dtype=int)):
            dist = np.linalg.norm(x[1:-1]-line[j]*weights, axis=1)
            for i, travel in ((a, length), (b, length[-1]-length)):
                if not air[i]:
                    continue
                score = dist + .08*travel[1:-1]
                k = int(np.argmin(score))
                if dist[k] > 1.e-9:
                    opts.append((score[k], int(i), int(a+1+k), int(j)))
    seen = []
    for _, i, k, j in sorted(opts):
        if len(seen) >= limit:
            break
        if any(i == h and np.linalg.norm(q[k]-q[m]) + np.linalg.norm(line[j]-line[n]) < .09
               for h, m, n in seen):
            continue
        seen.append((i, k, j))
        step = 1 if i < k else -1
        yield dict(index=i, via=q[i+step:k+step:step].tolist(), u=process['source_u'][j])
