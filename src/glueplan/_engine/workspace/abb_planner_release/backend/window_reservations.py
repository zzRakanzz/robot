"""Audit declared exclusive window use across the complete station clock."""
from itertools import combinations
from math import isfinite


def conflicts(per_seam):
    entries = []
    for sid, row in per_seam.items():
        for window in row['window_reservations']:
            start, end = window['enter_s'], window['release_s']
            if not all(map(isfinite, (start, end))) or start < 0 or end < start:
                raise ValueError('Invalid window reservation')
            entries.append((sid, row['robot_id'], window['window'], start, end))
    result = []
    for a, b in combinations(entries, 2):
        if a[1] != b[1] and a[2] == b[2] and min(a[4], b[4]) > max(a[3], b[3]) + 1e-8:
            result.append(dict(window=a[2], seam_a=a[0], robot_a=a[1], seam_b=b[0], robot_b=b[1],
                               start_s=max(a[3], b[3]), end_s=min(a[4], b[4])))
    return result
