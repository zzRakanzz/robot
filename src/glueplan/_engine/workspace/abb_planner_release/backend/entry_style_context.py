"""Relative motion features of planner-generated anchors, never human poses."""
import numpy as np
from tool_direction_ranker import relative_move_descriptor, style_score


def curve_geometry(points_m, source_u):
    points = np.asarray(points_m, dtype=float)
    progress = np.asarray(source_u, dtype=float)
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    return dict(points=points, progress=progress, edges=edges,
                nonzero=np.flatnonzero(lengths > 0.), length_m=float(lengths.sum()))


def point_and_tangent(curve, u, *, left=False):
    points, progress = curve['points'], curve['progress']
    if not len(curve['nonzero']):
        return points[0], None
    index = int(np.clip(np.searchsorted(progress, u, side='left' if left else 'right') - 1,
                        0, len(points) - 2))
    if index not in curve['nonzero']:
        index = int(curve['nonzero'][np.argmin(np.abs(curve['nonzero'] - index))])
    fraction = (u - progress[index]) / (progress[index + 1] - progress[index])
    point = points[index] + fraction * curve['edges'][index]
    return point, curve['edges'][index]


def describe_anchor(curve, anchor_point_m, u, phase, prediction):
    """Anchor is its current outlet's 50 mm point, not the old outlet's point.

    Approach vector points from the off-glue anchor to the original curve;
    retreat vector points from the original curve to the off-glue anchor.
    For midpoint entry the next off-glue motion rewinds to source start, so its
    tangent is reversed. Glue processing itself retains the original order.
    """
    rewind = phase == 'approach' and u > curve['progress'][0]
    point, tangent = point_and_tangent(curve, u, left=rewind or phase == 'retreat')
    if tangent is None:
        return None
    delta = point - np.asarray(anchor_point_m)
    if np.linalg.norm(delta) <= .001:
        return None
    if phase == 'retreat':
        delta = -delta
    elif phase != 'approach':
        raise ValueError('Relative strategy phase must be approach or retreat')
    elif rewind:
        tangent = -tangent
    descriptor = relative_move_descriptor(delta, tangent, curve['length_m'])
    if descriptor is None:
        return None
    return dict(phase=phase, source_u=float(u), descriptor=descriptor,
                local_motion_direction=('closed_gun_rewind_to_source_start'
                    if rewind else 'original_process_direction'),
                prediction=prediction, style_score=float(style_score(prediction, descriptor)))
