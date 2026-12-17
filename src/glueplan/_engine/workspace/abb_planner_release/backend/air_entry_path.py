"""Pure world-polyline math and exact bindings; no kinematics or feasibility oracle."""
from bisect import bisect_right
from hashlib import sha256
from heapq import merge
from math import ceil, dist, fsum, isfinite
from numbers import Real
import json

V1_POLICY = 'verified_anchor_closed_gun_point_continuation/v1'
V2_POLICY = 'verified_anchor_closed_gun_point_continuation/v2'
PATH_SCHEMA = 'current_world_air_entry_polyline/v1'


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(label + ': finite real number required')
    result = float(value)
    return 0.0 if result == 0 else result


def _point(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(label + ': three current-world coordinates required')
    return [_number(x, label) for x in value]


def prepare_air_entry_path(points_m, *, origin_point_m, target_point_m, spacing_m=.005):
    """Retain all decoded vertices, including duplicates, with exact current endpoints."""
    if not isinstance(points_m, (list, tuple)) or len(points_m) < 2:
        raise ValueError('air_entry_path requires at least two ordered world points')
    points = [_point(p, 'air_entry_path point') for p in points_m]
    origin, target = _point(origin_point_m, 'origin'), _point(target_point_m, 'target')
    if points[0] != origin or points[-1] != target:
        raise ValueError('air_entry_path endpoints must equal the actual origin and target exactly')
    spacing = _number(spacing_m, 'nominal spacing')
    if spacing <= 0:
        raise ValueError('nominal spacing must be positive')
    lengths = [dist(a, b) for a, b in zip(points, points[1:])]
    if not all(isfinite(x) for x in lengths):
        raise ValueError('air_entry_path segment length overflow')
    try:
        cumulative = [0.0] + [fsum(lengths[:i]) for i in range(1, len(points))]
    except OverflowError as error:
        raise ValueError('air_entry_path total length overflow') from error
    total = cumulative[-1]
    if not isfinite(total) or not isfinite(total / spacing):
        raise ValueError('air_entry_path nominal step count overflow')
    count = max(1, ceil(total / spacing))
    payload = dict(schema=PATH_SCHEMA, coordinate_frame='current_world_m', points_m=points)
    return dict(payload, sha256=sha256(canonical_bytes(payload)).hexdigest(),
                cumulative_length_m=cumulative, total_length_m=total,
                nominal_spacing_m=spacing, nominal_step_count=count,
                vertex_fractions=([x / total for x in cumulative] if total else [0.0, 1.0]),
                zero_length=total == 0)


def validate_air_entry_path(path, *, origin_point_m, target_point_m, spacing_m=.005):
    """Reject altered vertices, derived arc data or hash; do not silently repair saved work."""
    expected = prepare_air_entry_path(path['points_m'], origin_point_m=origin_point_m,
                                      target_point_m=target_point_m, spacing_m=spacing_m)
    if path != expected:
        raise ValueError('air_entry_path differs from its exact decoded points or canonical arc binding')
    return expected


def point_at_fraction(path, fraction):
    """Arc-length fraction, with exact endpoint returns and zero segments skipped."""
    fraction = _number(fraction, 'entry fraction')
    if not 0 <= fraction <= 1:
        raise ValueError('entry fraction must be within [0,1]')
    points = path['points_m']
    if fraction == 0 or path['zero_length']:
        return list(points[0])
    if fraction == 1:
        return list(points[-1])
    target = fraction * path['total_length_m']
    cumulative = path['cumulative_length_m']
    # Preserve a stored corner exactly when its own normalized fraction is requested.
    for index, vertex_fraction in enumerate(path['vertex_fractions']):
        if fraction == vertex_fraction:
            return list(points[index])
    left = min(bisect_right(cumulative, target) - 1, len(points) - 2)
    while left < len(points) - 2 and cumulative[left + 1] == cumulative[left]:
        left += 1
    span = cumulative[left + 1] - cumulative[left]
    if span <= 0:
        raise ValueError('air_entry_path has no representable segment at this fraction')
    alpha = (target - cumulative[left]) / span
    return [(1 - alpha) * a + alpha * b for a, b in zip(points[left], points[left + 1])]


def target_fractions(path, refinement_fractions=()):
    """Lazy sorted targets: uniform <=spacing arc steps plus every bend and refinement."""
    refinements = [_number(x, 'refinement fraction') for x in refinement_fractions]
    if any(not 0 < x < 1 for x in refinements):
        raise ValueError('refinement fractions must be strict interior values')
    count = path['nominal_step_count']
    uniform = (i / count for i in range(count + 1))
    corners = sorted(set(path['vertex_fractions']))
    previous = None
    for value in merge(uniform, corners, sorted(set(refinements))):
        if value != previous:
            yield value
            previous = value


def bind_air_entry_path(legacy_binding, path=None):
    """None preserves v1 bytes; an explicit path creates a distinct v2 execution binding."""
    binding = json.loads(json.dumps(legacy_binding, allow_nan=False))
    if path is None:
        return binding
    if binding.get('policy') != V1_POLICY:
        raise ValueError('Explicit v2 binding must start from the original v1 physical binding')
    validate_air_entry_path(path, origin_point_m=binding['origin_point_m'],
                            target_point_m=binding['target_point_m'], spacing_m=path['nominal_spacing_m'])
    binding.update(policy=V2_POLICY, step_count=path['nominal_step_count'],
                   air_entry_path=json.loads(json.dumps(path, allow_nan=False)))
    return binding


def entry_path_targets(work):
    """The exact ordered reference targets belonging to one saved entry."""
    if work['policy']==V1_POLICY:
        return sorted(set([i/work['step_count']for i in range(work['step_count']+1)]+work.get('refinement_fractions',[])))
    if work['policy']!=V2_POLICY:raise ValueError('Unknown entry path policy')
    path=work['air_entry_path']
    validate_air_entry_path(path,origin_point_m=work['origin_point_m'],
        target_point_m=work['target_point_m'],spacing_m=path['nominal_spacing_m'])
    if work['step_count']!=path['nominal_step_count']:raise ValueError('Entry step count differs from bound path')
    return list(target_fractions(path,work.get('refinement_fractions',())))
