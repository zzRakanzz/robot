"""Explicit whole-bead execution ownership in registered vehicle coordinates.

Each mode only selects candidate owners, not IK or collision certificates. Original
RAPID points are read unchanged. Mixed-side beads remain indivisible and need
complete-route verification; no point is mirrored or reassigned separately.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + ': finite real number required')
    return float(value)


@dataclass(frozen=True)
class CrossSidePolicy:
    schema: str = 'vehicle_opposite_side_ownership/v1'
    mode: str = 'opposite_side_required'
    coordinate_frame: str = 'registered_vehicle_world_m'
    center_y_m: float = 0.0
    classification_band_m: float = 0.001
    mixed_curve_policy: str = 'indivisible_full_route_verification'

    def __post_init__(self):
        if (self.schema != 'vehicle_opposite_side_ownership/v1'
                or self.mode not in ('opposite_side_required', 'geometry_feasible')
                or self.coordinate_frame != 'registered_vehicle_world_m'
                or self.mixed_curve_policy != 'indivisible_full_route_verification'):
            raise ValueError('Unsupported opposite-side policy')
        number(self.center_y_m, 'center_y_m')
        if number(self.classification_band_m, 'classification_band_m') < 0:
            raise ValueError('Negative classification band')

    def to_dict(self):
        data = asdict(self)
        data['constraint_id'] = digest(data)
        return data


def resolve_policy(settings=None):
    if isinstance(settings, CrossSidePolicy):
        return settings
    if settings is None:
        return CrossSidePolicy()
    if not isinstance(settings, dict):
        raise ValueError('Explicit opposite-side settings required')
    values = dict(settings)
    signature = values.pop('constraint_id', None)
    policy = CrossSidePolicy(**values)
    if signature is not None and signature != policy.to_dict()['constraint_id']:
        raise ValueError('Opposite-side constraint identity changed')
    return policy


def classify_curve(points_m, settings=None):
    policy = resolve_policy(settings)
    if not isinstance(points_m, (list, tuple)) or not points_m:
        raise ValueError('Complete original ordered bead points required')
    points = []
    for point in points_m:
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            raise ValueError('Each bead point must contain x/y/z in metres')
        points.append([number(v, 'bead coordinate') for v in point])
    ys = [p[1] - policy.center_y_m for p in points]
    positive = max(ys) > policy.classification_band_m
    negative = min(ys) < -policy.classification_band_m
    side = ('crosses_center' if positive and negative else
            'positive_y' if positive else 'negative_y' if negative else 'center_band')
    return dict(target_side=side, target_y_min_m=min(p[1] for p in points),
                target_y_max_m=max(p[1] for p in points),
                reference_points_sha256=digest(points), point_count=len(points),
                constraint_id=policy.to_dict()['constraint_id'],
                mixed_curve=side in ('crosses_center', 'center_band'),
                point_order_preserved=True, curve_mirrored=False)


def robot_side(base_world_xyz_m, settings=None):
    policy = resolve_policy(settings)
    if not isinstance(base_world_xyz_m, (list, tuple)) or len(base_world_xyz_m) != 3:
        raise ValueError('Registered robot base xyz required')
    point = [number(v, 'base coordinate') for v in base_world_xyz_m]
    offset = point[1] - policy.center_y_m
    if abs(offset) <= policy.classification_band_m:
        if policy.mode == 'geometry_feasible':
            return 'center_band'
        raise ValueError('Robot base side is ambiguous at vehicle center plane')
    return 'positive_y' if offset > 0 else 'negative_y'


def evaluate_owner(points_m, robot_id, base_world_xyz_m, settings=None):
    policy = resolve_policy(settings)
    if not isinstance(robot_id, str) or not robot_id:
        raise ValueError('Explicit physical robot id required')
    curve = classify_curve(points_m, policy)
    side = robot_side(base_world_xyz_m, policy)
    opposite = not curve['mixed_curve'] and side in ('positive_y', 'negative_y') and curve['target_side'] != side
    allowed = policy.mode == 'geometry_feasible' or curve['mixed_curve'] or opposite
    return dict(**curve, robot_id=robot_id, robot_side=side,
                allowed=allowed, is_cross_side=opposite,
                reason=('GEOMETRY_FEASIBILITY_REQUIRED' if policy.mode == 'geometry_feasible' else
                        'MIXED_CURVE_REQUIRES_COMPLETE_ROUTE' if curve['mixed_curve'] else
                        'OPPOSITE_SIDE_REQUIRED' if opposite else 'SAME_SIDE_FORBIDDEN'),
                geometric_reachability_verified=False,
                complete_route_verification_required=True, same_side_fallback=False)


def filter_options(points_m, options, bases_by_robot, settings=None):
    policy = resolve_policy(settings)
    accepted, rejected = [], []
    for option in options:
        rid = option['robot_id']
        if rid not in bases_by_robot:
            raise ValueError('Unregistered robot: ' + str(rid))
        check = evaluate_owner(points_m, rid, bases_by_robot[rid], policy)
        row = dict(option, cross_side_constraint=check)
        (accepted if check['allowed'] else rejected).append(row)
    return accepted, rejected


def validate_assignments(assignments, points_by_task, bases_by_robot, settings=None):
    policy = resolve_policy(settings)
    records, seen = [], set()
    for row in assignments:
        sid, rid = row['seam_id'], row['robot_id']
        if sid in seen:
            raise ValueError('Continuous bead assigned more than once: ' + sid)
        seen.add(sid)
        check = evaluate_owner(points_by_task[sid], rid, bases_by_robot[rid], policy)
        records.append(dict(seam_id=sid, **check))
        if not check['allowed']:
            raise ValueError('SAME_SIDE_FORBIDDEN: ' + sid + ' -> ' + rid)
    return dict(schema='opposite_side_assignment_check/v1', passed=True,
                constraint=policy.to_dict(), assignments=records,
                geometric_reachability_verified=False)
