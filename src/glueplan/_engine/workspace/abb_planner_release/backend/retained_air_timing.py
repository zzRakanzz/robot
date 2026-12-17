"""Qualify an existing linear q7 segment's duration; never change its timing.

The bound assumes the current Arm's rigid serial chain and constant rail axis.
Floating-point guards below are not formal IEEE interval arithmetic.
"""
import math
import numpy as np
from shared_route_common_time import fingerprint

NUMERICAL_MARGIN_M_S = 1e-8


def qualify_retained_air_segment(arm, first_q7, last_q7, duration_s, *,
        robot_id, tool_symbol, rail_speed_m_s, joint_speed_limits_rad_s,
        air_tcp_speed_limit_m_s, budget_available):
    """Return certified/exceeded/pending, or a separate axis-limit failure.

    Every evaluation uses the full segment delta/duration. Only the progress
    interval is bisected. The caller owns the existing finite budget.
    """
    qa, qb = np.asarray(first_q7, float), np.asarray(last_q7, float)
    joint_count=int(arm.joint_count);axis_count=joint_count+1
    extension=float(arm.virtual_extension_m)
    dt, rail, air = map(float, (duration_s, rail_speed_m_s, air_tcp_speed_limit_m_s))
    joint = np.asarray(joint_speed_limits_rad_s, float)
    if (joint_count<1 or qa.shape != (axis_count,) or qb.shape != (axis_count,) or joint.shape != (joint_count,)
            or not np.isfinite(np.r_[qa, qb, joint, dt, rail, air]).all()
            or min(dt, rail, air) <= 0. or np.any(joint <= 0.)or not math.isfinite(extension)or extension<0.):
        raise ValueError('Finite model-sized endpoints, registered extension, positive duration and speeds required')
    if not robot_id or not tool_symbol or not callable(budget_available):
        raise ValueError('Concrete robot/tool and the existing budget callback are required')
    shapes = dict(base_zero=(4, 4), pivots=(joint_count, 3), axes=(joint_count, 3), mount=(4, 4),
                  physical_tip=(3,), spray_axis=(3,), limits_rad=(joint_count, 2))
    parameters = {k: np.asarray(getattr(arm, k), float) for k in shapes}
    if any(v.shape != shapes[k] or not np.isfinite(v).all() for k, v in parameters.items()):
        raise ValueError('Current Arm parameters are incomplete or nonfinite')
    R = parameters['base_zero'][:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), rtol=0., atol=1e-10):
        raise ValueError('The current rigid base rotation is required')
    rail_sign = float(arm.rail_sign)
    bounds = np.vstack((np.asarray(arm.rail_bounds, float), parameters['limits_rad']))
    if (bounds.shape != (axis_count, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] > bounds[:, 1]) or rail_sign not in (-1., 1.)):
        raise ValueError('Current independent axis bounds and world-X rail sign required')
    delta = qb - qa
    speed = np.abs(delta) / dt
    caps = np.r_[rail, joint]
    if not np.isfinite(speed).all():
        raise ValueError('Original duration cannot represent finite axis velocities')
    axis_ok = bool(np.all(qa >= bounds[:, 0]) and np.all(qa <= bounds[:, 1])
                   and np.all(qb >= bounds[:, 0]) and np.all(qb <= bounds[:, 1]))
    axis_speed_ok = bool(np.all(speed <= caps))
    pivots, axes, mount = (parameters[k] for k in ('pivots', 'axes', 'mount'))
    norms = np.linalg.norm(axes, axis=1)
    if np.any(norms <= 0.):
        raise ValueError('Nonzero current revolute-axis vectors are required')
    terminal = mount[:3, :3] @ (parameters['physical_tip'] + extension * parameters['spray_axis']) + mount[:3, 3]
    ell = np.r_[np.linalg.norm(np.diff(pivots, axis=0), axis=1), np.linalg.norm(terminal - pivots[-1])]
    omega = np.cumsum(np.abs(delta[1:]) * norms)
    K = math.nextafter(math.fsum(float(l * w * w) for l, w in zip(ell, omega)), math.inf)
    if not math.isfinite(K):
        raise ValueError('Nonfinite TCP second-derivative bound')
    binding = dict(method='retained_linear_q7_midpoint_speed_bound/v1', robot_id=robot_id,
        tool_symbol=tool_symbol, arm_parameters={k: v.tolist() for k, v in parameters.items()},
        rail_sign=rail_sign, rail_bounds_m=list(arm.rail_bounds), virtual_extension_m=extension,
        first_q7=qa.tolist(), last_q7=qb.tolist(), original_duration_s=dt,
        rail_speed_m_s=rail, joint_speed_limits_rad_s=joint.tolist(), air_tcp_speed_limit_m_s=air,
        numerical_margin_m_s=NUMERICAL_MARGIN_M_S)
    intervals, leaves, pending = [], [], [(0., 1.)]
    root_upper = None

    def result(status, reason):
        upper = max(leaves) if status == 'certified' else root_upper
        record = dict(status=status, certified=status == 'certified', reason=reason,
            binding=binding, binding_sha256=fingerprint(binding), K=K,
            K_parameter='norm(d2TCP/ds2), s in [0,1]', ell_m=ell.tolist(), cumulative_angle_bounds=omega.tolist(),
            axis_bounds_satisfied=axis_ok, axis_speed_satisfied=axis_speed_ok,
            actual_axis_speeds=speed.tolist(), maximum_axis_speed_ratio=float(np.max(speed / caps)),
            evaluation_count=len(intervals), intervals=intervals, pending_intervals=[list(x) for x in pending],
            max_speed_upper_m_s=upper, max_speed_upper_scope='certified_leaf_partition' if status == 'certified' else 'initial_full_interval_bound_if_evaluated',
            input_duration_unchanged=True, changed_motion=False, geometry_queries=0,
            numerical_protection='analytic rigid-model bound plus float margin; not formal interval arithmetic')
        record['certificate_id'] = fingerprint(record)
        return record

    if not axis_ok:
        return result('axis_bounds_failed', 'a source endpoint exceeds current independent axis bounds')
    if not axis_speed_ok:
        return result('axis_speed_failed', 'original linear-segment axis velocity exceeds its current limit')
    while pending:
        if not budget_available():
            return result('pending', 'existing budget exhausted; no original timing qualification inferred')
        left, right = pending.pop()
        midpoint = (left + right) / 2.
        if midpoint == left or midpoint == right:
            pending.append((left, right))
            return result('pending', 'floating-point interval resolution exhausted')
        q = qa + delta * midpoint
        point = np.asarray(arm.process_point(q)[0], float)
        chain = arm.transforms(q)
        J = np.empty((3, axis_count)); J[:, 0] = [rail_sign, 0., 0.]
        for j in range(joint_count):
            H = chain[j]
            world_axis = H[:3, :3] @ axes[j]
            world_pivot = H[:3, :3] @ pivots[j] + H[:3, 3]
            J[:, j + 1] = np.cross(world_axis, point - world_pivot)
        midpoint_speed = float(np.linalg.norm(J @ delta / dt))
        if not math.isfinite(midpoint_speed):
            raise ValueError('Current Arm returned a nonfinite midpoint velocity')
        upper = math.nextafter(midpoint_speed + K * (right - left) / (2. * dt) + NUMERICAL_MARGIN_M_S, math.inf)
        lower = max(0., math.nextafter(midpoint_speed - NUMERICAL_MARGIN_M_S, -math.inf))
        if root_upper is None:
            root_upper = upper
        row = dict(left=left, right=right, midpoint=midpoint, midpoint_speed_m_s=midpoint_speed,
                   midpoint_lower_m_s=lower, speed_upper_m_s=upper)
        intervals.append(row)
        if lower > air:
            row['decision'] = 'midpoint_exceeded'
            return result('exceeded', 'actual midpoint speed lower bound exceeds the current TCP limit')
        if upper <= air:
            row['decision'] = 'certified_leaf'; leaves.append(upper)
        else:
            row['decision'] = 'subdivide'
            pending.extend(((midpoint, right), (left, midpoint)))
    return result('certified', 'all leaf intervals cover [0,1] and satisfy the unchanged TCP speed limit')
