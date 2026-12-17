"""Local air-motion repair. No task identifiers or previously solved poses."""
import math


def clearance_plane(reference, *, arm, distance_m, required_m, step=1e-4):
    """Linearize one limiting pair near an observed clearance boundary.

    Use uncapped distance. Penetrating or flat samples provide no direction.
    Perturbations remain within each registered rail or joint interval.
    """
    import numpy as np

    x = np.asarray(reference, float)
    limits = np.asarray(arm.axis_bounds, float)
    if (x.ndim != 1 or not x.size or limits.shape != (x.size, 2)
            or not np.isfinite(x).all() or not np.isfinite(limits).all()
            or (x < limits[:, 0]).any() or (x > limits[:, 1]).any()
            or not math.isfinite(required_m) or required_m < 0
            or not math.isfinite(step) or step <= 0):
        raise ValueError("Invalid reference, clearance or difference step")
    d = float(distance_m(x))
    if not math.isfinite(d) or d <= 0:
        return None
    gradient = np.zeros_like(x)
    for i, (lo, hi) in enumerate(limits):
        a, b = x.copy(), x.copy()
        a[i], b[i] = max(lo, x[i]-step), min(hi, x[i]+step)
        if b[i] > a[i]:
            gradient[i] = (distance_m(b) - distance_m(a)) / (b[i] - a[i])
    scale = float(np.linalg.norm(gradient))
    if not math.isfinite(scale) or scale < 1e-8:
        return None
    return (gradient / scale).tolist(), float((required_m - d + gradient @ x) / scale)


def project_air_pose(q, *, arm, normals, offsets, standoff_m, check_static):
    """Project a single air pose onto local clearance half-spaces A q >= b.

    The caller supplies a local model obtained from geometry near the contact.
    A candidate cannot replace a path until adjacent segments are checked.
    """
    import numpy as np
    from scipy.optimize import minimize

    x = np.asarray(q, float)
    bounds = np.asarray(arm.axis_bounds, float)
    A, b = np.asarray(normals, float), np.asarray(offsets, float)
    if (x.ndim != 1 or not x.size or bounds.shape != (x.size, 2)
            or b.ndim != 1 or not b.size or A.shape != (b.size, x.size)
            or not all(np.isfinite(t).all() for t in (x, bounds, A, b))
            or not math.isfinite(standoff_m) or standoff_m < 0
            or (x < bounds[:, 0]).any() or (x > bounds[:, 1]).any()):
        raise ValueError("Invalid pose, registration or local clearance model")
    origin, axis, _, _ = arm.point_and_jacobian(x)

    def cost(y):
        p, v, J, D = arm.point_and_jacobian(y)
        dv = v - axis
        dp = p - origin - standoff_m * dv
        dy = y - x
        value = dp @ dp + .003 * (dv @ dv) + .0001 * (dy @ dy)
        grad = dp @ (J - standoff_m * D) + .003 * (dv @ D) + .0001 * dy
        return 1e4 * value, 2e4 * grad

    y = x
    if (A @ x < b).any():
        result = minimize(cost, x, jac=True, method="SLSQP", bounds=bounds,
                          constraints=dict(type="ineq", fun=lambda v: A @ v - b, jac=lambda v: A),
                          tol=1e-11)
        if not result.success:
            return None
        y = result.x
    if (not np.isfinite(y).all() or (A @ y < b - 1e-9).any()
            or (y < bounds[:, 0]).any() or (y > bounds[:, 1]).any()):
        return None
    passed = check_static(y.tolist())
    if not isinstance(passed, (bool, np.bool_)):
        raise ValueError("Expected a Boolean geometric decision")
    return y.tolist() if passed else None
