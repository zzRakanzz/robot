"""Bounded approach to a prescribed gun orientation and virtual target."""
import numpy as np
from scipy.optimize import least_squares


def tool_pose_seed(arm, seed, point, rotation, *, iterations=55):
    target = np.asarray(point)
    R = np.asarray(rotation)
    tip = arm.physical_tip + arm.virtual_extension_m * arm.spray_axis
    lo, hi = np.asarray(arm.axis_bounds).T
    moving = hi > lo
    def full(z):
        q = lo.copy()
        q[moving] = z
        return q
    def residual(z):
        T = arm.tool(full(z))
        return np.r_[T[:3, 3] + T[:3, :3] @ tip - target, .25*(T[:3, :3]-R).ravel()]
    def derivative(z):
        q = full(z)
        chain = arm.transforms(q)
        axes = np.asarray([T[:3,:3] @ a for T, a in zip(chain[:-1],arm.axes,strict=True)])
        tool = (chain[-1] @ arm.mount)[:3,:3]
        angular = np.cross(axes[:,None,:],tool.T[None,:,:]).transpose(0,2,1)
        angular = np.column_stack([np.zeros(9),angular.reshape(len(axes),9).T])
        return np.vstack([arm.point_and_jacobian(q)[2], .25*angular])[:,moving]
    fit = least_squares(residual, np.clip(seed,lo,hi)[moving], jac=derivative,
                        bounds=(lo[moving],hi[moving]),max_nfev=iterations,gtol=1e-9)
    if np.linalg.norm(fit.fun) <= 5.e-5:
        return full(fit.x)
    return None
