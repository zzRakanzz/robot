"""Observe crossings of bounded aperture planes; this is not a collision certificate."""
import numpy as np


def frame(portal):
    centre = np.asarray(portal['centre_m'], dtype=float)
    inward = np.asarray(portal['normal_inward_xyz'], dtype=float)
    if centre.shape != (3,) or inward.shape != (3,) or not np.isfinite([centre, inward]).all():
        raise ValueError('Portal centre and inward normal must be finite 3-vectors')
    if np.linalg.norm(inward) < 1e-10:
        raise ValueError('A portal needs a nonzero inward normal')
    inward = inward / np.linalg.norm(inward)
    if 'u_axis_xyz' in portal:
        u = np.asarray(portal['u_axis_xyz'], dtype=float)
        v = np.asarray(portal['v_axis_xyz'], dtype=float)
        bounds = np.asarray([portal['u_bounds_m'], portal['v_bounds_m']], dtype=float)
    else:
        # Preserve the four surveyed side-window rectangles. Never apply their
        # X/Z extents to a new axial or slanted aperture by name alone.
        name = portal['portal_id']
        if abs(abs(inward[1])-1.) > 1e-8 or name not in {
                'front_negative_y', 'front_positive_y', 'rear_negative_y', 'rear_positive_y'}:
            raise ValueError('New portals require explicit in-plane axes and bounds')
        u, v = np.array([1., 0., 0.]), np.array([0., 0., 1.])
        xlo, xhi = (.50, 1.40) if name.startswith('front') else (1.53, 2.51)
        bounds = np.array([[xlo-centre[0], xhi-centre[0]], [.68-centre[2], 1.17-centre[2]]])
    if u.shape != (3,) or v.shape != (3,) or bounds.shape != (2, 2) or not np.isfinite([u, v]).all() or not np.isfinite(bounds).all():
        raise ValueError('Invalid bounded aperture frame')
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-10:
        raise ValueError('Degenerate aperture axis')
    u, v = u/np.linalg.norm(u), v/np.linalg.norm(v)
    if max(abs(u @ v), abs(u @ inward), abs(v @ inward)) > 1e-6 or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('Aperture axes must be orthogonal with ordered bounds')
    return centre, inward, u, v, bounds


def passages(points, portals):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Aperture observations require finite Nx3 positions')
    hits = []
    seen = set()
    for portal in portals:
        name = portal['portal_id']
        if name in seen:
            raise ValueError('Duplicate portal identifier')
        seen.add(name)
        centre, inward, u, v, bounds = frame(portal)
        signed = (points-centre) @ inward
        crossings = ((signed[:-1] <= 0.) & (signed[1:] > 0.)) | ((signed[:-1] > 0.) & (signed[1:] <= 0.))
        for i in np.flatnonzero(crossings):
            fraction = signed[i] / (signed[i]-signed[i+1])
            xyz = points[i] + fraction*(points[i+1]-points[i])
            local = np.array([(xyz-centre) @ u, (xyz-centre) @ v])
            if np.any(local < bounds[:, 0]-1e-10) or np.any(local > bounds[:, 1]+1e-10):
                continue
            hits.append(dict(window=name, edge=int(i), fraction=float(fraction), point_m=xyz.tolist(),
                             direction='enter' if signed[i] <= 0. else 'exit'))
    return sorted(hits, key=lambda item: (item['edge'], item['fraction']))
