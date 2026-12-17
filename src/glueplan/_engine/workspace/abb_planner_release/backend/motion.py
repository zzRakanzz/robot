"""Seven-axis, sampled geometric planning for the closed ABB source station."""

from functools import lru_cache

from geometry import StationGeometry, _bvh, _read_obj, fcl
from kinematics import ROOT, load_arm, np, Rotation, least_squares
from planning import connect, densify, edge_samples, stamp
from schedule_station import line_gap
from search_modes import directions, load, seed_set, window_crossing


class GeometryBudgetExceeded(RuntimeError):
    """A bounded search may be repeated with more rail seeds and evaluations."""


def point_and_jacobian(arm, q):
    return arm.point_and_jacobian(q)


def solve_axis(arm, target, axis, seed, *, rail_window=None):
    """Solve the model's ordered axes with a local rail trust interval."""
    lo, hi = arm.axis_bounds.T
    if rail_window:
        lo[0] = max(lo[0], seed[0] - rail_window)
        hi[0] = min(hi[0], seed[0] + rail_window)
    guess = np.clip(seed, lo + 1e-8, hi - 1e-8)
    penalty = np.r_[.006, np.full(arm.joint_count, .00015)]
    axis = np.asarray(axis, float) / np.linalg.norm(axis)

    @lru_cache(maxsize=2)
    def evaluated(q):
        return point_and_jacobian(arm, np.array(q))

    def residual(q):
        p, a, _, _ = evaluated(tuple(q))
        return np.r_[p - target, .18 * (a - axis), penalty * (q - guess)]

    def jac(q):
        _, _, linear, angular = evaluated(tuple(q))
        return np.vstack((linear, .18 * angular, np.diag(penalty)))

    result = least_squares(residual, guess, jac=jac, bounds=(lo, hi), max_nfev=48,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    p, a, _, _ = evaluated(tuple(result.x))
    if np.linalg.norm(p - target) <= .001 and a @ axis >= np.cos(np.deg2rad(2.)):
        return result.x
    return None


def process_targets(segment, hypothesis):
    nodes = segment['nodes']
    points = np.asarray([n['xyz_m'] for n in nodes])
    if hypothesis not in ('rapid_tool_z', 'negative_rapid_tool_z'):
        path = densify(points, step=.010)
        return path, np.repeat([dict(directions(segment))[hypothesis]], len(path), axis=0)
    from scipy.spatial.transform import Slerp

    # A stationary node can still specify a new orientation and must be retained.
    result = []
    for first, last in zip(nodes, nodes[1:]):
        p, q = np.array([first['xyz_m'], last['xyz_m']])
        quats = np.array([first['orientation_wxyz'], last['orientation_wxyz']])[:, [1, 2, 3, 0]]
        rotations = Rotation.from_quat(quats)
        count = max(1, int(np.ceil(np.linalg.norm(q - p) / .010)),
                    int(np.ceil((rotations[0].inv() * rotations[1]).magnitude() / .025)))
        factors = np.linspace(0., 1., count + 1)
        axes = Slerp([0., 1.], rotations)(factors).apply([0., 0., 1.])
        if hypothesis == 'negative_rapid_tool_z':
            axes = -axes
        result.extend(zip(np.linspace(p, q, count + 1)[bool(result):], axes[bool(result):]))
    xyz, axis = zip(*result)
    return np.asarray(xyz), np.asarray(axis)


class MotionPlanner:
    def __init__(self):
        self.source = load('source/source_station.json')
        self.cfg = load('station_config.json')
        self.portals = load('source/window_portals.json')['portals']
        self.parks = load('station/park_config.json')
        self.parks = self.parks.get('robots', self.parks)
        self.geometry = StationGeometry.load()
        self.parked = {r: self.geometry.pose(load_arm(r), p['q']) for r, p in self.parks.items()}
        overlay = ROOT.parent / self.source['assets']['glue_overlay']['path']
        self.overlay = fcl.CollisionObject(_bvh(*_read_obj(overlay)))
        self.sphere = fcl.Sphere(1e-5)
        self.distance_request = fcl.DistanceRequest()

    def strip_gap(self, point):
        obj = fcl.CollisionObject(self.sphere, fcl.Transform(point))
        distance = fcl.distance(self.overlay, obj, self.distance_request, fcl.DistanceResult())
        return max(0., distance + 1e-5)

    def make_mode(self, segment, robot_id, *, depth=0, window_only=False, progress=lambda _: None):
        history = {'ik_count': 0, 'process_candidates': 0, 'geometry_samples': 0}
        try:
            return self._search_mode(segment, robot_id, depth, window_only, history, progress)
        except GeometryBudgetExceeded:
            return None, {**history, 'reason': 'NO_FULL_ROUTE_WITHIN_SEARCH_BUDGET', 'geometry_budget_exhausted': True}

    def _search_mode(self, segment, robot_id, depth, window_only, history, progress):
        seam_id = segment['segment_id']
        points = densify([n['xyz_m'] for n in segment['nodes']], step=.010)
        supplementary = segment.get('supplementary', False)
        gap = (lambda p: line_gap(p, points)) if supplementary else self.strip_gap
        fit = max(map(gap, points))
        if fit > .003:
            return None, {'reason': 'SOURCE_SURFACE_ALIGNMENT_NOT_VERIFIED', 'maximum_source_overlay_gap_m': fit}
        tool = segment['nodes'][0]['tool_symbol']
        arm = load_arm(robot_id, tool)
        park = np.asarray(self.parks[robot_id]['q'])
        other_parks = [p for r, p in self.parked.items() if r != robot_id]
        bounds = np.vstack((arm.rail_bounds, arm.limits_rad))
        threshold = self.cfg['warning_clearance_m']
        delta = .001
        history['maximum_source_overlay_gap_m'] = fit
        sample_budget = (1800, 3600, 7200)[depth]

        @lru_cache(maxsize=18000)
        def clearance(key):
            if history['geometry_samples'] >= sample_budget:
                raise GeometryBudgetExceeded
            pose = self.geometry.pose(arm, key)
            external = self.geometry.clearance(pose, parked=other_parks, self_check=False).distance_m
            own = self.geometry.self_clearance(pose, cap_m=.002).distance_m if external >= threshold else 0.
            history['geometry_samples'] += 1
            if history['geometry_samples'] % 250 == 0:
                progress(history['geometry_samples'])
            return external, own

        def safe(q):
            external, own = clearance(tuple(q))
            return external >= threshold + .002 and own >= .001

        if not safe(park):
            return None, {**history, 'reason': 'TOOL_PARK_NOT_VERIFIED'}

        # For ordinary source tasks, test direct access to the external underbody or body.
        # An explicit portal is mandatory for internal window validation lines.
        portal_required = window_only or bool(segment.get('portal_id'))
        portals = sorted(self.portals, key=lambda p: np.linalg.norm(points.mean(axis=0) - p['inside_point_m']))
        if segment.get('portal_id'):
            portals = [p for p in portals if p['portal_id'] == segment['portal_id']]
        else:
            portals = [p for p in portals if p['centre_m'][1] * arm.base_zero[1, 3] > 0]
        portal = portals[min(depth, len(portals) - 1)]
        centre = np.asarray(portal['centre_m'])
        inward = np.asarray(portal['normal_inward_xyz'])
        align_x = centre[0] if portal_required else float(points[:, 0].mean())
        align_e1 = (align_x - arm.base_zero[0, 3]) / arm.rail_sign
        raw_e1 = segment['nodes'][0].get('e1_m', align_e1)
        lo, hi = arm.rail_bounds
        order = [raw_e1, align_e1, align_e1 + .35, align_e1 - .35, (lo + hi) / 2]
        if depth:
            order.extend(np.linspace(lo, hi, 7 + 2 * depth))
        rail_seeds = list(dict.fromkeys(round(float(np.clip(x, lo, hi)), 6) for x in order))
        joint_seeds = [park[1:], *seed_set(4 if not depth else 10)]

        def transport(start, end, seed):
            if all(safe(p) for p in edge_samples(start, end)):
                return [start, end]
            # The park-angle rail translation is a fast candidate. The second search
            # admits simultaneous rail and arm motion in the whole 7-D domain.
            if np.array_equal(start, park) or np.array_equal(end, park):
                endpoint = end if np.array_equal(start, park) else start
                shifted = np.r_[endpoint[0], park[1:]]
                rail = connect(park, shifted, safe, bounds, attempts=0)
                articulated = connect(shifted, endpoint, safe, bounds, seed=seed,
                                      attempts=25 + depth * 30, fixed_rail=True) if rail else None
                if articulated:
                    candidate = rail + articulated[1:]
                    return candidate if np.array_equal(start, park) else candidate[::-1]
            return connect(start, end, safe, bounds, seed=seed, attempts=50 + depth * 100)

        def via_window(process, axis):
            # E1 remains a decision variable at both sides of the window, along
            # the passage, and between the passage and the process trajectory.
            e1 = float(np.clip((centre[0] - arm.base_zero[0, 3]) / arm.rail_sign, lo, hi))
            for d in (axis, inward, .75 * inward + [0., 0., -.65], .75 * inward + [0., 0., .65]):
                for e in dict.fromkeys((process[0][0], e1)):
                    for seed in (process[0][1:], *joint_seeds[:3]):
                        q_out = solve_axis(arm, centre - .20 * inward, d, np.r_[e, seed])
                        if q_out is None or not safe(q_out):
                            continue
                        q_in = solve_axis(arm, centre + .15 * inward, d, q_out)
                        if q_in is None or not safe(q_in):
                            continue
                        transit = transport(q_out, q_in, 47)
                        crossing = window_crossing(arm, transit, portal) if transit else None
                        if not crossing:
                            continue
                        a = transport(park, q_out, 11)
                        b = transport(q_in, process[0], 19) if a else None
                        c = transport(process[-1], q_in, 31) if b else None
                        exit_transport = transport(q_out, park, 41) if c else None
                        if exit_transport:
                            return a + transit[1:] + b[1:], c + transit[-2::-1] + exit_transport[1:], crossing
            return None

        opts = [name for name, _ in directions(segment)]
        # Downward orientation solved the first production examples. The other
        # hypotheses follow each source node's measured RAPID orientation.
        opts.sort(key=lambda name: (name != 'vertical_down', name != 'negative_rapid_tool_z'))
        for hypothesis in opts:
            path, axes = process_targets(segment, hypothesis)
            seen = []
            for rail in rail_seeds:
                for seed in joint_seeds:
                    history['ik_count'] += 1
                    q0 = solve_axis(arm, path[0], axes[0], np.r_[rail, seed], rail_window=.60)
                    if q0 is None or any(np.linalg.norm(q0 - q) < .035 for q in seen):
                        continue
                    seen.append(q0)
                    if not safe(q0):
                        continue
                    process = [q0]
                    process_error = 0.
                    robust = True
                    for i, (target, axis) in enumerate(zip(path[1:], axes[1:]), 1):
                        previous = process[-1]
                        q = solve_axis(arm, target, axis, previous, rail_window=.055)
                        if q is None or np.max(abs(q[1:] - previous[1:])) > .30:
                            break
                        probes = edge_samples(previous, q, linear_step=.004, angular_step=.009)
                        for alpha, sample in zip(np.linspace(0, 1, len(probes)), probes):
                            p, a, _ = arm.process_point(sample)
                            expected = (1 - alpha) * axes[i - 1] + alpha * axis
                            expected /= np.linalg.norm(expected)
                            error = line_gap(p, path[i - 1:i + 1])
                            process_error = max(process_error, error)
                            if error > .0015 or a @ expected < np.cos(np.deg2rad(3.)) or gap(p) > .003 or not safe(sample):
                                break
                            robust &= all(line_gap(p - shift, path) <= .0015 and gap(p - shift) <= .003
                                          for shift in (np.array([0, delta, 0]), np.array([0, -delta, 0])))
                        else:
                            process.append(q)
                            continue
                        break
                    if len(process) != len(path):
                        continue
                    history['process_candidates'] += 1
                    if portal_required:
                        result = via_window(process, axes[0])
                        if result is None:
                            continue
                        approach, exit_path, crossing = result
                    else:
                        approach = transport(park, process[0], 11)
                        exit_path = transport(process[-1], park, 37) if approach else None
                        if exit_path is None:
                            continue
                        crossing = None
                    phases = {}
                    external = float('inf')
                    own = float('inf')
                    for name, nodes in (('approach', approach), ('dispense', process), ('exit', exit_path)):
                        times, configs = stamp(arm, nodes, self.cfg, dispensing=name == 'dispense')
                        phases[name] = {'t_s': times.tolist(), 'q': configs.tolist()}
                        for a, b in zip(configs, configs[1:]):
                            for q in edge_samples(a, b):
                                c, s = clearance(tuple(q))
                                external, own = min(external, c), min(own, s)
                    if not np.isfinite(external) or phases['dispense']['t_s'][-1] <= 0:
                        continue
                    return {
                        'robot_id': robot_id, 'segment_id': seam_id, 'tool_symbol': tool,
                        'orientation_hypothesis': hypothesis, 'portal': portal['portal_id'] if crossing else None,
                        'access': 'window' if crossing else 'direct', 'physical_outlet_crossing_m': crossing,
                        'sampled_clearance_lower_bound_m': external, 'sampled_self_clearance_lower_bound_m': own,
                        'maximum_process_lateral_error_m': process_error, 'sampled_only': True,
                        'controller_qualification': False, 'phases': phases,
                        'by_scenario': {'nominal': external, 'vehicle_y_positive': external - delta if robust else 0.,
                                        'vehicle_y_negative': external - delta if robust else 0.},
                    }, history
        return None, {**history, 'reason': 'NO_FULL_ROUTE_WITHIN_SEARCH_BUDGET'}
