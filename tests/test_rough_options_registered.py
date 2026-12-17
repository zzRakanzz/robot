"""Rail screening regressions on synthetic registered workcells, without files or an IK run."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan


class RegisteredRoughOptionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
        # The desktop worker imports its sibling modules by their short names.
        cls.enterClassContext(patch.object(sys, 'path', [str(backend), *sys.path]))
        from glueplan._engine.workspace.abb_planner_release.backend.worker import Station, StationScenario
        cls.station_type = Station
        cls.scenario_type = StationScenario

    def cell(self, axes, *, x=1.5, y=-.5, shift=0., legacy_sign=1.):
        # Each tuple gives the registered arm ID, base X/Y at E1 zero, direction, and initial E1.
        station = self.station_type.__new__(self.station_type)
        station.source = {'rail': {'active_sign': legacy_sign}}
        station.config = {'dispense_tcp_speed_limit_m_s': .6, 'planning_rail_speed_limit_m_s': .35}
        station.robots, station.parks, station.planning_bounds_by_robot = {}, {}, {}
        records = {}
        for rid, bx, by, sign, home in axes:
            by += shift
            station.robots[rid] = dict(robot_id=rid, base_zero_xyz_m=[bx, by, 0.],
                                      e1_world_displacement_per_m=[sign, 0., 0.])
            station.parks[rid] = {'q': [home] + [0.] * 6}
            station.planning_bounds_by_robot[rid] = (0., 2.)
            records[rid] = dict(station.robots[rid], shared_rail_id='rail-' + rid,
                                occupied_world_X_offsets_m=[-.3, .3],
                                world_from_base_zero_m=[[1., 0., 0., bx], [0., 1., 0., by],
                                                        [0., 0., 1., 0.], [0., 0., 0., 1.]])
        station.scenario = self.scenario_type.__new__(self.scenario_type)
        station.scenario.profile = SimpleNamespace(profile_id='synthetic',
                                                   to_dict=lambda: {'robots': records})
        station.seams = {'job': {'nodes': [{'xyz_m': [x + dx, y + shift, 0.], 'tool_symbol': 'port'}
                                           for dx in (-.125, .125)]}}
        return station

    @staticmethod
    def owner(station):
        choice, _ = station.solve_ownership('rail_greedy', {'job': station.rough_options('job')},
                                            dict.fromkeys(station.robots, 0.))
        return choice['job']['robot_id']

    def test_mixed_directions_use_each_execution_axis(self):
        axes = [('East', 0., -1., 1., 0.), ('West', 3., -1., -1., 1.5)]
        for sign in (-1., 1.):
            with self.subTest(legacy_sign=sign):
                station = self.cell(axes, legacy_sign=sign)
                rows = station.rough_options('job')
                self.assertEqual([r['robot_id'] for r in rows], ['West', 'East'])
                for row in rows:
                    self.assertEqual(row['screening_rail_e1_m'], 1.5)
                    self.assertEqual(row['screening_base_center_world_X_m'], 1.5)
                self.assertEqual(self.owner(station), 'West')

    def test_translating_the_workcell_preserves_cost_and_owner(self):
        axes = [('A', 0., -.75, 1., 1.5), ('B', 0., 1.25, 1., 1.)]
        origin = self.cell(axes, y=.5)
        self.assertEqual(self.owner(origin), 'B')
        for shift in (-3., 3.):
            for policy in (False, True):
                with self.subTest(shift=shift, explicit_policy=policy):
                    moved = self.cell(axes, y=.5, shift=shift)
                    if policy:
                        moved.config['paper_execution_ownership_policy'] = {'center_y_m': shift}
                    else:
                        moved.config['reflection_plane_y_m'] = shift
                    self.assertEqual(moved.rough_options('job'), origin.rough_options('job'))
                    self.assertEqual(self.owner(moved), 'B')

    def test_registered_endpoints_and_reported_arm_span(self):
        axes = [('A', .5, -1., 1., .25), ('B', 4., 1., -1., 1.5), ('C', -1., -1., -1., 2.)]
        for x in (-4., 1.5, 2.25, 7.):
            station = self.cell(axes, x=x, y=.75)
            del station.source['rail']
            station.planning_bounds_by_robot.update(B=(.25, 1.75), C=(-1.5, 2.))
            rows = {r['robot_id']: r for r in station.rough_options('job')}
            self.assertEqual(set(rows), set(station.robots))
            for rid, bx, by, sign, _ in axes:
                with self.subTest(x=x, arm=rid):
                    lo, hi = station.planning_bounds_by_robot[rid]
                    rail = max(lo, min(hi, (x - bx) / sign))
                    base = (bx + sign * rail, by, 0.)
                    self.assertEqual(rows[rid]['screening_rail_e1_m'], rail)
                    self.assertEqual(rows[rid]['screening_base_center_world_X_m'], base[0])
                    self.assertAlmostEqual(rows[rid]['screening_arm_span_m'],
                                           max(math.dist(n['xyz_m'], base)
                                               for n in station.seams['job']['nodes']))

    def test_explicit_ownership_plane_has_priority_and_must_be_finite(self):
        axes = [('single', 0., -.75, 1., 1.5)]
        station = self.cell(axes, y=.5, shift=3.)
        station.config['paper_execution_ownership_policy'] = {'center_y_m': 3.}
        station.config['reflection_plane_y_m'] = -1.
        self.assertEqual(station.rough_options('job'), self.cell(axes, y=.5).rough_options('job'))
        station.config['paper_execution_ownership_policy']['center_y_m'] = float('nan')
        with self.assertRaises(ValueError):
            station.rough_options('job')

    def test_four_matching_directions_keep_zero_plane_costs_and_order(self):
        # Synthetic regression for the original shared direction and default zero centre.
        axes = [('arm-a', 2., -1., -1., .5), ('arm-b', 3., -1., -1., 1.),
                ('arm-c', 2., 1., -1., .5), ('arm-d', 3., 1., -1., 1.)]
        station = self.cell(axes, legacy_sign=-1.)
        rows = station.rough_options('job')
        self.assertEqual([r['robot_id'] for r in rows], ['arm-a', 'arm-b', 'arm-c', 'arm-d'])
        for row, (_, _, by, _, home) in zip(rows, axes, strict=True):
            e1 = .5 if row['robot_id'] in ('arm-a', 'arm-c') else 1.5
            expected = (.25 / .6 + 2 * math.hypot(.125, by + .5)
                        + 2 * abs(e1 - home) / .35 + (4. if by > 0 else 0.))
            self.assertEqual(row['screening_rail_e1_m'], e1)
            self.assertAlmostEqual(row['screening_cost'], expected)


if __name__ == '__main__':
    unittest.main()
