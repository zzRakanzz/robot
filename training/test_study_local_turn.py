import unittest
import numpy as np

from glueplan.branch_trace import local_trace


class Cartesian:
    axis_bounds = np.tile([-1., 1.], (7, 1))

    def point_and_jacobian(self, q):
        return q[:3], None, np.eye(3, 7), None


class LocalStudy(unittest.TestCase):
    def setUp(self):
        self.pts = [[0, 0, 0], [.01, 0, 0], [.02, 0, 0]]
        self.seed = dict(goal=1, q=[.01] + [0.] * 6)
        self.turn = dict(edge=1, turn_score=.95)

    def solve(self, gap, prior):
        self.stats = {}
        return local_trace(Cartesian(), self.pts, self.seed, gap, prior, self.stats)

    def test_unobstructed_preserves_source(self):
        result = self.solve(lambda q: .02, self.turn)
        self.assertEqual(self.stats['turns'], [])
        np.testing.assert_allclose(np.array(result['q7'])[[0, 2, 4], :3],
                                   self.pts, atol=.00005)
        np.testing.assert_allclose(result['source_u'], np.linspace(0, 1, 5))

    def test_only_contact_edge_receives_wrist_preference(self):
        def gap(q):
            return .01 if abs(q[0] - .01) < .003 or np.linalg.norm(q[3:]) > .01 else 0.
        p = self.solve(gap, self.turn)
        self.assertEqual(self.stats['turns'], [[1, 0.], [3, .95]])
        self.assertAlmostEqual(p['q7'][1][3], .025)
        self.assertAlmostEqual(p['q7'][3][4], .025)
        off = self.solve(gap, None)
        self.assertAlmostEqual(off['q7'][3][3], .025)
        np.testing.assert_allclose(np.array(p['q7'])[:, :3], np.array(off['q7'])[:, :3])

    def test_midpoint_obstruction(self):
        for x in (.0075, .0125):
            self.assertIsNone(self.solve(lambda q: 0. if abs(q[0]-x) < .0001 else .01, self.turn))

    def test_lookahead_accepts_only_the_continuing_option(self):
        self.seed = dict(goal=0, q=[0.] * 7)
        def gap(q):
            if q[0] < .004:
                return .01
            if q[0] < .009:
                return .01 if abs(q[3]) > .01 else 0.
            return .01 if q[3] < -.01 else 0.
        p = self.solve(gap, None)
        self.assertLess(p['q7'][1][3], 0.)
        self.assertEqual(self.stats['turns'], [[1, 0.]])

    def test_no_path_for_blocked_seed_or_midpoint_at_intermediate_target(self):
        self.assertIsNone(self.solve(lambda q: 0., self.turn))
        self.assertIsNone(self.solve(lambda q: 0. if q[0] > .014 else .02, self.turn))
        self.assertEqual(self.stats['turns'], [[3, .95]])

    def test_zero_length(self):
        self.pts = [[0, 0, 0], [0, 0, 0]]
        with self.assertRaises(ValueError):
            self.solve(lambda q: .01, None)

