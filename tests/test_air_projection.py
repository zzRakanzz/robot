from unittest import TestCase
import numpy as np
from glueplan.air_projection import project_air_pose, clearance_plane


class Arm:
    axis_bounds = np.tile([-1., 1.], (4, 1))

    def point_and_jacobian(self, q):
        J = np.eye(3, 4)
        J[0, 3] = 1.
        return J @ q, np.array([0., 0., 1.]), J, np.zeros_like(J)


class ProjectionTest(TestCase):
    def test_estimate_at_rail_limit(self):
        def gap(q):
            self.assertTrue(np.max(abs(q)) <= 1)
            return 2. + q[0] + 2*q[1]
        n, b = clearance_plane([-1.,0.,0.,0.], arm=Arm(), distance_m=gap, required_m=1.2)
        np.testing.assert_allclose(n, np.array([1,2,0,0])/np.sqrt(5))
        self.assertAlmostEqual(b, -.8/np.sqrt(5))

    def test_flat_or_penetrating(self):
        for d in [0., -1., .4]:
            self.assertIsNone(clearance_plane([0.]*4, arm=Arm(), distance_m=lambda q: d, required_m=.1))

    def solve(self, b, test=lambda q: True):
        return project_air_pose([0.] * 4, arm=Arm(), normals=[[1.,0.,0.,0.]],
                                offsets=[b], standoff_m=.05, check_static=test)

    def test_redundant_axis_compensates(self):
        y = self.solve(.2)
        self.assertGreaterEqual(y[0], .2-1e-9)
        self.assertAlmostEqual(y[0]+y[3], 0., places=4)

    def test_no_repair_needed(self):
        self.assertEqual(self.solve(-.1), [0.] * 4)

    def test_outside_travel(self):
        self.assertIsNone(self.solve(2.))

    def test_local_model_is_not_final(self):
        self.assertIsNone(self.solve(.1, lambda q: False))
        with self.assertRaises(ValueError):
            self.solve(.1, lambda q: {"valid": False})

    def test_nan(self):
        with self.assertRaises(ValueError):
            self.solve(float("nan"))
