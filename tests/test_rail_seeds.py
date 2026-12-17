from unittest import TestCase
import numpy as np
from glueplan.rail_seeds import rail_seeds, follow_target


class Arm:
    axis_bounds = np.array([[0,0],[0,.3],[-.4,.4]])
    def point_and_jacobian(self,x):
        J = np.array([[0.,1.,1.],[0.,0.,0.],[0.,0.,0.]])
        return J @ x,None,J,None


class TestSeeds(TestCase):
    def test_distant_proposal_still_clips_rail_and_respects_dry_intervals(self):
        options=dict(states=[[0.,0.],[.1,0.]],tcp=[[0.,0.,0.],[2.,0.,0.]],
                     goals=[[2.1,0.,0.],[2.,0.,0.]],travel=(0.,.1),direction=[1.,0.,0.],
                     available=[True,False],nearest_if_empty=True)
        only,=rail_seeds(**options)
        self.assertEqual((only['index'],only['goal'],only['displacement_m']),(0,1,.1))
        self.assertTrue(only['distant'])
        self.assertEqual(rail_seeds(**dict(options,available=[False,False])),[])

    def test_reverse_axis_clip(self):
        z = rail_seeds([[.1,0]],[[0,0,0]],[[0,.6,0]],travel=(0,.3),
                       direction=[0,-1,0],available=[True])
        self.assertAlmostEqual(z[0]['gap_m'],.5)
        self.assertAlmostEqual(z[0]['displacement_m'],-.1)

    def test_busy_source_does_not_hide_available_neighbor(self):
        z = rail_seeds([[0.,0],[0.,.01]],[[0,0,0],[0,.01,0]],[[0,0,0]],
                       travel=(0,0),direction=[0,0,0],available=[False,True])
        self.assertEqual(z[0]['index'],1)

    def test_axis_boundary(self):
        with self.assertRaises(ValueError):
            rail_seeds([[.1]],[[0,0,0]],[[0,0,0]],travel=(-1,0),
                       direction=[1,0,0],available=[True])

    def test_displacement_penalty(self):
        z = rail_seeds([[0,0],[0,1]],[[0,0,0],[.5,.001,0]],[[.5,0,0]],
                       travel=(0,1),direction=[1,0,0],available=[True,True])
        self.assertEqual(z[0]['index'],1)

    def test_fixed_axis_ik(self):
        q = follow_target(Arm(),[0,0,0],[.65,0,0])
        self.assertAlmostEqual(q[0],0)
        self.assertLessEqual(q[1],.3)
        self.assertAlmostEqual(sum(q),.65)

    def test_ik_outside(self):
        self.assertIsNone(follow_target(Arm(),[0,0,0],[.9,0,0]))
