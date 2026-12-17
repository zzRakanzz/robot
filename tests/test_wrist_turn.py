import unittest
import numpy as np
from glueplan.wrist_turn import closer_wrist_turn


class Arm:
    axis_bounds = np.tile([-7., 7.], (7,1))
    def tool(self,x):
        return np.r_[x[:6],np.cos(x[6]),np.sin(x[6])]


class TestTurn(unittest.TestCase):
    def setUp(self):
        self.arm = Arm()
        self.p = dict(q7=[[0]*6+[3.6],[0]*6+[3.7]],time_s=[0.,1.],
                      events=[dict(phase='air',start=0.,end=1.)])
        self.m = dict(q7=[[0]*6+[-2.5],[0]*6+[-2.4]],source_u=[0.,1.])

    def test_common_turn_without_source_changes(self):
        n,x=closer_wrist_turn(self.p,self.m,self.arm)
        self.assertEqual(n,1)
        np.testing.assert_allclose(np.asarray(x['q7'])[:,-1],[-2.5+2*np.pi,-2.4+2*np.pi])
        self.assertEqual(self.m['q7'][0][-1],-2.5)
        self.assertIsNone(closer_wrist_turn(self.p,x,self.arm))

    def test_reject_if_one_knot_exceeds_limit(self):
        self.arm.axis_bounds=self.arm.axis_bounds.copy()
        self.arm.axis_bounds[-1,1]=3.8
        self.assertIsNone(closer_wrist_turn(self.p,self.m,self.arm))

    def test_reject_nonperiodic_or_no_air(self):
        self.arm.tool=lambda x:x
        self.assertIsNone(closer_wrist_turn(self.p,self.m,self.arm))
        self.p['events'][0]['phase']='glue'
        self.assertIsNone(closer_wrist_turn(self.p,self.m,Arm()))
