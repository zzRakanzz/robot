"""Run after installing GluePlan SDK with solver and geometry extras."""
import unittest
from math import pi
import numpy as np
from scipy.spatial.transform import Rotation
from glueplan.wrist_reservation import branches, candidates, reschedule


class Wrist:
    axes = np.array([[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]])
    pivots = np.zeros((6,3))
    axis_bounds = np.array([[-1,1]]+[[-pi,pi]]*4+[[-2,2],[-2*pi,2*pi]])

    def tool(self, q):
        return Rotation.from_euler('XYX', q[4:7]).as_matrix()


def path():
    return dict(time_s=[0., .5, 1.], q7=[[0.]*7,[1.]+[0.]*6,[0.]*7],
                events=[dict(phase='air',start=0.,end=1.,tool='tip',task='t')])


class Recovery(unittest.TestCase):
    def setUp(self):
        self.line=np.zeros((3,7))
        self.line[:,4:7]=[[.1,-.5,.2],[.2,-.4,.1],[.3,-.2,.2]]

    def test_identical_mount_along_edges(self):
        a=Wrist()
        options=dict(branches(self.line,a))
        self.assertTrue(any(k[1] for k in options))
        for q in options.values():
            np.testing.assert_array_equal(q[:,:4],self.line[:,:4])
            for j in [0,1]:
                x=.2*q[j]+.8*q[j+1]
                ref=.2*self.line[j]+.8*self.line[j+1]
                np.testing.assert_allclose(a.tool(x),a.tool(ref),atol=1e-10)

    def test_offset_axes_keep_only_full_turns(self):
        a=Wrist()
        a.pivots=a.pivots.copy()
        a.pivots[5,1]=.01
        self.assertFalse(any(k[1] for k,_ in branches(self.line,a)))

    def test_do_not_wrap_points_individually(self):
        self.line[:,6]=[-6.,0.,6.]
        self.assertEqual(len(list(branches(self.line,Wrist()))),1)

    def test_wrong_owner_is_skipped(self):
        src=[dict(task='t',robot='a',tool='tip',process=dict(q7=self.line.tolist()))]
        self.assertEqual(candidates({'a':path()},src,{},dict(t=['b']),np.ones(7)),[])

    def plan(self,n,conflict):
        return reschedule({'a':path(),'b':path()},lambda r,q:q[0],conflict,
                          horizon_s=3.,max_rounds=n)

    def test_late_contact_adds_offset_cut(self):
        def gap(a,b):
            return 0. if .19<a<.21 and .19<b<.21 else 1.
        out=self.plan(10,gap)
        self.assertTrue(out['report']['passed'])
        self.assertGreater(out['offset_cuts'],0)
        self.assertGreater(out['report']['makespan_s'],1.)

    def test_conflicts_do_not_pass_on_budget_exhaustion(self):
        self.assertIsNone(self.plan(2,lambda a,b:0.))

    def test_parallel_without_interference(self):
        out=self.plan(2,lambda a,b:1.)
        self.assertEqual(out['report']['makespan_s'],1.)


if __name__=='__main__':
    unittest.main()
