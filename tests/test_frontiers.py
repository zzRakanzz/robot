from unittest import TestCase
import numpy as np
from glueplan.frontiers import extend_air_frontiers

class Arm:
    axis_bounds=np.tile([-1.,1.],(7,1))
    def point_and_jacobian(self,q):
        return np.zeros(3),np.array([0.,0.,1.]),np.eye(3,7),np.zeros((3,7))

def q(x):return [x]+[0.]*6

class FrontierTest(TestCase):
    def run_case(self,fn,limit=10,right=.01):
        return extend_air_frontiers([q(-.6),q(0.)],[q(right)],arm=Arm(),check_static=fn,weights=None,budget=limit)
    def test_edge_veto_after_free_samples(self):
        seen=[]
        def clear(a,b):
            seen.append((a[0],b[0]))
            return max(a[0],b[0])<.001 or min(a[0],b[0])>.001
        result=extend_air_frontiers([q(0.)],[q(.01)],arm=Arm(),check_static=lambda p:True,
                                    weights=None,budget=80,edge_clear=clear)
        self.assertTrue(seen)
        self.assertFalse(result['joined'])

    def test_lateral_route(self):
        def free(p):
            return abs(p[0])>.03 or abs(p[1])>=.04
        hit=extend_air_frontiers([q(-.11)],[q(.11)],arm=Arm(),check_static=free,
                                 weights=None,budget=1400,lateral=True)
        self.assertTrue(hit['joined'])
        self.assertGreater(hit['escapes'],0)

    def test_join(self):
        a=self.run_case(lambda q:True)
        self.assertTrue(a['joined'])
        self.assertEqual(a['roots'],[1,0])
        self.assertEqual(a['paths'][0][-1],q(0))
        self.assertFalse(a['full_verified'])
    def test_no_jump_when_budget_ends(self):
        a=self.run_case(lambda q:True,1)
        self.assertEqual(a['calls'],1)
        self.assertFalse(a['joined'])
    def test_interior_collision(self):
        a=self.run_case(lambda p: p[0]>.009 or p[0]<.001,3)
        self.assertFalse(a['joined'])
    def test_limits(self):
        with self.assertRaises(ValueError):self.run_case(lambda q:True,right=1.01)
    def test_unknown_status(self):
        with self.assertRaises(ValueError):self.run_case(lambda q:None)
    def test_equal_roots(self):
        a=self.run_case(lambda q:False,0,right=0.)
        self.assertTrue(a['joined']);self.assertEqual(a['calls'],0)
