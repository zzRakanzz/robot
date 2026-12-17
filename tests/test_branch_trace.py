import unittest
import numpy as np
from glueplan.branch_trace import branch_trace


class Cartesian:
    def process_point(self,q):return (q[:3],)
    axis_bounds=np.tile([-1.,1.],(7,1))
    def point_and_jacobian(self,q):
        return q[:3],None,np.eye(3,7),None


class TestTrace(unittest.TestCase):
    def test_direct_extension_checks_midpoints_on_both_sides(self):
        from glueplan.branch_trace import _direct_trace
        refs=np.array([[0.,0.,0.],[.01,0.,0.],[.02,0.,0.]])
        pose=np.r_[refs[1],.1,.2,.3,.4]
        for blocked in (.005,.015):
            gap=lambda q:0. if abs(q[0]-blocked)<1e-6 else .01
            self.assertIsNone(_direct_trace(Cartesian(),refs,1,pose,gap,.001))
        q=_direct_trace(Cartesian(),refs,1,pose,lambda q:.01,.001)
        np.testing.assert_allclose(q[:,:3],refs,atol=.00005)
        np.testing.assert_array_equal(q[1],pose)

    def test_blocked_seed_expansion_reprojects_and_keeps_increment_limit(self):
        curve=[[0.,0.,0.],[.01,0.,0.]]
        seed=dict(goal=0,q=[0.]*7)
        def gap(q):return .02 if np.linalg.norm(q[3:])>.42 else 0.
        self.assertIsNone(branch_trace(Cartesian(),curve,seed,gap))
        stats={}
        path=branch_trace(Cartesian(),curve,seed,gap,expand_blocked=True,stats=stats)
        self.assertTrue(stats['expanded'])
        self.assertFalse(stats['order_changed'])
        self.assertEqual(stats['first_hit'],stats['seed_queries'])
        self.assertGreater(stats['first_hit'],1)
        q=np.asarray(path['q7'])
        self.assertTrue(np.allclose(q[:,:3],[[0,0,0],[.005,0,0],[.01,0,0]]))
        self.assertLessEqual(np.abs(np.diff(q,axis=0)).max(),.17)
        self.assertTrue(all(gap(x)>=.001 for x in q))
        self.assertIsNone(branch_trace(Cartesian(),curve,seed,lambda q:0.,expand_blocked=True))

    def test_expansion_leaves_free_seed_unchanged(self):
        args=(Cartesian(),[[0.,0.,0.],[.01,0.,0.]],dict(goal=0,q=[0.]*7),lambda q:.02)
        stats={}
        self.assertEqual(branch_trace(*args),branch_trace(*args,expand_blocked=True,stats=stats))
        self.assertFalse(stats['expanded'])
        self.assertEqual(stats['first_hit'],1)

    def test_extend_partial_both_ends_preserves_checked_interior(self):
        from glueplan.branch_trace import extend_partial
        curve=[[0.,0.,0.],[.01,0.,0.],[.01,.01,0.]]
        hint=dict(q7=[[.005,0.,0.,0.,0.,0.,0.],[.01,0.,0.,0.,0.,0.,0.],
                      [.01,.005,0.,0.,0.,0.,0.]],source_u=[.25,.5,.75])
        a=Cartesian()
        result=extend_partial(a,curve,hint,lambda q:.02)
        self.assertEqual([result['source_u'][k] for k in (0,-1)],[0.,1.])
        self.assertTrue(np.all(np.diff(result['source_u'])>0))
        self.assertEqual([result['q7'][result['source_u'].index(u)] for u in hint['source_u']],hint['q7'])
        self.assertIsNone(extend_partial(a,curve,hint,lambda q:.0 if q[1]>.008 else .02))
        self.assertIsNone(extend_partial(a,np.asarray(curve)+.01,hint,lambda q:.02))

    def test_retreat_replaces_blocked_tail_without_losing_source_start(self):
        from glueplan.branch_trace import extend_partial
        a=Cartesian()
        curve=[[0.,0.,0.],[.05,0.,0.]]
        q=[[i*.005,0.,0.,0.,0.,0.,float(i>4)*.6] for i in range(8)]
        hint=dict(q7=q,source_u=[i/10 for i in range(8)])
        def gap(x):return 0. if x[-1]>.3 else .02
        self.assertIsNone(extend_partial(a,curve,hint,gap))
        out=extend_partial(a,curve,hint,gap,overlap=3,seed_number=3)
        self.assertEqual(out['q7'][:5],q[:5])
        self.assertTrue(np.all(np.diff(out['source_u'])>0))
        self.assertEqual(out['source_u'][-1],1.)
        self.assertTrue(all(gap(x)>.001 for x in out['q7']))
        self.assertIsNone(extend_partial(a,curve,hint,gap,overlap=8))

    def test_interior_start_preserves_curve(self):
        curve=[[0.,0.,0.],[.01,0.,0.],[.01,.01,0.]]
        seed=dict(goal=1,q=[.01,0.,0.,0.,0.,0.,0.])
        result=branch_trace(Cartesian(),curve,seed,lambda q:.02)
        self.assertTrue(np.allclose(np.asarray(result['q7'])[[0,2,4],:3],curve))
        self.assertTrue(np.allclose(result['source_u'],[0,.25,.5,.75,1]))
        self.assertIsNone(branch_trace(Cartesian(),curve,seed,lambda q:0. if q[0]<.006 else .01))

    def test_width_and_curve(self):
        for pts,w in [([[0.,0.,0.],[0.,0.,0.]],1),([[0.,0.,0.],[1.,0.,0.]],0)]:
            with self.assertRaises(ValueError):
                branch_trace(Cartesian(),pts,dict(goal=0,q=[0.]*7),lambda q:1.,width=w)
