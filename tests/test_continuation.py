import unittest
import numpy as np
from glueplan.continuation import continue_curve, refine_failed_edges, repair_curve


class Arm:
    axis_bounds = np.tile([-1., 1.], (7,1))

    def point_and_jacobian(self, q):
        return q[:3], None, np.eye(3,7), None


class Continuation(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[x,0.,0.] for x in [-.1,0.,.1,.2]])

    def test_repair_in_both_directions(self):
        def margin(q):
            return abs(q[3]) if abs(q[0])>.05 else .01
        result = continue_curve(Arm(),self.points,1,np.zeros(7),margin)
        self.assertIsNone(result['failed'])
        self.assertEqual(result['repairs'],[0,2])
        np.testing.assert_allclose(np.array(result['q7'])[:,:3],self.points,atol=1e-6)

    def test_unreachable_returns_no_partial_solution(self):
        result=continue_curve(Arm(),self.points,1,np.zeros(7),lambda q:-.1)
        self.assertNotIn('q7', result)
        self.assertEqual(result['failed'],1)

    def test_clearance_bound_keeps_first_tie_and_skips_dominated_points(self):
        def sweep(cap,first_gap):
            calls=[]
            def check(q):
                calls.append(tuple(q))
                if np.linalg.norm(q[3:])<.01:return -1.
                return first_gap if q[3]<0 else .0012
            out=continue_curve(Arm(),[[0.,0.,0.]],0,np.zeros(7),check,
                               clearance_cap=cap)
            return out,len(calls)
        for gap in [.00101,.0012]:
            reference,n=sweep(np.inf,gap)
            result,m=sweep(.0012,gap)
            self.assertEqual(reference,result)
            self.assertLess(m,n)
            self.assertEqual(result['q7'][0][3]<0,gap==.0012)

    def test_midpoint_repair_preserves_exact_winner_with_station_bound(self):
        def run(cap):
            calls=[]
            def gap(q):
                calls.append(q.tolist())
                return .0012 if abs(q[5])>.004 else (.00101 if abs(q[3])>.004 else -1.)
            def edge(a,b,x,y):
                return b-a, [.5] if b-a>.75 else []
            result=repair_curve(Arm(),[0.,1.],np.zeros((2,7)),lambda _:np.zeros(3),
                                gap,edge,clearance_cap=cap)
            return result,len(calls)
        ref,n=run(np.inf)
        limited,m=run(.0012)
        self.assertEqual(ref,limited)
        self.assertEqual(limited['u'],[0.,.5,1.])
        self.assertGreater(abs(limited['q7'][1][5]),.004)
        self.assertLess(m,n)

    def test_step_limit(self):
        result=continue_curve(Arm(),self.points,1,np.zeros(7),lambda q:.01,max_step=.05)
        self.assertEqual(result['failed'],0)

    def test_invalid_start(self):
        with self.assertRaises(ValueError):
            continue_curve(Arm(),self.points,-1,np.zeros(7),lambda q:.01)

    def test_insert_at_failed_samples(self):
        q = np.zeros((3,7))
        q[:,0] = [0,.1,.2]
        out = refine_failed_edges(Arm(),[0,.5,1],q,{1:[.4,.6]},
            lambda u:[u*.2,0.,0.],lambda x:abs(x[3]))
        self.assertEqual(out['u'],[0,.5,.75,1])
        self.assertGreaterEqual(abs(out['q7'][2][3]),.001)
        np.testing.assert_allclose(np.array(out['q7'])[[0,1,3]],q)

    def test_blocked_edge(self):
        out = refine_failed_edges(Arm(),[0,1],np.zeros((2,7)),{0:[.5]},
            lambda u:[0.,0.,0.],lambda x:0.)
        self.assertEqual(out['failed'],0)
        self.assertNotIn('q7',out)

    def test_endpoint_is_not_an_interior_failure(self):
        with self.assertRaises(ValueError):
            refine_failed_edges(Arm(),[0,1],np.zeros((2,7)),{0:[1.]},
                lambda u:[0.,0.,0.],lambda x:0.)

    def test_retime_and_recheck_only_child_edges(self):
        visits=[]
        def check(a,b,x,y):
            visits.append((a,b))
            return (b-a)*2, [.5] if (a,b)==(.5,1) else []
        out=repair_curve(Arm(),[0,.5,1],np.zeros((3,7)),lambda u:[0.,0.,0.],
                         lambda q:abs(q[4]),check)
        self.assertEqual(visits,[(0,.5),(.5,1),(.5,.75),(.75,1)])
        self.assertEqual(out['durations_s'],[1,.5,.5])
        self.assertGreaterEqual(abs(out['q7'][2][4]),.001)
        self.assertEqual(out['history'][-1]['rejected'],0)

    def test_failed_refinement_is_not_a_curve(self):
        for why, samples in [('budget',[.5]),('knot',[1.])]:
            out=repair_curve(Arm(),[0,1],np.zeros((2,7)),lambda u:[0.,0.,0.],
                             lambda q:.01,lambda *args:(.1,samples),rounds=1)
            self.assertEqual(out['reason'],why)
            self.assertNotIn('q7',out)

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            repair_curve(Arm(),[0,1],np.zeros((2,7)),lambda u:[0.,0.,0.],
                         lambda q:.01,lambda *args:(0,[]))
