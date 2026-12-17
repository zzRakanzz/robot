import unittest
import numpy as np
from glueplan.human_turn import human_turn_scores,diagnose_turn
from glueplan.route_recovery import follow_seed
from glueplan.branch_trace import branch_trace


class Cartesian:
    axis_bounds=np.tile([-1.,1.],(7,1))
    def point_and_jacobian(self,q):
        return q[:3],None,np.eye(3,7),None


class TestHumanTurn(unittest.TestCase):
    def test_continuous_order_preserves_proposals(self):
        from glueplan.branch_trace import wrist_order
        d=np.eye(7)
        for p in [0.,.25,.5,.75,1.]:
            self.assertCountEqual(wrist_order(d,p),range(7))
        self.assertEqual(wrist_order(d,0.).tolist(),list(range(7)))
        self.assertEqual(wrist_order(d,1.)[:3].tolist(),[4,5,6])
        self.assertNotEqual(wrist_order(d,.5).tolist(),wrist_order(d,1.).tolist())
        with self.assertRaises(ValueError):wrist_order(d,np.nan)

    def test_fixed_set_of_wrist_proposals(self):
        def collect(guide,expand):
            seen=[]
            def obstacle(q):
                seen.append(tuple(q))
                return 0.
            branch_trace(Cartesian(),[[0,0,0],[.012,0,0]],dict(goal=0,q=[0.]*7),
                         obstacle,turn=dict(edge=0,adjust_wrist=guide),expand_blocked=expand)
            return seen
        for expand in (False,True):
            a,b=collect(False,expand),collect(True,expand)
            self.assertNotEqual(a,b)
            self.assertCountEqual(a,b)
            if expand:
                self.assertCountEqual(a[:25],b[:25])
                self.assertCountEqual(a[25:],b[25:])

    def test_relative_features_and_edge_order(self):
        p=np.array([[0.,0.,0.],[.012,0.,.001],[.3,.12,.25]])
        v=human_turn_scores(p)
        self.assertEqual(len(v),2)
        self.assertTrue(np.all((v>0)&(v<1)))
        np.testing.assert_allclose(human_turn_scores(p*[1,-1,1]+[4,-3,7]),v)
        np.testing.assert_allclose(human_turn_scores(p[::-1]),v[::-1])

    def test_only_an_observed_block_triggers_local_adjustment(self):
        curve=[[0,0,0],[.012,0,0],[.024,0,0]]
        s=dict(q=[0.]*7,goal=0)
        block=lambda q:0. if q[0]>.015 else .02
        failure=follow_seed(Cartesian(),curve,s,block)
        turn=diagnose_turn(curve,failure,np.array([.2,.9]))
        self.assertEqual(turn['edge'],1)
        self.assertTrue(turn['adjust_wrist'])
        self.assertIsNone(diagnose_turn(curve,dict(reason='ik',blocked_u=.5),np.ones(2)))
        self.assertIsNone(branch_trace(Cartesian(),curve,s,block,turn=turn))

    def test_prior_changes_query_order_but_keeps_tcp(self):
        curve=[[0,0,0],[.012,0,0]]
        visits=[]
        def gap(q):
            visits.append(q.copy())
            return .02
        s=dict(q=[0.]*7,goal=0)
        branch_trace(Cartesian(),curve,s,gap)
        first=visits[1]
        visits.clear()
        result=branch_trace(Cartesian(),curve,s,gap,turn=dict(edge=0,adjust_wrist=True))
        self.assertLess(abs(visits[1][3]),abs(first[3]))
        np.testing.assert_allclose(np.asarray(result['q7'])[[0,-1],:3],curve)
