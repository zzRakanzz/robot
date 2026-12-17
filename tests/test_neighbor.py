from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import displaced_rail_candidate
import unittest
import numpy as np
from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import neighboring_entries,follow_neighbor


class RailTests(unittest.TestCase):
    class Arm:
        axis_bounds=np.array([[-1.,1.],[-.5,.5],[-.2,.2]])
        def process_point(self,q):
            return np.array([q[0]+q[1],q[2],0.]),np.array([0.,0.,1.]),None
        def point_and_jacobian(self,q):
            return (*self.process_point(q)[:2],np.array([[1.,1.,0.],[0.,0.,1.],[0.,0.,0.]]),np.zeros((3,3)))

    def shift(self,q,d):
        return displaced_rail_candidate(self.Arm(),q,d,position_tol_m=.0001,axis_tol_deg=1.)

    def test_preserves_motion_and_outlet(self):
        q=[[0.,0.,.1],[.11,.12,0.]]
        result=self.shift(q,-.25)
        np.testing.assert_allclose(result['q7'],[[-.25,.25,.1],[-.14,.37,0.]])
        self.assertFalse(result['accepted'])
        self.assertEqual(q[0],[0.,0.,.1])

    def test_no_crossing_or_clipping(self):
        result=self.shift([[0.,0.,0.],[.8,0.,0.]],.3)
        self.assertEqual(result['status'],'axis_bounds')
        self.assertEqual(result['index'],1)
        self.assertNotIn('q7',result)

    def test_roll_free_outlet(self):
        class Free(self.Arm):
            def process_point(self,q):
                return super().process_point([q[0],q[1],0.])
            def point_and_jacobian(self,q):
                p,d,J,K=super().point_and_jacobian(q)
                J[1,2]=0
                return p,d,J,K
        def move(values):
            return displaced_rail_candidate(Free(),[[.1,0.,0.],[.12,.02,0.]],-.1,
                position_tol_m=.0001,axis_tol_deg=1.,wrist_offset_rad=values)
        v=move([0.,.15])
        np.testing.assert_allclose(v['q7'],[[0.,.1,0.],[.02,.12,.15]],atol=1.e-12)
        self.assertEqual(move([0.,.25])['status'],'wrist_bounds')
        with self.assertRaises(ValueError):move([.1])

    def test_unreachable_with_fixed_rail(self):
        self.assertEqual(self.shift([[0.,0.,0.]],.9)['status'],'pose_unresolved')


class NeighborTests(unittest.TestCase):
    points=[[0,0,0],[0,.01,0],[.01,.01,0]]
    def run_case(self,end,fail=0):
        calls=[]
        def follow(start,targets):
            calls.append(start)
            if len(calls)==fail:return dict(status='correction_limit',nodes=[])
            return dict(status='nodes_checked',nodes=[dict(source_u=u,q=x.tolist()) for u,x in targets])
        return follow_neighbor(self.points,[.02,.01,0],end,step_m=.0025,point_at=np.asarray,follow=follow)

    def test_reverse(self):
        v=self.run_case(-1)
        self.assertEqual(v['q7'][0],self.points[0])
        self.assertEqual(v['q7'][-1],v['transfer_q7'][-1])
        self.assertIn(self.points[1],v['q7'])
        self.assertTrue(np.all(np.diff(v['source_u'])>0))
        self.assertFalse(v['anchor_before_process'] or v['accepted'] or v['joint_verified'])

    def test_forward(self):
        v=self.run_case(0)
        self.assertEqual(v['q7'][0],v['transfer_q7'][-1])
        self.assertEqual(v['q7'][-1],self.points[-1])
        self.assertTrue(v['anchor_before_process'])

    def test_failures(self):
        for i,phase in enumerate(('transfer','process'),1):
            v=self.run_case(-1,i)
            self.assertEqual(v['status'],phase+'_correction_limit')
            self.assertNotIn('q7',v)

    def test_eligibility(self):
        m=dict(mode_id='x',task_id='a',body_self_verified=True,whole_process_reachable=True,
               initial_component_connection_available=True,process=dict(q7=[[0,0,0],[1,1,1]]))
        modes=[m,dict(m,mode_id='off',body_self_verified=False),dict(m,mode_id='other')]
        found=dict(neighboring_entries(modes,dict(a=self.points,b=self.points,c=self.points),assigned={'c','a'},
                    allowed=lambda k,m:m['mode_id']!='other',tip_at=lambda m,q:q,max_gap_m=.005))
        self.assertEqual(found,{'b':[(0.,'x',0,0)]})
