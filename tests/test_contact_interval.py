import unittest
import numpy as np
from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import continue_contact_interval
from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import extend_rebound_frontier
from types import SimpleNamespace


class ContactIntervalTests(unittest.TestCase):
    def extend(self,limit,continuity=.35):
        u=np.linspace(0.,1.,5)
        points=np.array([[.02*v,0.,0.]for v in u])
        curve=SimpleNamespace(original=lambda s:np.array([.02*s,0.,0.]))
        arm=SimpleNamespace(process_point=lambda q:(curve.original(q[1]/.02),))
        states=np.zeros((5,3))
        states[1:3,1]=points[1:3,0]
        states[1,2]=.2
        seen=[]
        def observe(q):
            seen.append(q.copy())
            return dict(valid=True,observation_id=len(seen))
        return extend_rebound_frontier(arm,curve,u,points,[2,1,0,3,4],2,2,states,
            bounds=np.tile([-1.,1.],(3,1)),continuity=continuity,
            model=dict(model_radius=np.full(3,.1),model_value=None),observe=observe,
            contacts=None,budget_available=lambda:len(seen)<limit)

    def test_restart_second_side_from_entry_and_exclude_auxiliary_samples(self):
        nodes,reports=self.extend(10)
        self.assertEqual([x[0] for x in nodes],[0,3,4])
        self.assertAlmostEqual(nodes[0][1][2],.2)
        self.assertAlmostEqual(nodes[1][1][2],0.)
        self.assertEqual([r['start_u'] for r in reports],[.25,.5])
        self.assertEqual([x[3]for x in nodes],[2,3,4])

    def test_interruption_saves_only_original_nodes_and_honors_step_limits(self):
        self.assertFalse(self.extend(1)[0])
        nodes,reports=self.extend(2)
        self.assertEqual([n[0]for n in nodes],[0])
        self.assertEqual(reports[-1]['status'],'search_budget_pending')
        nodes,reports=self.extend(10,continuity=.001)
        self.assertFalse(nodes)
        self.assertEqual(reports[-1]['status'],'joint_step_limit')

    def solve(self,budget=lambda:True):
        def diagnose(witness):
            return [dict(reference_q7=witness['q'],required_local_separation_m=.001)]
        return continue_contact_interval([0.,0.],[(u,np.array([u,0.,0.]))for u in (.01,.02,.2,.21)],
            bounds=[[-1.,1.]]*2,motion_scale=[.1,.1],model_radius=[.05,.05],
            point_at=lambda q:np.array([q[0],0.,0.]),gap_at=lambda m,q:q[1],
            observe=lambda q:dict(valid=q[1]>.001,q=q.tolist()),diagnose=diagnose,
            budget_available=budget,position_tol_m=.0015,planning_gap_m=.002)

    def test_local_reuse_then_discard(self):
        r=self.solve()
        self.assertEqual(r['status'],'nodes_checked')
        self.assertEqual([n['corrections']for n in r['nodes']],[1,0,0,0])
        self.assertEqual([n['plane_count']for n in r['nodes']],[1,1,1,0])
        self.assertFalse(r['accepted'])
        self.assertFalse(r['dense_verification_complete'])

    def test_expired_budget_never_promotes_a_partial_path(self):
        r=self.solve(lambda:False)
        self.assertEqual(r['status'],'search_budget_pending')
        self.assertFalse(r['nodes'])
        self.assertFalse(r['accepted'])
