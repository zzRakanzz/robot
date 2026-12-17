import unittest
from types import SimpleNamespace
import numpy as np
from glueplan._engine.workspace.abb_planner_release.backend import surface_guided_entry as se


class SurfaceAccessTest(unittest.TestCase):
    def test_transfer_keeps_source_order_and_respects_disjoint_rails(self):
        from unittest.mock import patch
        source=SimpleNamespace(base_zero=np.eye(4),rail_sign=1.,mount=np.eye(4),transforms=lambda q:[np.eye(4)])
        other=SimpleNamespace(base_zero=np.eye(4),rail_sign=1.,axis_bounds=np.array([[1.,4.]]+[[-3.,3.]]*6))
        row=dict(robot_id='rear',tool_symbol='p',q7=[[-1.]*7,[-2.]*7])
        arms={'rear':{'p':source},'front':{'p':other}}
        def solve(arm,R,seed,point):
            self.assertIs(arm,other)
            self.assertGreaterEqual(seed[0],1.)
            return np.array([point[0]]+[0.]*6),0.,0.
        def run():
            return list(se.alternate_arm_entries(row,arms,{},[[2.,0.,0.],[3.,0.,0.]],available=lambda:True))
        with patch.object(se,'project_target',side_effect=solve):
            rows=run()
        self.assertEqual([r['reverse_search']for r in rows],[True,False])
        for r in rows:
            self.assertEqual([q[0]for q in r['q7']],[2.,3.])
            self.assertFalse(r['accepted'])
        for invalid in [(np.zeros(7),0.,0.),(np.ones(7),.001,0.),(np.ones(7),0.,.1)]:
            with patch.object(se,'project_target',return_value=invalid):
                self.assertEqual(run(),[])

    def test_unregistered_robot_and_zero_budget_do_not_load_geometry(self):
        prior=dict(robot_id='other',tool_symbol='A')
        for budget in (0,8):
            self.assertEqual(se.from_current_surfaces(None,[[0,0,0]],[dict(robot_id='left')],
                ['A'],prior,available=lambda:True,max_checks=budget),({},[]))

    def test_surface_projection_still_requires_observation(self):
        from unittest.mock import patch
        arm=SimpleNamespace(base_zero=np.eye(4),rail_sign=1.,tool=lambda q:np.eye(4),
            process_point=lambda q:(np.zeros(3),))
        mesh=SimpleNamespace(vehicle=[],parts=[SimpleNamespace(name='F2',mesh=([],[]))])
        observations=iter([False,True])
        geometry=SimpleNamespace(full_geometry=mesh,geometry_module=SimpleNamespace(TOOL='F2'),
            arm=lambda r,t:arm,ensure_body=lambda:None,
            check_static=lambda r,t,q:dict(valid=next(observations),body_scenarios=[]))
        prior=dict(robot_id='arm',tool_symbol='A',q7=[0]*7)
        choices=[dict(robot_id='arm',tool_symbol='A',q7=[[k]*7],reverse_search=False)for k in range(3)]
        with patch.object(se,'envelope',return_value=(np.zeros((1,3)),np.zeros(1))), \
             patch.object(se,'local_tree',return_value=object()), \
             patch.object(se,'ranked_orientations',return_value=[]), \
             patch.object(se,'projected_curves',return_value=choices):
            answer,checks=se.from_current_surfaces(geometry,[[0,0,0]],[dict(robot_id='arm')],
                ['A'],prior,available=lambda:True,max_checks=2)
        self.assertEqual([x['valid']for x in checks],[False,True])
        self.assertEqual(answer['arm']['A']['q7'],[1]*7)
        self.assertFalse(answer['arm']['A']['both_endpoints_checked'])
        self.assertFalse(answer['arm']['A']['geometry_inherited'])

    def test_near_surface_excludes_remote_faces(self):
        pts=np.array([[0,0,0],[1,0,0],[0,1,0],[2,2,2],[3,3,3],[2,2,3]],float)
        chunks=se.surface_samples(pts,np.array([[0,1,2],[3,4,5]]),[np.zeros(3)],.3,.2)
        cloud=se.reduce_pts(chunks,.05)
        self.assertTrue(np.all(cloud[:,2]==0) and len(cloud)>3)
        self.assertIsNone(se.local_tree(np.ones(3)*4,[cloud],.2))

    def test_direction_order_does_not_reverse_glue(self):
        def chain(q):
            T=np.eye(4)
            T[:3,3]=q[:3]
            return [T]
        arm=SimpleNamespace(mount=np.eye(4),physical_tip=np.zeros(3),
            virtual_extension_m=.05,spray_axis=np.array([0.,0.,1.]),
            axis_bounds=np.array([[-1.,1.]]*7),transforms=chain,
            process_point=lambda q:(q[:3]+np.array([0.,0.,.05]),))
        pts=np.array([[0.,0.,0.],[.1,.2,.03],[.2,.3,.1]])
        options=[dict(R=np.eye(3),tool='A',cost=0.)]
        arms={'left':{'A':arm},'right':{'B':arm}}
        init={'left':np.zeros(7)}
        run=lambda live:list(se.projected_curves(pts,options,arms,init,available=lambda:live))
        self.assertEqual(run(False),[])
        result=run(True)
        self.assertEqual([r['reverse_search'] for r in result],[True,False])
        for r in result:
            self.assertFalse(r['accepted'])
            self.assertEqual(r['robot_id'],'left')
            np.testing.assert_allclose(np.array(r['q7'])[:,:3]+[0,0,.05],pts,atol=1e-6)
        pts[-1,0]=1.5
        self.assertFalse(run(True))
