"""The nozzle field is only an initialization prior for the point solver."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import glueplan
from scipy.spatial.transform import Rotation

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),str(B.parents[1]/'realistic_station_20261104'),*sys.path]):
    import paper_cold_modes as cold


class SweptToolTests(unittest.TestCase):
    def test_curve_affects_field_and_common_translation_is_irrelevant(self):
        def field(shift,via):
            pts=np.array([[0.,0.,0.],via,[.08,0.,0.]])+shift
            tri=np.array([[.04,.08,.1],[.041,.08,.1],[.04,.081,.1]])+shift
            bucket=NS(lo=tri.min(0),hi=tri.max(0),vertices=tri,faces=np.array([[0,1,2]]),face_ids=[0])
            return cold.path_obstacles(NS(vehicle=[bucket]),pts,extent=.25,pitch=.01)
        a,step,n=field(0.,[.04,.08,0.])
        b,_,_=field([2.72,-13.01,3.07],[.04,.08,0.])
        c,_,_=field(0.,[.04,0.,0.])
        np.testing.assert_allclose(a,b)
        self.assertEqual(a[n,n,n+10],0.)
        self.assertGreater(c[n,n,n+10],.07)

    def test_angular_search_moves_body_away_from_obstacles(self):
        arm=NS(physical_tip=np.zeros(3),spray_axis=np.array([0.,0.,1.]),virtual_extension_m=.05)
        idx=np.indices((81,81,81))-40
        field=(np.sqrt(idx[0]**2+idx[1]**2)*.01,.01,40)
        cloud=np.array([[0.,0.,-.1],[0.,0.,-.2]])
        initial,ranked=cold.clearance_directions(field,cloud,arm,np.eye(3))
        self.assertGreater(initial,.9)
        self.assertLess(ranked[0][0],.001)
        self.assertTrue(np.isfinite(ranked[0][1]).all())

    def test_new_port_uses_one_extension_and_obeys_receiver_rail(self):
        def tool(q):
            T=np.eye(4)
            T[0,3]=q[0]
            T[:3,:3]=Rotation.from_rotvec(q[1:4]).as_matrix()
            return T
        arm=NS(physical_tip=np.array([.012,0.,0.]),spray_axis=np.array([1.,0.,0.]),
            virtual_extension_m=.05,rail_bounds=(0.,.8),limits_rad=np.array([[-1.,1.]]*6),tool=tool)
        q0=np.zeros(7)
        q,err,_=cold.recover_tool_pose(arm,q0,np.array([.562,0.,0.]),np.eye(3))
        self.assertAlmostEqual(q[0],.50,places=4)
        self.assertLess(err,.00001)
        q,err,_=cold.recover_tool_pose(arm,q,np.array([1.,0.,0.]),np.eye(3))
        self.assertLessEqual(q[0],.8)
        self.assertGreater(err,.1)

    def test_empty_budget_does_not_load_body(self):
        self.assertEqual(cold.guide_tool(None,[[0,0,0]],'s',{},dict(B={}),[],0,float("inf")),[])

    def test_geometric_prior_never_overrules_link_collision(self):
        arm=NS(tool=lambda q:np.eye(4),process_point=lambda q:(np.array([0.,0.,0.]),))
        q=np.zeros(7)
        tpl=(np.array([1.,0.,0.]),1.,[0.,1.],
             [(dict(robot_id='donor',task_id='other',tool_symbol='a',mode_id='prior'),0,q,np.zeros(3),False)])
        checks=[]
        def check(robot,port,q):
            checks.append(port)
            return dict(valid=False,body_scenarios=[dict(pair=['link','body'])])
        geo=NS(arm=lambda *args:arm,ensure_body=lambda:None,check_static=check,
               full_geometry=NS(parts=[None]))
        hints={'receiver':{'a':dict(q7=q.tolist())}}
        with patch.object(cold,'surface_points',return_value=None),patch.object(cold,'path_obstacles',return_value=None), \
                patch.object(cold,'clearance_directions',return_value=(.5,[(.01,np.ones(3))])), \
                patch.object(cold,'recover_tool_pose',return_value=(q,.0001,0.)):
            report=cold.guide_tool(geo,[[0,0,0],[1,0,0]],'next',{'receiver':tpl},hints,['b','c'],1,float('inf'))
        self.assertEqual(checks,['b'])
        self.assertFalse(report[0]['valid'])
        self.assertEqual(list(hints['receiver']),['a'])

    def test_other_end_first_does_not_reverse_the_source_curve(self):
        arm=NS(tool=lambda q:np.eye(4),process_point=lambda q:(np.zeros(3),))
        q=np.zeros(7)
        tpl=(np.array([1.,0.,0.]),1.,[0.,1.],
             [(dict(robot_id='donor',task_id='other',tool_symbol='a',mode_id='prior'),0,q,np.zeros(3),False)])
        checks=[]
        def check(robot,port,q):
            checks.append(q[0])
            return dict(valid=len(checks)!=2,body_scenarios=[])
        geo=NS(arm=lambda *args:arm,ensure_body=lambda:None,check_static=check,
               full_geometry=NS(parts=[None]))
        hints={'receiver':{}}
        points=np.array([[0.,0.,0.],[.2,0.,0.]])
        with patch.object(cold,'surface_points',return_value=None),patch.object(cold,'path_obstacles',return_value=None), \
                patch.object(cold,'clearance_directions',return_value=(.5,[(.01,np.ones(3))])), \
                patch.object(cold,'recover_tool_pose',side_effect=lambda arm,q,p,R,*,wrist:(q,.0001,0.)):
            report=cold.guide_tool(geo,points,'next',{'receiver':tpl},hints,['b'],4,float('inf'))
        self.assertEqual(checks,[0.,0.,.2,.2])
        np.testing.assert_array_equal(points,[[0.,0.,0.],[.2,0.,0.]])
        self.assertEqual(hints['receiver']['b']['entry_source_u'],1.)
        self.assertTrue(hints['receiver']['b']['both_endpoints_checked'])
        self.assertNotIn('geometry_verified',hints['receiver']['b'])

