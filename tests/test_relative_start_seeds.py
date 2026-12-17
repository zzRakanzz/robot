"""Local transfer must remain independent of robot names and source rail coordinates."""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),str(B.parents[1]/'realistic_station_20261104'),*sys.path]):
    from paper_cold_modes import relative_start_seeds


class RelativeStartTests(unittest.TestCase):
    def setUp(self):
        def base(x,y):
            b=np.eye(4)
            b[:2,3]=[x,y]
            return dict(initial_q7=[.3]+[0.]*6,world_from_base_zero_m=b.tolist(),
                        e1_world_displacement_per_m=[-1.,0.,0.],fixed_rail_interval_m=[0.,1.])
        self.robots={'A':base(-1.,-1.),'B':base(1.,1.),'C':base(1.,-1.)}
        self.arms={}
        for key in self.robots:
            self.arms[key]=SimpleNamespace(axes=np.array([[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]]),
                pivots=np.zeros((6,3)),limits_rad=np.array([[-3.,3.]]*6),
                process_point=lambda q:(np.array([1.-q[0],q[2],q[3]]),None))
        self.mode=dict(robot_id='A',task_id='old',tool_symbol='port',mode_id='mode',
                       body_self_verified=True,whole_process_reachable=True,
                       process=dict(q7=[[24.,1.,.1,.2,.3,.5,.6],[22.,1.,.5,.7,.6,.8,1.]]))
        self.points=[[.2,.1,.2],[2.,.4,.8]]
    def solve(self):
        return relative_start_seeds([self.mode],[dict(robot_id=r)for r in ('B','C')],
            self.robots,self.points,'next',lambda r,t:self.arms[r],0.)
    def test_local_axial_directions_and_rail_projection(self):
        original=deepcopy(self.mode)
        hints=self.solve()
        np.testing.assert_allclose(hints['B']['port']['q7'],[.8,-1.,.1,.2,-.3,.5,-.6])
        np.testing.assert_allclose(hints['C']['port']['q7'],[.8,1.,.1,.2,.3,.5,.6])
        self.assertFalse(hints['B']['port']['geometry_inherited'])
        self.assertEqual(self.mode,original)
    def test_changed_rail_cannot_cross_midpoint(self):
        self.robots['B']['fixed_rail_interval_m']=[0.,.4]
        hint=self.solve()['B']['port']
        self.assertAlmostEqual(hint['predicted_error_m'],.4)
        self.assertAlmostEqual(hint['q7'][0],.4)
    def test_no_inheritance_from_failed_or_same_process(self):
        self.mode['whole_process_reachable']=False
        self.assertFalse(self.solve())
        self.mode.update(whole_process_reachable=True,task_id='next')
        self.assertFalse(self.solve())
    def test_mismatched_chain_or_joint_limit(self):
        self.arms['B'].pivots[3,2]=1.
        self.arms['C'].limits_rad[0,1]=.8
        self.assertFalse(self.solve())
    def test_reverse_initialization_preserves_input_order(self):
        self.points.reverse()
        points=deepcopy(self.points)
        self.assertEqual(self.solve()['B']['port']['entry_source_u'],1.)
        self.assertEqual(points,self.points)

