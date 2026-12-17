from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan
import numpy as np

B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys, "path", [str(B), *sys.path]):
    from curve_mode_planner import entry_contact_direction, tangent_entry_seed, CurveModePlanner


class EntryTangentTests(unittest.TestCase):
    def setUp(self):
        self.J = np.eye(3,7)
        self.J[1,4] = 1.
        self.arm = SimpleNamespace(point_and_jacobian=lambda q:(self.J@q, np.ones(3), self.J, np.zeros_like(self.J)),
                                   process_point=lambda q:(self.J@q, np.ones(3)))
        self.q = np.zeros(7)
        self.target = np.array([0.001,0.005,0.])
        self.lower,self.upper = -np.ones(7),np.ones(7)
        self.column = dict(gradient=[0.,-1.,0.,0.,0.,0.,0.],gap_m=.0004,required_m=.001,pair=['link','panel'])
        self.feedback = dict(linear_constraints=[self.column],radius_q7=[.05]*7)

    def direction(self,status="point_geometry_passed"):
        return entry_contact_direction(dict(status=status,iterations=[dict(feedback=self.feedback)]),self.q)

    def seed(self,previous=None):
        return tangent_entry_seed(self.arm, self.q if previous is None else previous, self.target,
                                  self.lower,self.upper,self.direction(), np.ones(7))

    def test_displace_in_redundant_direction_without_changing_tip(self):
        proposal=self.seed()
        self.assertLess(proposal[1],0.)
        np.testing.assert_allclose(self.J@proposal,self.target,atol=1e-8)

    def test_expired_normal_and_moving_distal_wrist(self):
        q=self.q.copy()
        q[1]=.10
        self.assertIsNone(self.seed(q))
        q[1]=0.
        q[6]=.10
        self.assertIsNotNone(self.seed(q))

    def test_no_unchecked_or_inactive_contact(self):
        self.assertIsNone(self.direction("search_budget_pending"))
        self.column["gap_m"]=.003
        self.assertIsNone(self.direction())
        self.assertIsNone(self.seed())

    def test_singular_and_rail_out_of_range(self):
        self.upper[0]=.0001
        self.assertIsNone(self.seed())
        self.upper[0]=1.
        self.J[1,4]=0.
        self.assertIsNone(self.seed())

    def test_reject_predicted_point_when_cad_blocks_it(self):
        seen=[]
        def blocked(q):
            seen.append(q)
            return dict(valid=False,observation_id=len(seen))
        planner=SimpleNamespace(rail_speed=1.,velocity_limits=np.ones(6))
        result=CurveModePlanner._solve_point_target(planner,self.arm,self.target,np.ones(3),
                self.q,self.lower,self.upper,0.,axis_soft_weight=.0001,validity_callback=blocked,
                budget_available=lambda:True,repair_nullspace=False,contact_constraints_callback=None,
                initial_guess=self.seed())
        self.assertFalse(result['raw_initial_guess']['accepted_without_nonlinear_ik'])
        self.assertEqual(result['reason'],'point_follow_body_or_self_clearance')
        self.assertGreaterEqual(len(seen),2)

