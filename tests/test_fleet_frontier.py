from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import glueplan
import numpy as np

B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys,"path",[str(B),*sys.path]):
    from paper_cooperative_runtime import untried_frontier
    import generate_remaining_process_modes
    import paper_cold_modes
    from cross_side_constraint import CrossSidePolicy


def robot(y, bounds):
    matrix=np.eye(4)
    matrix[:3,3]=[2.,y,0.]
    return dict(world_from_base_zero_m=matrix.tolist(), initial_q7=[sum(bounds)/2]+[0.]*6,
                fixed_rail_interval_m=bounds,e1_world_displacement_per_m=[-1.,0.,0.])


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.arms={'a':robot(-2.,[0.,2.]), 'b':robot(2.,[0.,2.]),'c':robot(-2.,[-2.,0.])}
        self.points={'old':[[1.,.5,0.]], 'other':[[1.,-.5,0.]],
                     'same':[[1.02,.51,.01]],'far':[[3.,.8,0.]]}
        self.policy=CrossSidePolicy().to_dict()

    def probe(self,candidates,served,owners):
        return untried_frontier(self.points,self.arms,self.policy,set(candidates),set(served),owners)

    def test_online_rank_only_changes_unreserved_probe(self):
        self.points['remote']=[[1.9,.51,.01]]
        args=(self.points,self.arms,self.policy,{'same','remote'},{'old'},{'old':'a'})
        changed=untried_frontier(*args,first_scores={'same':.1,'remote':.9})
        self.assertEqual((changed['prior_choice'],changed['task']),('same','remote'))
        self.assertFalse(changed['assignment_created'])
        reserved=untried_frontier(*args,spread_probe=True,first_scores={'same':.9,'remote':.1})
        self.assertEqual(reserved['task'],'remote')

    def test_spread_on_reserved_turn_uses_actual_rail_direction_and_span(self):
        self.points['remote']=[[1.9,.51,.01]]
        args=(self.points,self.arms,self.policy,{'same','remote'},{'old'},{'old':'a'})
        self.assertEqual(untried_frontier(*args)['task'],'same')
        probe=untried_frontier(*args,spread_probe=True)
        self.assertEqual(probe['task'],'remote')
        self.assertAlmostEqual(probe['axial_probe_gap_fraction'],.45)
        self.assertFalse(probe['assignment_created'])

    def test_first_probe_prefers_untried_eligible_side(self):
        p=self.probe(['other','same'],['old'],{'old':'a'})
        self.assertEqual((p['task'],p['estimated_region_robot']),('other','b'))
        self.assertFalse(p['assignment_created'])

    def test_distinct_rails_and_changed_extent(self):
        p=self.probe(['same','far'],['old'],{'old':'a'})
        self.assertEqual(p['estimated_region_robot'],'c')
        self.arms['c']=robot(-2.,[-6.,-5.])
        p=self.probe(['same','far'],['old'],{'old':'a'})
        self.assertEqual(p['task'],'same')
        self.assertTrue(p['used_endpoint_distance'])

    def test_prior_failures_count_as_probes_not_valid_anchors(self):
        p=self.probe(['other','same'],['old'],{})
        self.assertEqual(p['estimated_region_robot'],'b')
        self.assertFalse(p['used_endpoint_distance'])
        self.assertEqual(p['previous_probes_by_region'],dict(a=1,b=0,c=0))

    def test_no_evidence_has_no_tie_breaker(self):
        self.assertIsNone(self.probe(['same','far'],[],{}))

    def test_transfer_ranks_only_unserved_allowed_arms(self):
        from types import SimpleNamespace
        self.points['match']=[[1.,-.9,0.]]
        mode=dict(robot_id='a',task_id='old',tool_symbol='port',mode_id='mode',
                  body_self_verified=True,whole_process_reachable=True,process=dict(q7=[[0.]*7]))
        arm=SimpleNamespace(axes=np.array([[0.,0.,1.]]*6),pivots=np.zeros((6,3)),
            limits_rad=np.array([[-3.,3.]]*6),
            process_point=lambda q:(np.array([2.-q[0],-.9,0.]),None))
        self.assertEqual(self.probe(['match','other'],['old'],{'old':'a'})['task'],'other')
        p=untried_frontier(self.points,self.arms,self.policy,{'match','other'},{'old'},{'old':'a'},
                           modes=[mode],arm_for=lambda robot,tool:arm)
        self.assertEqual((p['task'],p['estimated_region_robot']),('match','b'))
        self.assertAlmostEqual(p['transfer_residual_m'],0.)
        self.assertFalse(p['assignment_created'])
        retry=untried_frontier(self.points,self.arms,self.policy,{'match','other'},{'old','match'},
            {'old':'a'},modes=[mode],arm_for=lambda robot,tool:arm,tool_probes={})
        self.assertEqual(retry['task'],'match')
        self.assertTrue(retry['first_swept_probe_after_prior_attempt'])
        repeat=untried_frontier(self.points,self.arms,self.policy,{'match','other'},{'old','match'},
            {'old':'a'},modes=[mode],arm_for=lambda robot,tool:arm,tool_probes={'match':'b'})
        self.assertEqual(repeat['task'],'other')

