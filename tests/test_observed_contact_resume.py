from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan
import numpy as np

B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys, "path", [str(B), *sys.path]):
    from curve_mode_planner import CurveModePlanner, _bind_observed_contact


class ObservedContactResumeTests(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(physical_scene='body', source_u=.35)
        self.state = dict(policy='unfinished_fixed_point_contact_repair/v1', context=self.ctx,
                          q7=[0.]*7, observation_id=1, physical_scene='body',
                          whole_state_accepted=False, warm_seed_source={})
        self.work = dict(context=self.ctx.copy(), workflow_key='workflow',
                         retained_trust_scale=5.513370714971266e-05, retained_q7=[0.]*7,
                         terminal_status='finite_contact_revisions_exhausted',
                         completed_revisions_lower_bound=16, count_is_exact=True,
                         pending_merit_trial=None, retained_feedback=None,
                         last_completed_revision=None, accepted_improvement=None)
        self.queries = 0

    def solve(self):
        def measure(q):
            self.queries += 1
            return dict(q7=q.tolist(), valid=False, physical_scene='body', observation_id=7)
        return CurveModePlanner._solve_point_target(
            SimpleNamespace(rail_speed=.35, velocity_limits=np.ones(6)),
            SimpleNamespace(process_point=lambda q:(np.zeros(3), np.ones(3))),
            np.zeros(3), np.array([0.,0.,1.]), np.zeros(7), -np.ones(7), np.ones(7), 0.,
            axis_soft_weight=.0001, validity_callback=measure, budget_available=None,
            repair_nullspace=True, contact_constraints_callback=None,
            saved_search_state=self.state, search_context=self.ctx,
            search_provenance=dict(point_workflow='workflow'))

    def test_exhausted_rechecks_without_new_allowance(self):
        _bind_observed_contact(self.state, self.work)
        result = self.solve()
        self.assertEqual(self.queries, 1)
        self.assertEqual(result['reason'], 'point_follow_body_or_self_clearance')
        repair = result['contact_guided_repair']
        self.assertEqual(repair['initial_trust_scale'], self.work['retained_trust_scale'])
        self.assertEqual(repair['completed_revisions_before'], 16)
        self.assertEqual(repair['status'], 'finite_contact_revisions_exhausted')
        self.assertFalse(repair['iterations'])

    def test_incomplete_work_keeps_its_budget_and_own_copy(self):
        self.work.update(terminal_status=None, completed_revisions_lower_bound=5)
        _bind_observed_contact(self.state, self.work)
        self.assertEqual(self.solve()['contact_guided_repair']['completed_revisions_before'], 5)
        self.assertIsNone(self.work['terminal_status'])

    def test_changed_target_starts_new_contact_stage(self):
        self.work['context']['source_u'] = .40
        _bind_observed_contact(self.state, self.work)
        self.assertTrue(self.state['contact_stage_not_started'])
        self.assertNotIn('contact_revision_work', self.state)
        repair = self.solve()['contact_guided_repair']
        self.assertEqual(repair['initial_trust_scale'], 1.)
        self.assertEqual(repair['completed_revisions_before'], 0)

    def test_stalled_zero_step_can_be_reported(self):
        self.work.update(terminal_status='contact_point_projection_stalled', retained_trust_scale=0.)
        _bind_observed_contact(self.state, self.work)
        self.assertEqual(self.solve()['contact_guided_repair']['status'], 'contact_point_projection_stalled')

    def test_inconsistent_basis_still_rejected(self):
        for key, value in [('retained_q7', [.1]*7), ('workflow_key','other')]:
            with self.subTest(key=key):
                _bind_observed_contact(self.state, dict(self.work, **{key:value}))
                with self.assertRaisesRegex(ValueError, 'actual current basis'):
                    self.solve()

    def test_invalid_active_radius_rejected(self):
        for radius in [0., -1., float('nan'), float('inf')]:
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                _bind_observed_contact(self.state, dict(self.work, retained_trust_scale=radius, terminal_status=None))
