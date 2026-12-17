import unittest
from glueplan._engine.workspace.abb_planner_release.backend.lookahead_contact_activation import select_contact_constraints


class SupportTests(unittest.TestCase):
    def evaluate(self,bank,required=()):
        return select_contact_constraints(bank,[0.,0.],[.01,.01],[[-1.,1.]]*2,[.004,.01],
            lambda m,q:q[0],raw_required_m=.001,
            history_plane_policy='nearest_per_entity_feature_shift',current_action_model_indices=required)

    def test_boundary_tie_and_required_history_index(self):
        bank=[dict(reference_q7=[q,0.],pair=['tool','body'],required_local_separation_m=.001)
              for q in (.064,-.064,.064000001)]
        result=self.evaluate(bank)
        self.assertEqual(result['locally_supported_before_grouping'],2)
        self.assertEqual(result['retained_history_representative_count'],1)
        audit=result['audit']
        self.assertFalse(audit[0]['retained_group_representative'])
        self.assertTrue(audit[1]['retained_group_representative'])
        self.assertEqual(audit[2]['excluded_reason'],'outside_original_local_q_support')
        self.assertTrue(self.evaluate(bank,[0])['audit'][0]['retained_group_representative'])

    def test_empty_history(self):
        self.assertEqual(self.evaluate([])['audit'],[])
