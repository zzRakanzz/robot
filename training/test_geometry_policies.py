"""Training/inference parity and label isolation; requires the training extra."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,unittest
import numpy as np
import torch
import train_geometry_policies as training

def human_row():
    return dict(split='train',group_id='one_complete_route_family',features=dict(
        curve_points_normalized=[[0.,0.,0.],[.1,.2,0.],[.3,.2,.1]],
        candidates=[dict(tip_m=[0.,0.,0.],axis_unit=[0.,0.,1.]),dict(tip_m=[0.,.01,.02],axis_unit=[0.,1.,1.])]),
        preference=dict(label_mask=True,chosen_indices=[1],semantics='human_demonstrated_preference_not_feasibility'),
        direction_label_version=training.LABEL_VERSION,direction_labels=dict(
            approach=dict(label_mask=True,label=dict(cos_to_curve_tangent=.8,log_length_ratio=-.2)),
            retreat=dict(label_mask=False,label=None)))

def contact_features(axes):
    return dict(source_q7=[0.]*axes,target_q7=[.1]*axes,axis_limits=[[-1.,1.]]*axes,
        axis_resolution=[.01]*axes,axis_speeds=[1.]*axes,prediction=dict(q7=[.02]*axes,
            selected_constraint_jacobians=[dict(gradient=[.03]*axes,gap_m=.0015,required_m=.001,
                body_shift_m=0.,activated_only_by_lookahead=False)]))

class GeometryPolicyTrainingTests(unittest.TestCase):
    def test_outlet_weights_follow_geometry_after_permutation(self):
        a=human_row()
        b=deepcopy(a)
        b['features']['candidates'].reverse()
        c=deepcopy(b)
        c['preference']['chosen_indices']=[0]
        rows=[training.encode_labeled(x,'human_strategy') for x in (a,b,c)]
        training.balance_tools(rows)
        self.assertEqual([r['weight'] for r in rows],[.75,1.5,.75])

    def test_deployed_human_weights_match_torch_model_for_variable_candidate_sets(self):
        ranker=training.ToolDirectionRanker(training.BACKEND/'neural_feedback/tool_direction_ranker.npz')
        model=training.HumanStrategyNetwork();model.load_state_dict({k:torch.from_numpy(v)for k,v in ranker.weights.items()})
        self.assertEqual(sum(p.numel()for p in model.parameters()),7941)
        for count in(1,3,5):
            row=human_row();row['features']['candidates']=[dict(tip_m=[.01*i,0.,0.],axis_unit=[0.,float(i),1.])for i in range(count)]
            encoded=training.encode_row(row)
            with torch.no_grad():actual=model(tuple(torch.from_numpy(v)for v in encoded)).numpy()
            np.testing.assert_allclose(actual,ranker.predict_raw(row),atol=2e-5,rtol=0.)

    def test_deployed_contact_weights_match_torch_model_for_variable_axis_counts(self):
        ranker=training.FeedbackRanker(training.BACKEND/'neural_feedback/air_feedback_ranker.npz')
        model=training.ContactActionNetwork();model.load_state_dict({k:torch.from_numpy(v)for k,v in ranker.weights.items()})
        self.assertEqual(sum(p.numel()for p in model.parameters()),30305)
        for axes in(2,7,9):
            features=contact_features(axes);encoded=training.encode_action(**features)
            with torch.no_grad():actual=float(torch.sigmoid(model(tuple(torch.from_numpy(v)for v in encoded))[0]-ranker.class_logit_shift))
            self.assertAlmostEqual(actual,ranker.predict(features)['ordering_score'],delta=2e-5)

    def test_a_route_family_cannot_cross_training_and_evaluation(self):
        with TemporaryDirectory()as tmp:
            path=Path(tmp)/'split.jsonl';a=human_row();b=deepcopy(a);b['split']='evaluation'
            path.write_text(json.dumps(a)+'\n'+json.dumps(b)+'\n')
            with self.assertRaisesRegex(ValueError,'crosses fixed split'):training.read_metadata(path)

    def test_unknown_feedback_and_unselected_direction_labels_are_not_negatives(self):
        self.assertIsNone(training.encode_labeled(dict(labels=dict(edge_valid=None)),'contact_action'))
        row=human_row();row['preference']['label_mask']=False
        self.assertIsNone(training.encode_labeled(row,'human_strategy'))
        row=human_row();row['preference']['chosen_indices']=[0,1]
        encoded=training.encode_labeled(row,'human_strategy')
        self.assertFalse(encoded['direction_mask'].any())
        raw=torch.tensor([[0.,100.,100.,100.,100.],[1.,-100.,-100.,-100.,-100.]],requires_grad=True)
        loss=training.human_batch_loss([raw],[encoded]);loss.backward()
        self.assertTrue(torch.equal(raw.grad[:,1:],torch.zeros_like(raw.grad[:,1:])))

    def test_encoder_ignores_source_task_and_robot_identifiers(self):
        a=human_row();b=deepcopy(a)
        a['audit']=dict(task_id='source_a',robot_id='arm_a');b['audit']=dict(task_id='other_vehicle_route',robot_id='arm_z')
        for x,y in zip(training.encode_row(a),training.encode_row(b)):np.testing.assert_array_equal(x,y)

    def test_numeric_training_import_does_not_load_physics_or_desktop(self):
        self.assertNotIn('fcl',sys.modules);self.assertNotIn('geometry',sys.modules)

if __name__=='__main__':unittest.main()
