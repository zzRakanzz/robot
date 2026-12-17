"""Observed learning records from the real numerical connection kernels."""
from copy import deepcopy
from pathlib import Path
import sys,unittest
from tempfile import TemporaryDirectory
import json
import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(B))
from contact_learning_feedback import action_snapshot,observed_action,training_rows,retain_action_feedback
from reverse_multi_frontier_connection import connect_reverse_frontiers,FRONTIER_SERVICE_POLICY,COLLISION_FEEDBACK_POLICY
from multi_frontier_connection import connect_multiple_frontiers


class ContactLearningFeedbackTests(unittest.TestCase):
    def fixture(self,n=3):
        source=[0.]*n;target=[1.]+[0.]*(n-1)
        request=dict(robot_id='arbitrary_arm',tool_symbol='arbitrary_port',profile_id='analytic_profile',physical_scene='analytic_box',
            axis_limits=[[-2.,2.]]*n,axis_resolution=[.01]*n,axis_speeds=[1.]*n,
            air_speed_m_s=1.,proposal_required_separation_m=.01,retained_contact_models=[],
            registered_initial_q7=source,maximum_frontier_expansions=10,
            frontier_service_policy_id=FRONTIER_SERVICE_POLICY,collision_feedback_policy_id=COLLISION_FEEDBACK_POLICY)
        prediction=dict(kind='test_action',q7=[.08]+[0.]*(n-1),selected_constraint_jacobians=[])
        return request,source,target,prediction

    def test_prequery_snapshot_does_not_include_later_observation_or_mutation(self):
        request,source,target,prediction=self.fixture()
        snapshot=action_snapshot(request,source,target,prediction,search_side='initial',node_id='n',revision=1)
        prediction['q7'][0]=1.5;request['axis_limits'][0][0]=-9.
        event=observed_action(snapshot,dict(valid=False,reason='actual_collision',witness={'postquery_only':'secret'}),pending=False)
        self.assertEqual(event['features']['prediction']['q7'][0],.08)
        self.assertEqual(event['features']['axis_limits'][0][0],-2.)
        self.assertFalse(event['labels']['edge_valid']);self.assertTrue(event['label_mask']['edge_valid'])
        self.assertNotIn('witness',event['features']);self.assertNotIn('valid',event['features'])
        self.assertFalse(event['complete_connection_claimed'])

    def test_pending_and_unqueried_actions_never_become_negative_training_rows(self):
        request,source,target,prediction=self.fixture()
        snapshot=action_snapshot(request,source,target,prediction,search_side='reverse',node_id='n',revision=0)
        unknown=observed_action(snapshot,dict(valid=False,reason='budget_pending'),pending=True)
        self.assertIsNone(unknown['labels']['edge_valid'])
        rows,summary=training_rows([unknown]);self.assertEqual(rows,[]);self.assertEqual(summary['unresolved_actions'],1)
        complete=observed_action(snapshot,dict(valid=True,duration_s=.1),pending=False)
        rows,summary=training_rows([unknown,complete,unknown,complete])
        self.assertEqual(len(rows),1);self.assertEqual(summary['unresolved_actions'],0)
        self.assertEqual(rows[0]['observation']['directed_query_order'],'source_to_candidate')
        opposite=observed_action(snapshot,dict(valid=False,reason='actual_collision'),pending=False)
        with self.assertRaisesRegex(ValueError,'Contradictory'):training_rows([complete,opposite])
        retained={}
        for row in (unknown,complete,unknown,complete):retain_action_feedback(retained,row)
        self.assertEqual(list(retained.values()),[complete])
        with self.assertRaisesRegex(ValueError,'Contradictory'):retain_action_feedback(retained,opposite)

    def run_kernel(self,side,n,pending_action=False):
        request,source,target,_=self.fixture(n)
        calls=[];events=[]
        def edge(a,b,**_):
            # Independent finite-segment samples of a 2-D obstacle extrusion.
            samples=np.linspace(a,b,101)
            hit=next((q for q in samples if .4<=q[0]<=.6 and abs(q[1])<=.1),None)
            valid=hit is None
            duration=max(.01,max(abs(x-y)for x,y in zip(a,b)))
            proof=dict(valid=valid,duration_s=duration,
                sampled_q7=samples.tolist(),sampled_time_s=np.linspace(0.,duration,101).tolist(),timing_certificate={})
            if hit is not None:proof.update(reason='actual_collision',witness=dict(pair=['point','box'],q7=hit.tolist()))
            if pending_action and calls:proof=dict(valid=False,reason='budget_pending',duration_s=.1)
            calls.append((deepcopy(a),deepcopy(b),deepcopy(proof)))
            return proof
        common=dict(observe=lambda q:dict(q7=q,valid=True),edge_check=edge,contact_models=lambda _:[],
            contact_value=lambda *_:0.,tcp_at=lambda q:[q[0],q[1],0.],budget_available=lambda:len(calls)<30,
            on_record=events.append,maximum_selection_rounds=1)
        if side=='initial':
            request.update(target_q7=target,seed_frontiers=[dict(seed_id='s',q7=source,
                initial_path_cost_s=0.,initial_path_reference=dict(q7=[source],time_s=[0.]))])
            connect_multiple_frontiers(request,**common)
        else:
            request.update(seed_frontiers=[dict(seed_id='s',q7=target,tail_path_cost_s=0.,
                target_tail_path=dict(q7=[target],time_s=[0.]))],initial_frontier_targets=[dict(
                frontier_id='f',q7=source,initial_path_cost_s=0.,registered_initial_path=dict(q7=[source],time_s=[0.]))])
            connect_reverse_frontiers(request,preferred_frontier_pair=None,**common)
        feedback=[e for e in events if e.get('stage')=='contact_action_learning_feedback']
        self.assertTrue(feedback,(side,n,len(calls)))
        for row in feedback:
            self.assertEqual(row['action']['search_side'],side)
            self.assertEqual(row['physical']['robot_id'],'arbitrary_arm')
            features=row['features']
            matching=[p for a,b,p in calls if a==features['source_q7']and b==features['prediction']['q7']]
            self.assertTrue(matching)
            if row['label_mask']['edge_valid']:
                self.assertEqual(row['labels']['edge_valid'],matching[-1]['valid'])
            else:self.assertIsNone(row['labels']['edge_valid'])
        return feedback

    def test_forward_and_reverse_actual_kernels_record_completed_edges(self):
        for side in ('initial','reverse'):
            for n in (2,3,7):
                with self.subTest(side=side,axes=n):
                    feedback=self.run_kernel(side,n)
                    self.assertTrue(any(r['label_mask']['edge_valid']for r in feedback))

    def test_both_actual_kernels_keep_budget_pending_unlabelled(self):
        for side in ('initial','reverse'):
            with self.subTest(side=side):
                feedback=self.run_kernel(side,3,pending_action=True)
                self.assertTrue(any(r['outcome']=='pending'for r in feedback))
                rows,_=training_rows(feedback);self.assertEqual(rows,[])

    def test_driver_resume_retains_old_feedback_and_public_export_is_trainable(self):
        from component_connection_feedback import plan_component_connection
        from glueplan.learning import export_contact_action_feedback
        request,source,target,_=self.fixture(3)
        calls=[]
        def edge(a,b,**_):
            samples=np.linspace(a,b,101);duration=max(.01,max(abs(x-y)for x,y in zip(a,b)))
            hit=next((q for q in samples if .4<=q[0]<=.6 and abs(q[1])<=.1),None)
            proof=dict(valid=hit is None,duration_s=duration,sampled_q7=samples.tolist(),
                sampled_time_s=np.linspace(0.,duration,101).tolist(),timing_certificate={})
            if hit is not None:proof.update(reason='actual_collision',witness=dict(pair=['point','box'],q7=hit.tolist()))
            calls.append((a,b));return proof
        request.update(bridge_id='test_bridge',source_q7=source,target_q7=target,
            source_task_id='initial',target_task_id='curve',
            source_tool_symbol='arbitrary_port',target_tool_symbol='arbitrary_port')
        params=dict(frontier_records=[dict(q7=source,registered_initial_path=dict(q7=[source],time_s=[0.]))],
            axis_limits=request['axis_limits'],axis_speeds=request['axis_speeds'],axis_resolution=request['axis_resolution'],
            physical_tool_symbols=['arbitrary_port'],observe=lambda q:dict(q7=q,valid=True),edge_check=edge,
            part_transforms_at=lambda *_:{},tcp_at=lambda q:[q[0],q[1],0.],contact_models=lambda _:[],
            air_speed_m_s=1.,proposal_required_separation_m=.01,maximum_frontier_expansions=1)
        first=plan_component_connection([],request,budget=lambda:True,**params)
        self.assertIsNotNone(first['resume_checkpoint']);self.assertTrue(first['learning_feedback'])
        count=len(calls)
        second=plan_component_connection([],request,budget=lambda:False,resume_checkpoint=first['resume_checkpoint'],**params)
        self.assertEqual(len(calls),count)
        self.assertEqual(second['learning_feedback'],first['learning_feedback'])
        self.assertEqual(second['resume_checkpoint']['learning_feedback'],first['learning_feedback'])
        observed,summary=training_rows(second['learning_feedback']);self.assertTrue(observed)
        with TemporaryDirectory()as root:
            exported=export_contact_action_feedback(second,destination=Path(root)/'feedback',
                case_id='analytic_workpiece/whole_transfer',split='evaluation')
            data=[json.loads(s)for s in Path(exported['path']).read_text('utf-8').splitlines()]
            self.assertEqual(len(data),len(observed));self.assertEqual(len(calls),count)
            self.assertTrue(all(r['split']=='evaluation'for r in data))
            self.assertTrue(all(r['case_id']=='analytic_workpiece/whole_transfer'for r in data))
            self.assertTrue(all(type(r['labels']['edge_valid'])is bool for r in data))
            self.assertFalse(exported['complete_route_or_common_clock_claimed'])
            with self.assertRaises(FileExistsError):export_contact_action_feedback(second,destination=Path(root)/'feedback',case_id='case')


if __name__=='__main__':unittest.main()
