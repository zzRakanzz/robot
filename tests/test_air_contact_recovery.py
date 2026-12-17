from copy import deepcopy
from pathlib import Path
import unittest
from glueplan._engine.workspace.abb_planner_release.backend.air_contact_recovery import splice_recovered_span
from glueplan._engine.workspace.abb_planner_release.backend.feedback_ranker import FeedbackRanker
import glueplan
import sys
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json

class AirContactRecoveryTests(unittest.TestCase):
    def test_failed_shortcut_dispatches_to_kernel_and_preserves_wait_nodes(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        path,_=self.fixture();original=deepcopy(path);persisted=[]
        station=SimpleNamespace(paper_physical_components={'test_scene':'analytic_empty'},
            scenario=SimpleNamespace(profile=SimpleNamespace(to_dict=lambda:dict(
                profile_id='arbitrary_profile',robots={'arbitrary_arm':dict(world_from_base_zero_m=[0,0,0])}))))
        callbacks=SimpleNamespace(limits=[[-5,5]]*2,speeds=[1.,1.],resolution=[.01,.01],
            observe=lambda q:dict(q7=q,valid=True),edge_check=lambda a,b,**kw:dict(
                valid=True,duration_s=.1,sampled_q7=[a,b],sampled_time_s=[0.,.1],timing_certificate={}),
            part_transforms_at=lambda *args:{},tcp_at=lambda q:q,contact_models=lambda _:[],
            budget=lambda:True,air_speed_m_s=1.,retained_contact_models=[],
            persist=lambda:persisted.append(True),new_queries=lambda:2)
        components=dict(robot_chains={'arbitrary_arm':[dict(task_id='curve',incoming_air_path=path)]},final_exits=[])
        execution=dict(common_clock=dict(original_events=[dict(robot_id='arbitrary_arm',event_code='EXECUTION_END',time_s=30.)]),
            start_delays_s={'arbitrary_arm':2.},air_node_waits_s={'arbitrary_arm':{'air:arbitrary_arm:curve':{'1':.5,'2':.7,'3':.8}}})
        proposal=dict(changed=False,changes=[],searches=[dict(robot_id='arbitrary_arm',operation_id='air:arbitrary_arm:curve',
            task_id='curve',role='incoming_air',tested_edges=[dict(first_node=1,last_node=3,
                projected_time_saving_s=7.,evidence=dict(status='actual_collision_or_clearance'))])])
        source=SimpleNamespace(geometry_module=SimpleNamespace(NUMERICAL_GUARD_M=0.))
        with TemporaryDirectory()as folder,patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_contact_recovery import recover_failed_air_span
            from time import perf_counter
            with patch('paper_air_feedback.connection_callbacks',return_value=callbacks)as factory,patch(
                'paper_air_feedback._physical_tool_groups',return_value={'port':'same_rigid_tool'}):
                answer=recover_failed_air_span(station,components,execution,proposal,source,[],Path(folder),lambda _:None,
                    deadline_s=perf_counter()+5.,motion_settings=dict(rail_speed_m_s=.2,air_speed_m_s=.5))
                self.assertEqual(factory.call_args.kwargs['motion_settings'],dict(rail_speed_m_s=.2,air_speed_m_s=.5))
                factory.reset_mock()
                cached=recover_failed_air_span(station,components,execution,proposal,source,[],Path(folder),lambda _:None,
                    deadline_s=perf_counter()+5.,motion_settings=dict(rail_speed_m_s=.2,air_speed_m_s=.5))
                self.assertEqual(factory.call_count,0);self.assertTrue(cached['changed'])
                self.assertEqual(cached['geometry_queries'],0)
                self.assertTrue(cached['full_common_clock_repair_required'])
                receipt=Path(answer['checkpoint']).with_name('driver.json')
                receipt.with_name('candidate.json').unlink()
                prior=json.loads(receipt.read_text());prior.update(completed_paths=[],reverse_frontiers_exhausted=True,
                    initial_frontiers_exhausted=True);receipt.write_text(json.dumps(prior))
                factory.reset_mock()
                again=recover_failed_air_span(station,components,execution,proposal,source,[],Path(folder),lambda _:None,
                    deadline_s=perf_counter()+5.,motion_settings=dict(rail_speed_m_s=.2,air_speed_m_s=.5))
                self.assertEqual(factory.call_count,0)
                self.assertEqual(again['status'],'finite_recovery_spans_exhausted')
                self.assertFalse(again['proven_unreachable'])
        self.assertTrue(answer['changed']);self.assertTrue(persisted)
        self.assertEqual(answer['geometry_queries'],2)
        self.assertEqual(answer['released_scheduler_waits_s'],{'2':.7})
        self.assertTrue(answer['full_common_clock_repair_required'])
        self.assertEqual(proposal['air_node_waits_s']['arbitrary_arm']['air:arbitrary_arm:curve'],{'1':.5,'2':.8})
        self.assertEqual(proposal['components']['start_delay_hints_s'],[execution['start_delays_s']])
        self.assertFalse(proposal['changes'][0]['path']['accepted'])
        self.assertFalse(proposal['changes'][0]['path']['body_self_verified'])
        self.assertEqual(path,original)

    def test_actual_connection_kernel_returns_a_shorter_unadmitted_path(self):
        from glueplan._engine.workspace.abb_planner_release.backend.air_contact_recovery import plan_contact_air_span
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        path,_=self.fixture();queries=[]
        def edge(a,b,**kwargs):
            queries.append((a,b))
            return dict(valid=True,duration_s=.1,sampled_q7=[a,b],sampled_time_s=[0.,.1],timing_certificate={})
        callbacks=SimpleNamespace(limits=[[-5,5]]*2,speeds=[1.,1.],resolution=[.01,.01],
            observe=lambda q:dict(q7=q,valid=True),edge_check=edge,
            part_transforms_at=lambda *args:{},tcp_at=lambda q:q,contact_models=lambda _:[],
            budget=lambda:True,air_speed_m_s=1.,retained_contact_models=[])
        ranker=FeedbackRanker(root/'neural_feedback/air_feedback_ranker.npz')
        path['tool_symbols']=['port','port','angled','angled','angled']
        with patch.object(sys,'path',[str(root),*sys.path]):
            answer=plan_contact_air_span(path,1,3,robot_id='arbitrary_arm',profile_id='test',physical_scene='analytic_empty',
                callbacks=callbacks,physical_tool_symbols=['port','angled'],ranker=ranker,required_separation_m=.005)
        self.assertTrue(queries)
        self.assertTrue(answer['candidates'])
        self.assertLess(answer['candidates'][0]['time_s'][-1],path['time_s'][-1])
        self.assertEqual(answer['candidates'][0]['tool_symbols'][-1],'angled')
        self.assertFalse(answer['joint_verified']);self.assertFalse(answer['accepted'])

    def fixture(self):
        path=dict(proposal_id='original',q7=[[0,0],[1,0],[2,1],[3,0],[4,0]],
                  time_s=[0.,2.,6.,10.,12.],tool_symbol='port',glue_on=[False]*5)
        recovered=dict(q7=[[1,0],[1.5,-.5],[3,0]],time_s=[0.,1.,3.],tool_symbols=['port']*3)
        return path,recovered

    def test_new_pose_splice_retains_endpoints_and_wait_mapping(self):
        path,recovered=self.fixture();before=deepcopy(path)
        result=splice_recovered_span(path,1,3,recovered,protected_indices=[0,1,3,4])
        self.assertEqual(result['q7'][2],[1.5,-.5])
        self.assertEqual(result['q7'][0],path['q7'][0]);self.assertEqual(result['q7'][-1],path['q7'][-1])
        self.assertEqual(result['time_s'],[0.,2.,3.,5.,7.])
        self.assertEqual(result['source_node_indices'],[0,1,None,3,4])
        self.assertFalse(result['accepted']);self.assertFalse(result['body_self_verified'])
        self.assertNotEqual(result['proposal_id'],path['proposal_id']);self.assertEqual(path,before)

    def test_wait_tool_and_process_boundaries_cannot_be_removed(self):
        path,recovered=self.fixture()
        with self.assertRaises(ValueError):splice_recovered_span(path,1,3,recovered,protected_indices=[2])
        path['tool_symbols']=['port','port','other','port','port']
        with self.assertRaises(ValueError):splice_recovered_span(path,1,3,recovered)
        path.pop('tool_symbols');path['glue_on'][2]=True
        with self.assertRaises(ValueError):splice_recovered_span(path,1,3,recovered)

    def test_longer_or_wrong_directed_recovery_cannot_replace_span(self):
        path,recovered=self.fixture();recovered['time_s']=[0.,4.,9.]
        self.assertIsNone(splice_recovered_span(path,1,3,recovered))
        recovered['q7'].reverse()
        with self.assertRaises(ValueError):splice_recovered_span(path,1,3,recovered)

    def test_outlet_selection_may_move_only_with_same_physical_assembly(self):
        path,recovered=self.fixture();path['tool_symbols']=['port','port','angled','angled','angled']
        recovered['tool_symbols']=['port','port','angled']
        with self.assertRaises(ValueError):splice_recovered_span(path,1,3,recovered)
        answer=splice_recovered_span(path,1,3,recovered,physical_tool_symbols=['port','angled'])
        self.assertEqual(answer['tool_symbols'],['port','port','port','angled','angled'])
        self.assertEqual(len(answer['nozzle_selection_events']),1)
        switch=answer['nozzle_selection_events'][0]
        self.assertEqual(switch['time_s'],5.);self.assertFalse(switch['gun_on'])
        self.assertFalse(answer['body_self_verified'])

    def test_shared_neural_ordering_preserves_all_actions_and_ineligible_slots(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        ranker=FeedbackRanker(root/'neural_feedback/air_feedback_ranker.npz')
        for count in(2,7,10):
            request=dict(axis_limits=[[-2.,2.]]*count,axis_resolution=[.01]*count,axis_speeds=[1.]*count)
            predictions=[dict(eligible=True,kind='contact',q7=[v]*count,selected_constraint_jacobians=[])for v in(.02,-.01,.05)]
            predictions.insert(1,dict(eligible=False,kind='held_slot'))
            before=deepcopy(predictions)
            ordered,receipt=ranker.rank_actions(request,[0.]*count,[1.]*count,predictions)
            self.assertIs(ordered[1],predictions[1]);self.assertEqual(len(ordered),len(predictions))
            self.assertEqual({id(p)for p in ordered},{id(p)for p in predictions})
            self.assertEqual(receipt['inference_calls'],3);self.assertTrue(receipt['all_candidates_retained'])
            self.assertFalse(receipt['physical_acceptance_claimed']);self.assertEqual(predictions,before)

if __name__=='__main__':unittest.main()
