"""A new sequence can use reservation repair without borrowing old acceptance."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,tempfile,unittest
import glueplan

sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
import reservation_progress_feedback as m
import sdk_arrival_feedback
import schedule_current_execution
import paper_cooperative_runtime as runtime
import temporal_reservation_policy
sys.path.pop(0)


class FirstCandidateSettings(unittest.TestCase):
    def test_preparation_forwards_rank_policy_and_connected_anchors(self):
        backend=str(Path(runtime.__file__).parent)
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys,'path',[backend,*sys.path]), \
             patch.object(runtime,'StationGeometrySource'),patch.object(runtime,'_pool',return_value=([],)), \
             patch('current_initial_geometry.verify_initial_state',return_value=dict(passed=True,reused_same_initial_geometry=True)), \
             patch.object(runtime,'prepare_pending_routes') as prepare:
            station=SimpleNamespace(results_dir=Path(tmp),paper_physical_components={})
            prepare.return_value=dict(geometry_queries=0,
                generated=dict(generated_mode_count=0,connected_mode_count=0),
                connections=dict(initial_connected_task_gain=0))
            for enabled in (True,False):
                proposal=dict(planning_profile_id='p',scenario_id='s',constraint={},
                    settings=dict(online_connection_rank=enabled),requested_task_ids=['a','b'],
                    unresolved_task_ids=['b'])
                runtime.prepare_before_assignment(station,proposal,lambda _:None)
                state=prepare.call_args.args[1]
                self.assertEqual(state['settings'],proposal['settings'])
                self.assertEqual(state['covered_task_ids'],['a'])


def fixture():
    robots=('a','b');q=[0.]*7
    nodes={r:[dict(time_s=0.,q7=q,tool_symbol='tool',glue_on=False,owner_id='entry',phase='approach')]
        for r in robots}
    events=[]
    for r in robots:
        for code,at in(('DISPENSE_START',5.),('DISPENSE_END',6.)):
            events.append(dict(robot_id=r,seam_id='t'+r,event_code=code,time_s=at,sequence=len(events)))
        events.append(dict(robot_id=r,event_code='EXECUTION_END',time_s=9.,sequence=len(events)))
    clock=dict(original_events=events,Cmax_s=9.,clock_sha256='candidate',profile_id='profile',robot_ids=list(robots),
        rows=[dict(time_s=t,robots={r:dict(q7=q)for r in robots})for t in(0.,5.,6.,9.)])
    execution=dict(common_clock=clock,command_chains={r:dict(original_clock_nodes=nodes[r])for r in robots},
        original_events=events,start_delays_s={r:0. for r in robots},air_node_waits_s={},execution_component_run_id='run')
    witness=dict(time_s=3.,robot_a='a',robot_b='b',state_a=dict(q7=q,tool_symbol='tool'),state_b=dict(q7=q,tool_symbol='tool'))
    trial=dict(pair_result=dict(status='conflict',witness=witness),start_delays_s={r:0. for r in robots},
        air_node_waits_s={},clock_sha256='source')
    components=dict(robot_chains={r:[dict(task_id='t'+r)]for r in robots},run_id='run')
    targets={r:dict(task_id='t'+r)for r in robots}
    oracle=SimpleNamespace(queries=0,reused=0,results={})
    return components,SimpleNamespace(robot_ids=robots,profile_id='profile'),oracle,trial,targets,execution


class ColdProcessingFeedbackTests(unittest.TestCase):
    def test_unfinished_new_sequence_never_inherits_an_accepted_clock(self):
        components,profile,oracle,trial,targets,execution=fixture()
        with patch.object(m,'compose_execution',return_value=execution):
            result=m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
                selected_tasks=targets,makespan_bound_s=12.,max_candidates=0)
        self.assertIsNone(result['selected_execution'])
        self.assertFalse(result['pair_schedule_verified']);self.assertFalse(result['accepted'])
        self.assertFalse(result['reservation_progress_feedback']['incumbent_retained'])
        self.assertFalse(result['reservation_progress_feedback']['same_input_incumbent_available'])

    def test_cold_sequence_requires_full_pair_check_after_local_clearance(self):
        components,profile,oracle,trial,targets,execution=fixture()
        proposal=dict(start_delays_s=trial['start_delays_s'],air_node_waits_s={},
            repair_source=dict(yielding_robot='a',actual_parent_clock_sha256='source'))
        screens=[dict(status='screen_clear',all_pairs_checked=False,checked_pairs=4),
            dict(status='sampled_pair_clear',all_pairs_checked=True,checked_pairs=4)]
        with patch.object(m,'compose_execution',return_value=execution), \
                patch.object(sdk_arrival_feedback,'arrival_feedback_proposals',return_value=[]), \
                patch.object(m,'balanced_proposed_repairs',return_value=[proposal]), \
                patch.object(m,'reject_hold_conflicts',return_value={'status':'hold_screen_clear'}), \
                patch.object(schedule_current_execution,'check_pairs',side_effect=screens)as check:
            result=m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
                selected_tasks=targets,makespan_bound_s=12.,max_candidates=1)
        self.assertEqual(check.call_count,2)
        self.assertTrue(result['pair_schedule_verified']);self.assertIs(result['selected_execution'],execution)
        self.assertFalse(result['accepted']);self.assertTrue(result['static_sampling_completion_required'])

    def test_missing_completion_bound_does_not_start_geometry(self):
        components,profile,oracle,trial,targets,_=fixture()
        with self.assertRaises(ValueError):m.schedule_reserved_processing_feedback(components,profile,oracle,
            seed_trial=trial,selected_tasks=targets,max_candidates=0)

    def test_existing_same_input_incumbent_still_returns_unchanged(self):
        components,profile,oracle,trial,targets,execution=fixture()
        proof=dict(status='pair_schedule_complete',pair_schedule_verified=True,
            selected_clock_sha256='candidate',selected_pair_result=dict(all_pairs_checked=True,checked_pairs=4))
        with patch.object(m,'compose_execution',return_value=execution):
            result=m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
                selected_tasks=targets,incumbent=dict(execution=execution,pair_result=proof),max_candidates=0)
        self.assertIs(result['selected_execution'],execution)
        self.assertTrue(result['reservation_progress_feedback']['incumbent_retained'])

    @patch.object(sys,'path',[str(Path(runtime.__file__).parent),*sys.path])
    def test_ordinary_runtime_services_a_new_sequence_without_a_clock(self):
        components,profile,oracle,trial,targets,_=fixture()
        components['start_delay_hint_sources']=[dict(selected_tasks=targets)]
        result=dict(run_id='run',covered_task_ids=['ta','tb'])
        history=dict(branch_attempts={},hold_screens=[],previous_trials=[],arrival_checks=[],
            candidate_sources=[],pending_hold_checkpoint=None,pending_seed_source=None)
        seed=dict(trial=trial,selected_tasks=targets,choice_id='actual_source',
            start_delay_hint_index=0,selection_policy='longest_actual_prefix')
        answer=dict(status='pair_schedule_pending',pair_schedule_verified=False,
            selected_execution=None,trials=[],processing_goal_met=False,
            reservation_progress_feedback=dict(end_reason='finite_feedback_frontier_exhausted',pending_hold_checkpoint=None))
        station=SimpleNamespace(scenario=SimpleNamespace(profile=profile))
        budget=dict(wall_s=60.,deadline_s=None,makespan_bound=dict(task_ids=['ta','tb'],Cmax_s=12.))
        with tempfile.TemporaryDirectory()as td, \
                patch.object(runtime,'_processing_feedback_context',return_value={}), \
                patch.object(runtime,'_processing_feedback_history',return_value=history), \
                patch.object(m,'select_processing_feedback_seed',return_value=seed), \
                patch.object(m,'schedule_reserved_processing_feedback',return_value=answer)as repair:
            actual,serviced=runtime._schedule_processing_window_feedback(station,
                dict(planning_algorithm_id=runtime.ID),result,components,
                dict(selected_execution=None,trials=[]),Path(td),lambda _:None,
                oracle=oracle,on_record=lambda _:None,optimization_budget=budget,assignment_deadline_s=None)
        self.assertTrue(serviced);self.assertIs(actual,answer)
        self.assertIsNone(repair.call_args.kwargs['incumbent'])
        self.assertEqual(repair.call_args.kwargs['makespan_bound_s'],12.)
        self.assertIsNone(actual['selected_execution']);self.assertFalse(actual['pair_schedule_verified'])


if __name__=='__main__':unittest.main()
