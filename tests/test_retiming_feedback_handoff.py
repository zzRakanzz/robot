"""Retiming conflicts remain actionable after a new full clock is admitted."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json, sys, tempfile, unittest
import glueplan
sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
import paper_cooperative_runtime as runtime
import reservation_progress_feedback as feedback
import compose_current_execution as composition
sys.path.pop(0)


def case():
    robots=('a','b');q=[0.]*7
    chains={r:[dict(task_id='t'+r,mode_id='m'+r,tool_symbol='tool')]for r in robots}
    targets={r:dict(task_id='t'+r,mode_id='m'+r,tool_symbol='tool',duration_s=2.,process_start_s=5.)for r in robots}
    components=dict(run_id='run',assignment_id='assignment',profile_id='profile',scenario_id='car',
        robot_chains=chains,final_exits={},start_delay_hints_s=[dict(a=0.,b=0.)],
        start_delay_hint_sources=[dict(type='numeric_processing_overlap',selected_tasks=targets)])
    context=dict(schema='processing_feedback_input_context/v1',execution_component_run_id='run',assignment_id='assignment',
        profile_id='profile',scenario_id='car',physical_components_sha256='physical',
        original_commands_sha256=runtime.fingerprint(dict(robot_chains=chains,final_exits={})))
    nodes=[dict(time_s=t,q7=q,tool_symbol='tool',glue_on=False,owner_id='entry',phase='approach')for t in(0.,3.,10.)]
    execution=dict(command_chains={r:dict(original_clock_nodes=nodes,completion_time_s=10.)for r in robots},
        original_events=[dict(robot_id=r,seam_id='t'+r,event_code=code,time_s=t,sequence=i*2+j)
            for i,r in enumerate(robots)for j,(code,t)in enumerate((('DISPENSE_START',5.),('DISPENSE_END',7.)))])
    witness=dict(time_s=3.,robot_a='a',robot_b='b',state_a=dict(q7=q,tool_symbol='tool'),state_b=dict(q7=q,tool_symbol='tool'))
    trial=dict(candidate_index=0,Cmax_s=10.,start_delays_s=dict(a=0.,b=0.),air_node_waits_s={},
        clock_sha256='failed',phase='start_delay_hint',pair_result=dict(status='conflict',witness=witness),
        repair_source=dict(start_delay_hint_index=0),processing_overlap=dict(all_robots_processing_s=2.),
        target_processing_alignment=dict(relative_start_times_preserved=True))
    return components,context,execution,trial,SimpleNamespace(robot_ids=robots)


def write_attempt(folder,components,context,trial):
    p=folder/'cycle_optimization/air_refinement/attempt_000';p.mkdir(parents=True)
    for name,data in [('input_context',dict(binding=context)),('execution_components',components),('candidate_000',trial)]:
        (p/(name+'.json')).write_text(json.dumps(data),encoding='utf-8')


class RetimingFeedbackHandoffTests(unittest.TestCase):
    def test_multiple_processing_windows_are_compared_by_their_total(self):
        components,context,execution,trial,profile=case()
        for r in profile.robot_ids:
            components['robot_chains'][r].append(dict(task_id='second'+r,mode_id='second_mode'+r,tool_symbol='tool'))
            execution['command_chains'][r]['completion_time_s']=12.
            execution['original_events'].extend(dict(robot_id=r,seam_id='second'+r,event_code=code,
                time_s=t,sequence=10+len(execution['original_events'])+j)
                for j,(code,t)in enumerate((('DISPENSE_START',8.),('DISPENSE_END',9.))))
        trial['Cmax_s']=12.;trial['processing_overlap']['all_robots_processing_s']=3.
        with patch.object(feedback,'compose_execution',return_value=execution):
            seed=feedback.select_processing_feedback_seed(components,dict(trials=[trial]),minimum_overlap_s=2.5,
                incumbent_Cmax_s=12.,prefer_shorter_cycle=True,profile=profile)
        self.assertIsNotNone(seed)
        self.assertEqual(seed['selected_tasks']['a']['duration_s'],2.)
        self.assertFalse(seed['acceptance_inherited'])

    def test_equal_cycle_higher_overlap_failure_can_enter_the_existing_repair(self):
        components,context,execution,trial,profile=case()
        with patch.object(feedback,'compose_execution',return_value=execution):
            seed=feedback.select_processing_feedback_seed(components,dict(trials=[trial]),
                minimum_overlap_s=1.,incumbent_Cmax_s=10.,prefer_shorter_cycle=True,profile=profile)
            self.assertIsNotNone(seed)
            self.assertFalse(seed['acceptance_inherited'])
            self.assertEqual(seed['trial']['pair_result']['status'],'conflict')
            trial['Cmax_s']=10.1
            self.assertIsNone(feedback.select_processing_feedback_seed(components,dict(trials=[trial]),
                minimum_overlap_s=1.,incumbent_Cmax_s=10.,prefer_shorter_cycle=True,profile=profile))

    def load(self,folder,context,profile):
        return runtime._air_refinement_processing_seeds(folder,context,profile,
            minimum_overlap_s=1.,incumbent_Cmax_s=12.,prefer_shorter_cycle=True)

    def test_failed_retiming_reaches_the_existing_seed_and_current_command_checks(self):
        components,context,execution,trial,profile=case()
        with tempfile.TemporaryDirectory()as td,patch.object(feedback,'compose_execution',return_value=execution), \
                patch.object(composition,'compose_execution',return_value=execution):
            folder=Path(td);write_attempt(folder,components,context,trial)
            sources=self.load(folder,context,profile)
            self.assertEqual(len(sources),1)
            seed=runtime._current_processing_feedback_seed(components,profile,sources[0],
                minimum_overlap_s=1.,incumbent_Cmax_s=12.,prefer_shorter_cycle=True)
        self.assertIsNotNone(seed);self.assertFalse(seed['acceptance_inherited'])
        self.assertEqual(seed['trial']['pair_result']['witness'],trial['pair_result']['witness'])
        self.assertEqual(seed['selected_tasks']['a']['seed_process_start_s'],5.)
        self.assertEqual(seed['source'],'saved_actual_air_retiming_counterexample')

    def test_changed_body_profile_or_commands_do_not_reuse_the_failure(self):
        components,context,execution,trial,profile=case()
        with tempfile.TemporaryDirectory()as td,patch.object(feedback,'compose_execution',return_value=execution)as compose:
            folder=Path(td);write_attempt(folder,components,context,trial)
            for key in ('physical_components_sha256','profile_id','original_commands_sha256'):
                changed=dict(context);changed[key]='different'
                self.assertEqual(self.load(folder,changed,profile),[])
            compose.assert_not_called()

    def test_changed_path_under_the_same_manifest_does_not_reuse_the_failure(self):
        components,context,execution,trial,profile=case()
        components['robot_chains']['a'][0]['mode_id']='changed'
        with tempfile.TemporaryDirectory()as td:
            folder=Path(td);write_attempt(folder,components,context,trial)
            self.assertEqual(self.load(folder,context,profile),[])

    def test_old_witness_pose_must_match_current_commands(self):
        components,context,execution,trial,profile=case()
        trial['pair_result']['witness']['state_a']['q7']=[1.]*7
        with tempfile.TemporaryDirectory()as td,patch.object(feedback,'compose_execution',return_value=execution):
            folder=Path(td);write_attempt(folder,components,context,trial)
            self.assertEqual(self.load(folder,context,profile),[])


if __name__=='__main__':unittest.main()
