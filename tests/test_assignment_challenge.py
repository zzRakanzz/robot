"""Qualified local plans can be challenged without inheriting their proof."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,sys,tempfile,unittest
import glueplan

sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
import paper_cooperative_runtime as runtime
import paper_temporal_feedback
import paper_closed_loop_shared
sys.path.pop(0)


def fixture():
    parent=dict(run_id='parent',assignment_id='allocation_a',planning_profile_id='profile',constraint={'rail':'fixed'},
        covered_task_ids=['curve'],covered_count=1,accepted=True,joint_verified=True,replay_ready=True,
        makespan_s=20.,selected_feasible_Cmax_s=20.,new_geometry_queries=0,
        verified_playback={'motion_overlap':{'glue_on':{'all_robot_s':1.,'at_least_two_s':2.}}})
    child=deepcopy(parent);child.update(run_id='child',assignment_id='allocation_b',makespan_s=12.,
        status='proposal',accepted=False,joint_verified=False,replay_ready=False)
    master=dict(robot_chains={'arm':[dict(task_id='curve',mode_id='mode_b',transfer={'path_available':True,'path_id':'entry'})]},
        pending_final_exits=[dict(path_id='exit')],estimated_complete_cycle_makespan_s=12.)
    return parent,child,master


class AssignmentChallengeTests(unittest.TestCase):
    def test_unverified_reassignment_runs_planning_instead_of_optimizing_a_missing_clock(self):
        parent,child,master=fixture()
        with tempfile.TemporaryDirectory()as td:
            root=Path(td);folder=root/'paper_closed_loop/parent';folder.mkdir(parents=True)
            other=root/'paper_closed_loop/child';other.mkdir()
            (other/'master.json').write_text(json.dumps(master))
            station=SimpleNamespace(results_dir=root)
            choice=dict(choice_id='actual_conflict',task_id='curve',kind='alternative_mode')
            def plan_child(station,request,*args,**kwargs):
                if request['action']!='paper_continue':
                    raise ValueError('An unverified child has no clock to optimize')
                self.assertEqual(request['paper_run_id'],'child')
                self.assertEqual(request['assignment_id'],'allocation_b')
                return child
            with patch.object(paper_closed_loop_shared,'plan',return_value=child), \
                 patch.object(paper_temporal_feedback,'repair_choices',return_value=[choice]), \
                 patch.object(paper_temporal_feedback,'successor_rejection',return_value=None), \
                 patch.object(runtime,'continue_plan',side_effect=plan_child):
                answer=runtime.repair_temporal_assignment(station,dict(action='paper_optimize_cycle'),
                    parent,{},[],{},folder,lambda _:None,
                    optimization_budget={'wall_s':60.,'deadline_s':None})
            self.assertEqual(answer['run_id'],'child')
            self.assertFalse(answer['joint_verified'])
            self.assertTrue(parent['joint_verified'])

    def run_challenge(self,kind):
        parent,child,master=fixture();before=deepcopy(parent)
        if kind=='changed_scene':child['constraint']={'rail':'different'}
        if kind.startswith('equal_'):
            child['makespan_s']=master['estimated_complete_cycle_makespan_s']=parent['makespan_s']
            child['verified_playback']['motion_overlap']['glue_on']['all_robot_s']=5.
        if kind=='longer_estimate':master['estimated_complete_cycle_makespan_s']=21.
        qualified=deepcopy(child)
        complete=kind in('complete','equal_complete')
        qualified.update(accepted=complete,joint_verified=complete,replay_ready=complete,status='checked')
        with tempfile.TemporaryDirectory()as td:
            root=Path(td);folder=root/'paper_closed_loop/parent';folder.mkdir(parents=True)
            other=root/'paper_closed_loop/child';other.mkdir()
            (other/'master.json').write_text(json.dumps(master))
            station=SimpleNamespace(results_dir=root,scenario=SimpleNamespace(profile=SimpleNamespace(robot_ids=['arm'])))
            request=dict(planning_algorithm_id=runtime.ID)
            with patch.object(runtime,'continue_plan',return_value=qualified)as check, \
                 patch.object(runtime,'_publish_selected_incumbent',side_effect=AssertionError('local proof must remain local')):
                result=runtime.challenge_numeric_assignment(station,request,parent,{},[],[],[],folder,lambda _:None,
                    operation_started=0.,geometry_source=None,optimization_budget={'wall_s':60.,'deadline_s':None},
                    proposed_result=child)
                return result,before,check.call_count

    def test_locally_verified_parent_supports_fully_checked_successor(self):
        result,_,calls=self.run_challenge('complete')
        self.assertEqual(calls,1);self.assertEqual(result['run_id'],'child')
        self.assertEqual(result['makespan_s'],12.);self.assertTrue(result['joint_verified'])

    def test_shorter_but_unverified_successor_preserves_feasible_parent(self):
        result,before,calls=self.run_challenge('pending')
        self.assertEqual(calls,1);self.assertEqual(result['run_id'],'parent')
        self.assertEqual(result['verified_playback'],before['verified_playback'])
        self.assertEqual(result['makespan_s'],20.);self.assertTrue(result['joint_verified'])
        self.assertFalse(result['numeric_candidate_feedback']['successor_joint_verified'])

    def test_changed_rail_or_scene_does_not_enter_execution(self):
        result,_,calls=self.run_challenge('changed_scene')
        self.assertIsNone(result);self.assertEqual(calls,0)

    def test_equal_completion_with_checked_extra_processing_overlap_is_admitted(self):
        result,_,calls=self.run_challenge('equal_complete')
        self.assertEqual(calls,1);self.assertEqual(result['run_id'],'child')
        self.assertEqual(result['makespan_s'],20.)
        self.assertEqual(result['verified_playback']['motion_overlap']['glue_on']['all_robot_s'],5.)
        self.assertTrue(result['joint_verified'])

    def test_equal_completion_without_joint_verification_cannot_replace_parent(self):
        result,before,calls=self.run_challenge('equal_pending')
        self.assertEqual(calls,1);self.assertEqual(result['run_id'],'parent')
        self.assertEqual(result['verified_playback'],before['verified_playback'])

    def test_longer_equal_coverage_estimate_is_pruned_before_joint_check(self):
        result,_,calls=self.run_challenge('longer_estimate')
        self.assertIsNone(result);self.assertEqual(calls,0)
