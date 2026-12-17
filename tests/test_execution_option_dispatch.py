"""Run the optimization dispatcher through the admitted-batch continuation."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import ExitStack
import json,sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class ExecutionOptionDispatchTests(unittest.TestCase):
    def test_spatial_and_assignment_domains_each_receive_a_fresh_call(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import paper_cooperative_runtime as runtime
            import current_verified_playback as playback
            import publish_current_execution as publish
            import sdk_candidate_expansion as expansion
            import sdk_air_refinement as air
            for air_history,previous_stage,pending_kind in ((h,s,p)for h in(None,dict(changed=False,geometry_queries=20))
                                               for s in('air_paths','joint_timing')for p in(None,'numeric','closed_loop')):
                with self.subTest(air_history=air_history,previous_stage=previous_stage,pending_kind=pending_kind),TemporaryDirectory()as tmp,ExitStack()as stack:
                    folder=Path(tmp);components=dict(run_id='commands',assignment_id='allocation',
                        missing_connections=[],robot_chains={'arm_a':[], 'arm_b':[]})
                    clock=dict(Cmax_s=100.,clock_sha256='complete_clock',profile_id='profile')
                    execution=dict(common_clock=clock,execution_component_run_id='commands')
                    pair=dict(status='pair_schedule_complete',pair_schedule_verified=True,
                        selected_clock_sha256='complete_clock',selected_pair_result=dict(all_pairs_checked=True,checked_pairs=6))
                    static=dict(status='complete',execution_component_run_id='commands')
                    publication=dict(clock=clock,pair_result_sha256=runtime.fingerprint(pair),binding=dict(
                        execution_component_run_id='commands',allocation_assignment_id='allocation',
                        static_result_sha256=runtime.fingerprint(static)))
                    (folder/'publication.json').write_text(json.dumps(publication))
                    result=dict(assignments=[{}],requested_task_ids=[],covered_task_ids=[],settings={},
                        optimization_last_stage=previous_stage,initial_geometry_queries_this_call=0,
                        cycle_optimization=dict(status='incumbent_retained'))
                    if pending_kind=='closed_loop':
                        result['closed_loop_assignment_feedback']=dict(search_status='pending')
                    elif pending_kind=='numeric':
                        result['numeric_candidate_feedback']=dict(status='pending_optimization')
                    if air_history is not None:result['air_refinement_feedback']=air_history
                    station=SimpleNamespace(paper_physical_components={},scenario=SimpleNamespace(
                        profile=SimpleNamespace(robot_ids=('arm_a','arm_b'))))
                    strategy=object();geometry=object();budget={}
                    calls=[]
                    dispatch=[]
                    def expand(*args,**kwargs):
                        dispatch.append('expand')
                        calls.append((args,kwargs))
                        return dict(candidate_set_changed=False,status='candidate_search_pending',geometry_queries=7)
                    stack.enter_context(patch.object(runtime,'execution_components',return_value=components))
                    stack.enter_context(patch.object(runtime,'_same_assignment_incumbent',return_value=dict(execution=execution,pair_result=pair)))
                    stack.enter_context(patch.object(runtime,'read',side_effect=lambda p:static if p.name=='selected_static_receipt.json'else components))
                    stack.enter_context(patch.object(runtime,'_optimization_remaining',return_value=60.))
                    stack.enter_context(patch.object(runtime,'expected_pair_checks',return_value=6))
                    stack.enter_context(patch.object(playback,'component_command_fingerprint',return_value='commands'))
                    stack.enter_context(patch.object(playback,'CurrentVerifiedPlayback',return_value=SimpleNamespace(load=lambda **kwargs:publication)))
                    stack.enter_context(patch.object(publish,'prepare_publication'))
                    stack.enter_context(patch.object(expansion,'expand_current_options',side_effect=expand))
                    def resume(kind,*args,**kwargs):
                        dispatch.append(kind)
                        self.assertEqual(dispatch[0],'expand')
                        return None
                    pending=stack.enter_context(patch.object(runtime,'challenge_verified_assignment',
                        side_effect=lambda *a,**k:resume('closed_loop',*a,**k)))
                    numeric=stack.enter_context(patch.object(runtime,'challenge_numeric_assignment',
                        side_effect=lambda *a,**k:resume('numeric',*a,**k)))
                    refinement=stack.enter_context(patch.object(air,'refine_current_cycle',return_value=dict(checkpoint='after_expansion')))
                    if previous_stage=='air_paths' and air_history:
                        result['return_probe_clock']='previous_clock'
                        stack.enter_context(patch.object(air,'critical_return_arm',return_value='arm_a'))
                    station.verified_clock_cache={str(folder/'publication.json'):(10,publication)}
                    actual=runtime._optimize_cycle(station,dict(planning_algorithm_id=runtime.ID,seam_ids=[]),result,
                        {},[],[],[],folder,lambda _:None,operation_started=0.,geometry_source=geometry,
                        optimization_budget=budget,mode_strategy=strategy)
                    self.assertFalse(station.verified_clock_cache)
                    if previous_stage=='air_paths':
                        self.assertEqual(len(calls),1)
                        self.assertIs(calls[0][1]['mode_strategy'],strategy)
                        self.assertIs(calls[0][0][5],geometry)
                        self.assertEqual(result['execution_candidate_expansion']['status'],'candidate_search_pending')
                        self.assertEqual(result['new_geometry_queries'],7)
                        self.assertEqual(result['optimization_last_stage'],'execution_options')
                        self.assertEqual(dispatch,['expand']+([]if pending_kind is None else[pending_kind]))
                    else:
                        self.assertEqual(calls,[])
                        self.assertEqual(result['optimization_last_stage'],'air_paths')
                        self.assertEqual(pending.call_count,0)
                        self.assertEqual(numeric.call_count,0)
                    self.assertEqual(actual,dict(checkpoint='after_expansion'))
                    self.assertEqual(refinement.call_count,1)
                    self.assertEqual(budget['makespan_bound'],dict(task_ids=[],Cmax_s=100.))
                    self.assertEqual(runtime._optimization_makespan_bound(budget,dict(covered_task_ids=[])),100.)
                    # The scalar objective cannot reject a different-coverage
                    # descendant or be mistaken for a geometry certificate.
                    self.assertIsNone(runtime._optimization_makespan_bound(budget,dict(covered_task_ids=['additional_curve'])))

if __name__=='__main__':unittest.main()
