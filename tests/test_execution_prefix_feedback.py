"""Qualified free-motion prefixes must reach the allocation feedback consumer."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import ExitStack
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class ExecutionPrefixFeedbackTests(unittest.TestCase):
    def test_new_air_edges_trigger_connectivity_refresh_without_fabricating_along_mode(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import sdk_candidate_expansion as expansion
            import paper_closed_loop_shared as shared
            import paper_cold_modes as cold
            import cross_side_constraint as ownership
            import paper_cooperative_runtime as runtime
            for new_edge in(False,True):
                with self.subTest(new_edge=new_edge),TemporaryDirectory()as tmp,ExitStack()as stack:
                    station=SimpleNamespace(scenario=SimpleNamespace(profile=SimpleNamespace(
                        to_dict=lambda:dict(robots={'a':{},'b':{}}))),paper_physical_components={})
                    existing=[dict(task_id='curve',robot_id='a',mode_id='along_a')]
                    choice=dict(task_id='curve',target_robot_id='b',current_robot_id='a')
                    pool=(existing,[],None,None,dict(policy='current'),{'curve':[[0,0,0]]},{'a':{},'b':{}})
                    stack.enter_context(patch.object(shared,'_pool',return_value=pool))
                    stack.enter_context(patch.object(ownership,'evaluate_owner',return_value=dict(allowed=True)))
                    stack.enter_context(patch.object(expansion,'execution_reach_screen',return_value=({}, {}, {})))
                    stack.enter_context(patch.object(expansion,'select_execution_expansions',return_value=[choice]))
                    stack.enter_context(patch.object(runtime,'_optimization_remaining',return_value=40.))
                    stack.enter_context(patch.object(cold,'user_provider',side_effect=[
                        dict(paths=[]),dict(paths=[dict(air_path_id='checked_prefix')]if new_edge else[])]))
                    stack.enter_context(patch.object(cold,'generate_missing_modes',return_value=dict(
                        geometry_queries=3,initial_geometry_queries=2,generated_mode_count=0)))
                    connected=stack.enter_context(patch.object(runtime,'connection_feedback_rounds'))
                    result=expansion.expand_current_options(station,{}, {},
                        dict(common_clock=dict(clock_sha256='current')),Path(tmp),object(),lambda _:None,
                        optimization_budget={})
                    self.assertEqual(result['candidate_set_changed'],new_edge)
                    self.assertEqual(result['added_qualified_air_path_ids'],['checked_prefix']if new_edge else[])
                    self.assertEqual(result['current_target_mode_count'],0)
                    self.assertFalse(result['adopted_new_allocation'])
                    self.assertEqual(result['geometry_queries'],5)
                    self.assertFalse(connected.called)

if __name__=='__main__':unittest.main()
