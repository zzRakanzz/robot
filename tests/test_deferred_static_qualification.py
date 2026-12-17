"""Temporal rejection avoids body work; publication still needs both proofs."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json,math,sys,unittest
import glueplan

from test_neural_arrival_feedback import station_fixture

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    import paper_cooperative_runtime as runtime
    import current_verified_playback as playback
    import schedule_current_execution as schedule
    import process_overlap_seeds as overlaps
    import compose_current_execution as compose_module
    import temporal_reservation_policy as neural
    import publish_current_execution as publish


class PointOracle:
    def __init__(self):
        self.queries=0;self.reused=0;self.derived_certificates=0
        self.ignored_derived_history=0;self.recorded_native_anchors=0;self.certificate_context_records=0
    def __call__(self,a,sa,b,sb):
        self.queries+=1;gap=math.dist(sa['q7'],sb['q7'])
        return dict(status='clear'if gap>.05 else'conflict',lower_bound_m=gap)


class DeferredStaticQualificationTests(unittest.TestCase):
    def run_pipeline(self,*,conflicting=False,body_obstacle=False,count=3):
        components,profile,_,_,compose,_=station_fixture(count)
        components['missing_connections']=[]
        profile.to_dict=lambda:dict(robot_ids=list(profile.robot_ids))
        delay=.1 if conflicting else .5
        execution=compose(components,[],profile,start_delays_s={r:0. for r in profile.robot_ids},
            air_node_waits_s={'a':{'entry:a':{'0':delay}}})
        run='a'*32;binding={};modes=[];assignments=[];chains={r:[]for r in profile.robot_ids}
        for robot in('a','b'):
            modes.append(dict(mode_id='m'+robot,tool_symbol='port',process={'input_curve':robot},
                task_id='t'+robot,source_task_reference={'source':robot}))
            assignments.append(dict(robot_id=robot,seam_id='t'+robot,mode_id='m'+robot,order=1))
            chains[robot]=[dict(task_id='t'+robot,mode_id='m'+robot)]
        allocation=runtime.fingerprint(dict(profile=profile.profile_id,assignments=assignments,constraint=binding))
        result=dict(run_id=run,assignments=assignments,assignment_id=allocation,
            planning_algorithm_id=runtime.ID,planning_profile_id=profile.profile_id,
            scenario_id='scene',constraint=binding,unresolved_task_ids=[],accepted=False,joint_verified=False)
        request=dict(action='paper_continue',paper_run_id=run,algorithm_id=runtime.ID,
            planning_algorithm_id=runtime.ID,assignment_id=allocation,planning_profile_id=profile.profile_id,
            scenario_id='scene',constraint=binding)
        oracle=PointOracle();order=[];body_queries=[]
        def temporal(*args,**kwargs):
            order.append('temporal')
            checked=schedule.check_pairs(execution['common_clock'],oracle)
            passed=checked['all_pairs_checked']
            return dict(status='pair_schedule_complete'if passed else'conflict',pair_schedule_verified=passed,
                selected_execution=execution if passed else None,selected_clock_sha256=execution['common_clock']['clock_sha256'],
                selected_pair_result=checked,trials=[])
        def static(*args,**kwargs):
            order.append('static')
            # Independent body obstacle test at every actual command-clock sample.
            failure=None
            for row in execution['common_clock']['rows']:
                for robot,state in row['robots'].items():
                    body_queries.append((robot,row['time_s']))
                    x,y=state['q7']
                    if body_obstacle and robot=='a'and abs(x)<.1 and abs(y)<.05:
                        failure=dict(kind='air',task_id='t'+robot,robot_id=robot,
                            status='failed',failure=dict(time_s=row['time_s'],position=[x,y]))
                        break
                if failure:break
            return dict(status='failed'if failure else'complete',geometry_queries=len(body_queries),
                components=[failure]if failure else[],execution_component_run_id=components['run_id'])
        def publication(execution,temporal,static,*args):
            order.append('publish')
            self.assertTrue(temporal['pair_schedule_verified'])
            self.assertEqual(static['status'],'complete')
            return dict(summary={},batch_id='point_geometry_test')
        with TemporaryDirectory()as temporary,ExitStack()as stack:
            stack.enter_context(patch.object(sys,'path',[str(B),*sys.path]))
            root=Path(temporary);folder=root/'paper_closed_loop'/run;folder.mkdir(parents=True)
            for name,data in(('result.json',result),('master.json',{'robot_chains':chains}),
                ('selected_modes.json',modes),('transfer_paths.json',[])):
                (folder/name).write_text(json.dumps(data),encoding='utf-8')
            scenario=SimpleNamespace(profile=profile,scenario_id='scene',initial_geometry_verified=True,
                require_initial_geometry=lambda station:None)
            station=SimpleNamespace(results_dir=root,scenario=scenario,park_valid=True,
                scenario_initial_proof_id='scene',paper_physical_components={})
            known=SimpleNamespace(qualified_current_run_ids=lambda:[],timing_hints=lambda *args:dict(
                start_delay_hints_s=[],start_delay_hint_sources=[]))
            stack.enter_context(patch.object(runtime,'constraint_binding',return_value=(binding,None,None)))
            stack.enter_context(patch.object(runtime,'_pool',return_value=(modes,[],[],[],[],[],[])))
            stack.enter_context(patch.object(runtime,'execution_components',return_value=components))
            stack.enter_context(patch.object(runtime,'StationGeometrySource',return_value=object()))
            stack.enter_context(patch.object(runtime,'check_selected_static',side_effect=static))
            stack.enter_context(patch.object(runtime,'_same_assignment_incumbent',return_value=None))
            stack.enter_context(patch.object(playback,'CurrentVerifiedPlayback',return_value=known))
            stack.enter_context(patch.object(schedule,'CurrentPairGeometry',return_value=oracle))
            stack.enter_context(patch.object(overlaps,'find_process_overlap_seeds',return_value=dict(
                mode_pair_failure_feedback=[],start_delay_hints_s=[],start_delay_hint_sources=[])))
            stack.enter_context(patch.object(compose_module,'compose_execution',side_effect=lambda *a,**k:deepcopy(execution)))
            stack.enter_context(patch.object(neural,'make_temporal_proposal_ranker',return_value=None))
            stack.enter_context(patch.object(schedule,'schedule_execution',side_effect=temporal))
            stack.enter_context(patch.object(runtime,'_schedule_processing_window_feedback',side_effect=lambda *a,**k:(a[4],False)))
            publisher=stack.enter_context(patch.object(publish,'prepare_publication',side_effect=publication))
            stack.enter_context(patch.object(runtime,'assignment_playback_proof',return_value=dict(
                makespan_s=6.,clock_sha256=execution['common_clock']['clock_sha256'])))
            answer=runtime._continue_plan_impl(station,request,generate_pending=False,
                allow_temporal_reassignment=False,optimization_budget={'wall_s':60.,'deadline_s':None})
            published=(folder/'publication.json').exists()
        return answer,order,len(body_queries),oracle.queries,publisher.call_count,published

    def test_actual_pair_conflict_skips_body_sampling(self):
        for count in(2,3,5):
            with self.subTest(robots=count):
                result,order,body,pairs,calls,published=self.run_pipeline(conflicting=True,count=count)
                self.assertEqual(order,['temporal']);self.assertEqual(body,0);self.assertGreater(pairs,0)
                self.assertFalse(result['accepted']);self.assertFalse(result['joint_verified'])
                self.assertEqual(result['new_geometry_queries'],pairs)
                self.assertFalse(published);self.assertEqual(calls,0)

    def test_clear_pair_clock_with_body_interference_is_not_published(self):
        result,order,body,pairs,calls,published=self.run_pipeline(body_obstacle=True)
        self.assertEqual(order,['temporal','static']);self.assertGreater(body,0)
        self.assertEqual(result['status'],'pending_static_path_repair')
        self.assertFalse(result['accepted']);self.assertFalse(result['replay_ready'])
        self.assertFalse(result['has_complete_schedule']);self.assertFalse(published)
        self.assertEqual(calls,0);self.assertEqual(result['new_geometry_queries'],body+pairs)

    def test_publication_requires_real_pair_and_body_checks(self):
        for count in(2,3,5):
            with self.subTest(robots=count):
                result,order,body,pairs,calls,published=self.run_pipeline(count=count)
                self.assertEqual(order,['temporal','static','publish'])
                self.assertGreater(body,0);self.assertGreater(pairs,0)
                self.assertTrue(result['accepted']);self.assertTrue(result['joint_verified'])
                self.assertTrue(published);self.assertEqual(calls,1)
                self.assertEqual(result['new_geometry_queries'],body+pairs)

if __name__=='__main__':unittest.main()
