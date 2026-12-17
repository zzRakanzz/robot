import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from glueplan import Planner, InputError
from glueplan.process import StationBackend


class Experiment(unittest.TestCase):
    def test_scope_preserves_attempts_across_resume_and_prioritizes_geometry(self):
        import json
        self.base.update(requested_task_ids=['x','y','z'],unresolved_task_ids=['x','y','z'],
                         repair_task_selection=dict(selected_task_id='x'),
                         layered_route_scope=dict(body_self_component_task_ids=[]))
        self.pl.solve_fleet(planning_calls=1)
        journal=self.pl.results_dir/'cold_steps.jsonl'
        first=json.loads(journal.read_bytes())
        self.assertEqual(first['search_scope']['not_yet_selected'],['y','z'])
        journal.write_bytes(journal.read_bytes()[:-7])
        self.pl.plan.return_value=dict(self.base,repair_task_selection=dict(selected_task_id='y'),
            layered_route_scope=dict(body_self_component_task_ids=['z']))
        log=[]
        self.pl.solve_fleet(planning_calls=2,resume=True,progress=log.append)
        end=json.loads(journal.read_bytes().splitlines()[-1])
        self.assertEqual(end['search_scope'],dict(not_yet_selected=[],
            selected_along_pending=['x','y'],entry_exit_pending=['z']))
        self.assertIn(end['search_scope'],[r.get('search_scope')for r in log])

    def test_online_resume_rebuilds_same_scores_after_tail_repair(self):
        import json
        from glueplan.connection_rank import rank,observe,_fit
        settings={'online_connection_rank':True}
        inputs={'x':[1.,2.,.8],'y':[2.,1.,1.]}
        selection=dict(policy='online_connection_rank/v2',
            first_attempt_samples=[[j/10.,1.,2.,j%2] for j in range(39)],
            first_attempt_features=[.3,1.,2.],selected_task_id='x',
            first_scored_candidates=0)
        self.base.update(repair_task_selection=selection,covered_task_ids=[])
        self.pl.solve_fleet(planning_calls=1,settings=settings)
        journal=self.pl.results_dir/'cold_steps.jsonl'
        original=journal.read_bytes()
        journal.write_bytes(original[:-9])
        with self.assertRaises(InputError):
            self.pl.solve_fleet(planning_calls=2,resume=True)
        self.assertEqual(journal.read_bytes(),original[:-9])
        expected=rank(observe(selection,set()),inputs)
        _fit.cache_clear()
        def advance(saved,**kwargs):
            history=observe(saved['repair_task_selection'],set())
            scores=rank(history,inputs)
            self.assertEqual(expected,scores)
            probe=dict(task='y',prior_choice='x',first_score=scores['y'])
            return dict(saved,repair_task_selection=dict(selection,first_attempt_samples=history,
                        selected_task_id='y',probe_region=probe,first_scored_candidates=2))
        self.pl.plan.side_effect=advance
        log=[]
        self.pl.solve_fleet(planning_calls=2,resume=True,settings=settings,progress=log.append)
        self.assertTrue(journal.read_bytes().startswith(original))
        events=[json.loads(line) for line in journal.read_bytes().splitlines()]
        self.assertEqual(len(events),2)
        self.assertEqual(events[-1]['online_rank'],dict(labels=40,scored=2,
                         prior_choice='x',score=expected['y'],changed=True))
        self.assertIn(events[-1]['online_rank'],[e.get('online_rank') for e in log])

    def test_registered_plane_is_bound_to_fleet_checkpoint(self):
        import json
        from glueplan.api import station_plane
        ws=self.pl.station.workspace
        config=ws/'realistic_station_20261104/station_config.json'
        config.parent.mkdir(parents=True)
        config.write_text('{"reflection_plane_y_m":-0.146}',encoding='utf8')
        self.assertEqual(station_plane(ws,0.),0.)
        self.pl.results_dir=self.pl.results_dir/'run'
        self.pl.results_dir.mkdir()
        self.pl.solve_fleet(planning_calls=1)
        saved=json.loads((self.pl.results_dir/'fleet_checkpoint.json').read_bytes())
        self.assertEqual(saved['config']['reflection_plane_y_m'],-.146)
        config.write_text('{"reflection_plane_y_m":0.125}',encoding='utf8')
        with self.assertRaises(InputError):self.pl.solve_fleet(planning_calls=2,resume=True)
        config.write_text('{"reflection_plane_y_m":true}',encoding='utf8')
        with self.assertRaises(InputError):station_plane(ws,None)

    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pl=Planner.__new__(Planner)
        root=Path(temp.name)/'station'
        self.pl.station=Mock(identity='station-A',root=root,workspace=root/'workspace')
        self.pl.results_dir=Path(temp.name)
        self.pl.backend=Mock(spec=StationBackend)
        self.base=dict(requested_task_ids=['x','y'],covered_count=0)
        self.pl.allocate=Mock(return_value=self.base)
        self.pl.plan=Mock(return_value=dict(self.base,covered_count=1))
        self.pl.refine_fleet=Mock(return_value=dict(status='partial',joint_verified=False))

    def test_same_version_different_code_or_weights_rejected_before_resume(self):
        from unittest.mock import patch
        self.pl.solve_fleet(planning_calls=1)
        journal=self.pl.results_dir/'cold_steps.jsonl'
        before=journal.read_bytes()
        with patch('glueplan.api.solver_fingerprint',return_value='0'*64):
            with self.assertRaisesRegex(InputError,'SDK'):
                self.pl.solve_fleet(planning_calls=2,resume=True)
        self.pl.plan.assert_not_called()
        self.assertEqual(before,journal.read_bytes())

    def test_restart_same_job(self):
        import json
        self.pl.plan.side_effect=[dict(self.base,covered_count=1,run_id='first'),TimeoutError()]
        with self.assertRaises(TimeoutError):
            self.pl.solve_fleet(planning_calls=5,use_motion_shapes=False)
        other=Planner.__new__(Planner)
        other.results_dir=self.pl.results_dir
        other.backend=Mock(spec=StationBackend)
        other.station=Mock(identity='station-B',root=self.pl.station.root,workspace=self.pl.station.workspace)
        with self.assertRaises(InputError):
            other.solve_fleet(planning_calls=5,resume=True,use_motion_shapes=False)
        other.station=self.pl.station
        with self.assertRaises(InputError):
            other.solve_fleet(planning_calls=5,resume=True,use_motion_shapes=True)
        other.plan=Mock(return_value=dict(self.base,covered_count=2))
        other.refine_fleet=self.pl.refine_fleet
        out=other.solve_fleet(planning_calls=5,resume=True,use_motion_shapes=False)
        self.assertEqual(out['planning_calls'],3)
        self.assertEqual(other.plan.call_args.args[0]['run_id'],'first')
        self.assertEqual([json.loads(s)['call'] for s in
            (other.results_dir/'cold_steps.jsonl').read_text().splitlines()],[1,2,3])

    def test_empty_destination_does_not_hide_precomputed_input(self):
        folder=self.pl.station.workspace/'abb_planner_release/backend/paper_candidate_preparation'
        folder.mkdir(parents=True)
        (folder/'routes.json').write_text('{}')
        self.pl.results_dir=self.pl.station.root.parent/'results'
        with self.assertRaisesRegex(InputError,'precomputed'):
            self.pl.solve_fleet(planning_calls=5)
        self.pl.allocate.assert_not_called()

    def test_cancel_after_progress_commits_step(self):
        def cancel(row):
            self.assertEqual((row['stage'],row['call'],row['completed'],row['total']),
                             ('fleet_coverage',1,0,2))
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.pl.solve_fleet(planning_calls=2,progress=cancel)
        out=self.pl.solve_fleet(planning_calls=2,resume=True)
        self.assertEqual(out['planning_calls'],2)
        self.pl.allocate.assert_called_once()
        self.pl.plan.assert_called_once()

    def test_committed_first_call_survives_missing_journal(self):
        self.pl.solve_fleet(planning_calls=1)
        path=self.pl.results_dir/'cold_steps.jsonl'
        first=path.read_bytes()
        path.unlink()
        self.pl.solve_fleet(planning_calls=2,resume=True)
        self.assertTrue(path.read_bytes().startswith(first))
        self.assertEqual(len(path.read_bytes().splitlines()),2)
        self.pl.allocate.assert_called_once()
        self.pl.plan.assert_called_once()

    def test_recover_partial_utf8_tail_once_and_continue(self):
        self.pl.plan.return_value=dict(self.base,covered_count=1,run_id='进退场')
        self.pl.solve_fleet(planning_calls=2)
        path=self.pl.results_dir/'cold_steps.jsonl'
        original=path.read_bytes()
        path.write_bytes(original[:original.index('进'.encode())+1])
        self.pl.solve_fleet(planning_calls=2,resume=True)
        self.assertEqual(path.read_bytes(),original)
        self.pl.solve_fleet(planning_calls=3,resume=True)
        self.pl.solve_fleet(planning_calls=3,resume=True)
        self.assertEqual(self.pl.plan.call_count,2)
        self.assertEqual(len(path.read_bytes().splitlines()),3)

    def test_reject_changed_prefix_or_extra_bytes_without_writing(self):
        self.pl.solve_fleet(planning_calls=2)
        path=self.pl.results_dir/'cold_steps.jsonl'
        original=path.read_bytes()
        for changed in (b'!'+original[1:],original+b'?',b'',b'!'+original[1:-2]):
            path.write_bytes(changed)
            with self.assertRaisesRegex(InputError,'journal'):
                self.pl.solve_fleet(planning_calls=3,resume=True)
            self.assertEqual(path.read_bytes(),changed)
        self.pl.plan.assert_called_once()

    def test_entry_budget(self):
        with self.assertRaises(InputError):
            self.pl.solve_fleet(planning_calls=2,entry_budget=-1)
        self.pl.allocate.assert_not_called()
        self.pl.solve_fleet(planning_calls=2,entry_budget=100)
        self.assertEqual(self.pl.refine_fleet.call_args.kwargs['entry_budget'],100)

    def test_empty_only(self):
        (self.pl.results_dir/'old.json').write_text('{}')
        with self.assertRaises(InputError):
            self.pl.solve_fleet(planning_calls=2)
        self.pl.allocate.assert_not_called()

    def test_unconnected_can_request_search_from_park(self):
        self.pl.refine_fleet.return_value=dict(status='no_connected_chain',verified_count=0,
                                                joint_verified=False)
        out=self.pl.solve_fleet(planning_calls=1,entry_budget=2000)
        self.pl.refine_fleet.assert_called_once()
        self.assertEqual(out['verified_count'],0)
        self.assertFalse(out['joint_verified'])

    def test_no_chain(self):
        out=self.pl.solve_fleet(planning_calls=1)
        self.assertEqual(out['verified_count'],0)
        self.pl.refine_fleet.assert_not_called()

    def test_repair_partial(self):
        out=self.pl.solve_fleet(planning_calls=2)
        self.assertEqual(out['status'],'partial')
        self.assertIs(self.pl.plan.call_args.args[0],self.base)
        self.assertIs(self.pl.refine_fleet.call_args.args[0],self.pl.plan.return_value)

    def test_all_candidates_still_need_review(self):
        self.pl.plan.return_value=dict(self.base,covered_count=2)
        out=self.pl.solve_fleet(planning_calls=9)
        self.assertEqual(out['planning_calls'],2)
        self.assertFalse(out['joint_verified'])
        self.pl.refine_fleet.assert_called_once()

    def test_motion_shape_ablation_survives_continuation_and_optimization(self):
        pl=self.pl
        del pl.allocate,pl.plan
        pl._request=lambda **kw:dict(kw,settings={})
        pl._catalog={'seams':[]}
        allocation=dict(run_id='a',assignment_id='b',requested_task_ids=['x'],settings={},
                        planning_algorithm_id='paper_closed_loop_shared',
                        relative_motion_recovery_summary={'configured':False})
        with self.assertRaises(InputError):
            pl.allocate(['x'],use_motion_shapes='false')
        pl.allocate(['x'],use_motion_shapes=False)
        pl.plan(allocation)
        pl.optimize(allocation)
        pl.allocate(['x'])
        self.assertEqual([x.args[1]['use_motion_shapes'] for x in pl.backend.request.call_args_list],
                         [False,False,False,True])

    def test_same_run_logs_distinct_requests_and_no_double_count_of_tool_heads(self):
        import json
        trial=dict(robot_id='arm',tool_symbol='outlet',near_end_priority_used=True,
                   target_component_task_ids=['x','y'],graph_added_edge_count=1,
                   initial_connected_task_gain=2,newly_connected_task_ids=['x','y'],
                   aperture_pivot=dict(complete_edges=[27],path_edges=29),geometry_queries=600)
        self.pl.allocate.return_value=dict(self.base,run_id='same',joint_verified=False,
            air_connection_feedback=dict(rounds=[trial,dict(trial,robot_id='other')]))
        self.pl.plan.return_value=dict(self.base,run_id='same',covered_count=2,
            neural_inference_summary=dict(mode_strategy=dict(shared_model_forward_calls=1,
                tool_preference_head_inference_calls=1,relative_direction_head_inference_calls=1),
                air_action_graph=dict(inference_calls=3),temporal_reservation=dict(model_forward_calls=0)),
            relative_motion_recovery_summary=dict(proposal_calls=2))
        self.pl.solve_fleet(planning_calls=2)
        rows=[json.loads(x) for x in (self.pl.results_dir/'cold_steps.jsonl').read_text('utf8').splitlines()]
        self.assertEqual([(x['call'],x['run_id'],x['covered']) for x in rows],[(1,'same',0),(2,'same',2)])
        self.assertIsNone(rows[0]['temporal_forwards'])
        self.assertEqual(rows[0]['connection_rounds'],[trial,dict(trial,robot_id='other')])
        self.assertFalse(rows[0]['joint_verified'])
        self.assertEqual(rows[1]['connection_rounds'],[])
        self.assertEqual([rows[1][k] for k in ('shared_tool_direction_forwards','air_inferences',
                         'temporal_forwards','relative_shape_proposals')],[1,3,0,2])

    @staticmethod
    def passage(edges=7, length=26, ext=None, task='y', path='p', state='pending'):
        pivot=dict(status=state,method='aperture_pivot',complete_edges=[0,edges],
                   path_edges=length,trials=2,path_digest=path)
        return dict(requested_task_ids=['x','y'],covered_count=1,status='pending_air_connections',
            unresolved_task_ids=['y'],layered_route_scope=dict(body_self_component_task_ids=['x','y']),
            repair_task_selection=dict(selected_task_id='y',attempted_layer='entry_exit',
               previous_task_last_attempt_sequence={'y':1},pivot_progress=ext),
            air_connection_feedback=dict(target_task_id=task,aperture_pivot=pivot))

    def test_growing_passage_gives_geometry_a_turn_before_joint_recovery(self):
        log=[]
        self.pl.allocate.return_value=self.passage(edges=0)
        self.pl.plan.side_effect=[self.passage(edges=0),self.passage(),dict(self.base,covered_count=2)]
        out=self.pl.solve_fleet(planning_calls=4,progress=log.append)
        turns=[v for v in log if v['stage']=='fleet_passage_progress']
        self.assertEqual([(v['call'],v['edges'],v['path_edges']) for v in turns],[(3,7,26)])
        self.assertEqual(log[log.index(turns[0])-1]['stage'],'fleet_coverage')
        self.assertEqual(out['planning_calls'],4)
        self.assertEqual(out['refinement_trigger'],'all_candidates')
        self.assertFalse(out['joint_verified'])
        self.pl.refine_fleet.assert_called_once()

    def test_plateau_unchanged_or_foreign_passage_goes_to_review(self):
        prev=dict(edges=7,trial=2,extensions=1,path_digest='p')
        for trial in (self.passage(edges=0),self.passage(path=''),self.passage(ext=prev),
                      self.passage(task='x'),self.passage(state='checked'),self.passage(edges=26),
                      self.passage(edges=8,path='q',ext=prev),self.passage(edges=8,ext=dict(prev,extensions=2))):
            with self.subTest(trial=trial),TemporaryDirectory() as directory:
                self.pl.results_dir=Path(directory)
                self.pl.allocate.return_value=self.passage(edges=0)
                self.pl.plan.side_effect=[self.passage(edges=0),trial]
                log=[]
                out=self.pl.solve_fleet(planning_calls=7,progress=log.append)
                self.assertEqual(out['planning_calls'],3)
                self.assertEqual(out['refinement_trigger'],'coverage_plateau')
                self.assertFalse(any(row['stage']=='fleet_passage_progress' for row in log))

    def test_advancing_connection_cannot_override_planning_limit(self):
        self.pl.allocate.return_value=self.passage(edges=0)
        self.pl.plan.side_effect=[self.passage(edges=0),self.passage()]
        log=[]
        out=self.pl.solve_fleet(planning_calls=3,progress=log.append)
        self.assertEqual(out['planning_calls'],3)
        self.assertFalse(any(row['stage']=='fleet_passage_progress' for row in log))

    def test_resume_continues_partial_passage_and_stops_on_repeated_prefix(self):
        class Pause(Exception):pass
        def pause(msg):
            if msg['stage']=='fleet_coverage' and msg['call']==3:raise Pause
        self.pl.allocate.return_value=self.passage(edges=0)
        self.pl.plan.side_effect=[self.passage(edges=0),self.passage(),
                        self.passage(ext=dict(edges=7,trial=2,extensions=1,path_digest='p'))]
        with self.assertRaises(Pause):self.pl.solve_fleet(planning_calls=8,progress=pause)
        self.pl.refine_fleet.assert_not_called()
        out=self.pl.solve_fleet(planning_calls=8,resume=True)
        self.assertEqual(out['planning_calls'],4)
        self.assertEqual(out['refinement_trigger'],'coverage_plateau')
        self.pl.refine_fleet.assert_called_once()

    def test_stagnation_requires_both_layers_and_progress_resets(self):
        def row(n,layer):
            return dict(requested_task_ids=list('abcd'),covered_count=n,
                        status='pending_air_connections',
                        repair_task_selection={'attempted_layer':layer})
        self.pl.allocate.return_value=row(1,'along')
        self.pl.plan.side_effect=[row(1,'entry_exit'),row(1,'along'),row(2,'along'),
                                  *[row(2,'entry_exit') for _ in range(4)],row(2,'along')]
        progress=Mock()
        out=self.pl.solve_fleet(planning_calls=30,progress=progress)
        self.assertEqual(out['planning_calls'],9)
        self.assertEqual(out['stalled_calls'],5)
        self.assertEqual(out['refinement_trigger'],'coverage_plateau')
        self.assertFalse(out['joint_verified'])
        self.assertEqual(progress.call_args.args[0]['stage'],'fleet_transition')

    def test_plateau_resume_only_reopens_search_with_higher_limit(self):
        def row(n,layer):
            return dict(self.base,covered_count=n,status='pending_air_connections',
                        repair_task_selection=dict(attempted_layer=layer,selected_task_id='y'))
        self.pl.allocate.return_value=row(1,'along')
        self.pl.plan.side_effect=[row(1,'along'),row(1,'entry_exit'),row(1,'along'),row(2,'entry_exit')]
        progress=Mock()
        first=self.pl.solve_fleet(planning_calls=10,progress=progress)
        self.assertEqual(first['refinement_trigger'],'coverage_plateau')
        event=progress.call_args_list[-2].args[0]
        self.assertEqual((event['layer'],event['task_id'],event['stalled_calls']),('entry_exit','y',2))
        retry=self.pl.solve_fleet(planning_calls=10,resume=True)
        self.assertEqual(retry['planning_calls'],3)
        expanded=self.pl.solve_fleet(planning_calls=12,resume=True)
        self.assertEqual(expanded['planning_calls'],5)
        self.assertEqual(expanded['refinement_trigger'],'all_candidates')
        self.assertFalse(expanded['joint_verified'])
        self.pl.allocate.assert_called_once()
        self.assertEqual(self.pl.refine_fleet.call_count,3)

    def stalled_setup(self):
        def row(layer):
            return dict(self.base,covered_count=1,status='pending_air_connections',
                        repair_task_selection=dict(attempted_layer=layer,selected_task_id='y'))
        self.pl.allocate.return_value=row('along')
        self.pl.plan.side_effect=[row(k) for k in ['along','entry_exit']*4]
        self.pl.refine_fleet.return_value=dict(status='partial',verified_count=1,
                                               pending=['y'],joint_verified=False)

    def test_auto_continues_once_for_unchanged_coverage(self):
        self.stalled_setup()
        log=[]
        out=self.pl.solve_fleet(planning_calls=9,continue_on_plateau=True,progress=log.append)
        self.assertEqual(out['planning_calls'],9)
        self.pl.allocate.assert_called_once()
        self.assertEqual(self.pl.refine_fleet.call_count,2)
        self.assertEqual([(e['call'],e['pending_task_ids']) for e in log
                          if e['stage']=='fleet_continue'],[(3,['y'])])
        self.assertFalse(out['joint_verified'])

    def test_station_sized_budget_repairs_and_resumes_without_a_call_cap(self):
        self.stalled_setup()
        def stop(row):
            if row['stage']=='fleet_continue':raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.pl.solve_fleet(progress=stop)
        out=self.pl.solve_fleet(resume=True)
        self.pl.allocate.assert_called_once()
        self.assertFalse(self.pl.allocate.call_args.kwargs['use_motion_shapes'])
        self.assertEqual(out['planning_limit'],9)
        self.assertEqual(out['planning_calls'],9)
        self.assertEqual(self.pl.refine_fleet.call_count,2)
        self.assertEqual(self.pl.refine_fleet.call_args.kwargs['entry_budget'],12000)
        self.assertFalse(out['joint_verified'])
        self.assertEqual(out['pending'],['y'])

    def test_station_sized_budget_uses_actual_requested_set_and_stops_early(self):
        ids=['curve_A','curve_B','curve_C']
        self.pl.allocate.return_value=dict(requested_task_ids=ids,covered_count=3)
        self.pl.refine_fleet.return_value=dict(status='complete',verified_count=3,joint_verified=True)
        out=self.pl.solve_fleet(seam_ids=ids)
        self.assertEqual(out['planning_limit'],13)
        self.assertEqual(out['planning_calls'],1)
        self.pl.plan.assert_not_called()
        self.assertTrue(out['joint_verified'])

    def test_auto_resume_skips_previously_reviewed_plateau(self):
        self.stalled_setup()
        def stop(e):
            if e['stage']=='fleet_continue':
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.pl.solve_fleet(planning_calls=9,continue_on_plateau=True,progress=stop)
        with self.assertRaises(InputError):
            self.pl.solve_fleet(planning_calls=9,resume=True)
        out=self.pl.solve_fleet(planning_calls=9,continue_on_plateau=True,resume=True)
        self.assertEqual(out['planning_calls'],9)
        self.pl.allocate.assert_called_once()
        self.assertEqual(self.pl.plan.call_count,8)
        self.assertEqual(self.pl.refine_fleet.call_count,2)
        self.assertEqual(self.pl.plan.call_args_list[2].kwargs['fleet_pending'],['y'])
        self.assertNotIn('fleet_pending',self.pl.plan.call_args_list[3].kwargs)

    def test_joint_review_prioritizes_only_unrecovered_routes_once(self):
        ids=['base','inserted','unserved','second']
        def row(layer,task):
            return dict(requested_task_ids=ids,covered_count=1,
                        unresolved_task_ids=ids[1:],status='pending_air_connections',
                        repair_task_selection=dict(attempted_layer=layer,selected_task_id=task))
        self.pl.allocate.return_value=row('along','base')
        self.pl.plan.side_effect=[row(k,'inserted') for k in ('along','entry_exit')*2]+[
            row('along','unserved'),row('entry_exit','second'),row('along','inserted')]
        self.pl.refine_fleet.return_value=dict(status='partial',verified_count=2,
                                               pending=['second','unserved'],joint_verified=False)
        out=self.pl.solve_fleet(planning_calls=8,continue_on_plateau=True)
        self.assertEqual([c.kwargs.get('fleet_pending') for c in self.pl.plan.call_args_list[-3:]],
                         [['second','unserved'],['second'],None])
        self.assertEqual(out['allocation']['requested_task_ids'],ids)
        self.assertEqual(self.pl.refine_fleet.call_count,2)

    def test_retained_clock_survives_restart_and_a_worse_final_review(self):
        import hashlib,json
        self.stalled_setup()
        folder=self.pl.results_dir/'paper_closed_loop'/'first'
        saved=folder/'fleet_refinement'/'clock'
        first=dict(status='partial',verified_count=1,pending=['y'],joint_verified=False,
                   assignment_id='a',run_id='first',scope='clock',fleet_sha256=hashlib.sha256(b'{}').hexdigest())
        def review(*args,**kwargs):
            if saved.exists():
                return dict(status='no_connected_chain',verified_count=0,joint_verified=False)
            saved.mkdir(parents=True)
            (saved/'fleet.json').write_bytes(b'{}')
            (folder/'result.json').write_text(json.dumps(dict(self.base,run_id='first',assignment_id='a',covered_count=1)))
            return first
        self.pl.refine_fleet.side_effect=review
        def stop(row):
            if row['stage']=='fleet_continue':raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.pl.solve_fleet(progress=stop)
        answer=self.pl.solve_fleet(resume=True)
        self.assertEqual((answer['selected_at_call'],answer['planning_calls']),(3,9))
        self.assertEqual(answer['allocation']['run_id'],'first')
        self.assertEqual((answer['verified_count'],answer['last_verified_count']),(1,0))
        self.assertFalse(answer['joint_verified'])

    def test_never_trade_coverage_for_a_shorter_clock(self):
        from glueplan.api import _prefer_fleet
        def row(left,span,travel):
            return dict(pending=list(left),verified_count=4-len(left),execution_metrics=dict(
                makespan_s=span,robots={'arm':dict(rail_travel_m=travel)},simultaneous_all_s=0))
        current=row('a',9,8)
        self.assertFalse(_prefer_fleet(row('ab',1,2),current))
        self.assertFalse(_prefer_fleet(row('b',1,2),current))
        self.assertTrue(_prefer_fleet(row('a',8,9),current))
        self.assertTrue(_prefer_fleet(row('a',9,7),current))
        self.assertFalse(_prefer_fleet(row('a',10,1),current))

    def test_worker_receives_priority_separately_from_scope(self):
        self.pl._catalog=dict(scenario_id='s',planning_profile_id='p',paper_planning_algorithms=[
            dict(id='paper_closed_loop_shared',constraint={},settings={})])
        state=dict(self.base,run_id='r',assignment_id='a',settings={},planning_algorithm_id='p',
                   relative_motion_recovery_summary={'configured':False})
        Planner.plan(self.pl,state,fleet_pending=['y'])
        req=self.pl.backend.request.call_args.args[1]
        self.assertEqual(req['seam_ids'],['x','y'])
        self.assertEqual(req['fleet_pending'],['y'])

    def test_auto_returns_to_review_after_coverage_improves(self):
        def row(n,k):
            return dict(requested_task_ids=list('abc'),covered_count=n,
                        status='pending_air_connections',
                        repair_task_selection=dict(attempted_layer=k))
        self.pl.allocate.return_value=row(1,'along')
        self.pl.plan.side_effect=[row(1,k) for k in ('along','entry_exit')*2]+[
            row(2,k) for k in ('along','entry_exit','along')]
        self.pl.refine_fleet.side_effect=[
            dict(status='partial',verified_count=1,pending=['b','c'],joint_verified=False),
            dict(status='complete',verified_count=3,pending=[],joint_verified=True)]
        out=self.pl.solve_fleet(planning_calls=20,continue_on_plateau=True)
        self.assertEqual((out['planning_calls'],out['verified_count']),(8,3))
        self.assertEqual(self.pl.refine_fleet.call_count,2)

    def test_auto_does_not_spend_search_calls_on_unfinished_connections(self):
        self.stalled_setup()
        self.pl.refine_fleet.return_value=dict(status='connections_pending',joint_verified=False)
        out=self.pl.solve_fleet(planning_calls=9,continue_on_plateau=True)
        self.assertEqual(out['planning_calls'],3)
        self.assertEqual(out['status'],'connections_pending')

    def test_auto_stops_on_successful_joint_repair(self):
        self.stalled_setup()
        self.pl.refine_fleet.return_value=dict(status='complete',verified_count=2,joint_verified=True)
        out=self.pl.solve_fleet(planning_calls=9,continue_on_plateau=True)
        self.assertTrue(out['joint_verified'])
        self.assertEqual(out['planning_calls'],3)
        self.pl.refine_fleet.assert_called_once()

    def test_single_remaining_layer_reaches_joint_repair(self):
        root=self.pl.results_dir
        for layer in ('entry_exit','along'):
            with self.subTest(layer=layer):
                self.pl.results_dir=root/layer
                self.pl.results_dir.mkdir()
                self.pl.plan.return_value=dict(self.base,covered_count=1,status='pending_air_connections',
                    unresolved_task_ids=['y'],layered_route_scope=dict(
                        body_self_component_task_ids=['x','y'] if layer=='entry_exit' else ['x']),
                    repair_task_selection=dict(selected_task_id='y',attempted_layer=layer,
                        previous_task_last_attempt_sequence={'y':1},connection_queue_count=int(layer=='entry_exit'),
                        along_queue_count=int(layer=='along')))
                out=self.pl.solve_fleet(planning_calls=10,continue_on_plateau=False)
                self.assertEqual(out['refinement_trigger'],'coverage_plateau')
                self.assertEqual(out['planning_calls'],4)

    def test_partial_priority_queue_does_not_hide_other_layer(self):
        self.pl.plan.return_value=dict(self.base,covered_count=1,status='pending_air_connections',
            unresolved_task_ids=['y'],layered_route_scope=dict(body_self_component_task_ids=['x','y']),
            repair_task_selection=dict(selected_task_id='y',attempted_layer='entry_exit',fleet_priority=True,
                previous_task_last_attempt_sequence={'y':1},connection_queue_count=1,along_queue_count=0))
        out=self.pl.solve_fleet(planning_calls=6,continue_on_plateau=False)
        self.assertEqual(out['refinement_trigger'],'planning_budget')

    def test_plateau_cannot_skip_unprobed_curves(self):
        def trial(i):
            return dict(requested_task_ids=list('abc'),covered_count=1,
                        status='pending_air_connections',
                        repair_task_selection=dict(selected_task_id='b' if i<6 else 'c',
                            previous_task_last_attempt_sequence={'b':1,'c':0},
                            attempted_layer='along' if i%2 else 'entry_exit'))
        self.pl.allocate.return_value=trial(0)
        self.pl.plan.side_effect=[trial(i) for i in range(1,7)]
        out=self.pl.solve_fleet(planning_calls=10)
        self.assertEqual(out['planning_calls'],7)
        self.assertEqual(out['refinement_trigger'],'coverage_plateau')

    def test_no_early_switch_without_repair_budget(self):
        self.pl.plan.side_effect=[dict(self.base,covered_count=1,status='pending_air_connections',
            repair_task_selection={'attempted_layer':layer}) for layer in ['along','entry_exit']*3]
        out=self.pl.solve_fleet(planning_calls=7,max_trials=0)
        self.assertEqual(out['planning_calls'],7)
        self.assertEqual(out['refinement_trigger'],'planning_budget')

    def test_scope_change(self):
        self.pl.plan.return_value=dict(self.base,requested_task_ids=['x'])
        with self.assertRaises(InputError):
            self.pl.solve_fleet(planning_calls=3)
