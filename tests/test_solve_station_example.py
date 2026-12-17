import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import runpy

sample=runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples'/'solve_station.py'))
solve, verified=sample['solve'],sample['verified']


class ExampleTests(unittest.TestCase):
    def test_fleet_cli_leaves_budget_to_planner(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        main=sample['main']
        station=SimpleNamespace(backend='abb_station')
        host=Mock()
        host.solve_fleet.return_value=dict(status='partial',joint_verified=False,verified_count=0,
              allocation=dict(requested_task_ids=['a'],covered_count=0),planning_calls=5,planning_limit=5)
        from contextlib import nullcontext
        out=io.StringIO()
        with patch('sys.argv',['solve_station.py','in','out','--fleet']), redirect_stdout(out), \
             patch.dict(main.__globals__,dict(import_station=Mock(return_value=station),
                                              Planner=Mock(return_value=nullcontext(host)))):
            main()
        self.assertIsNone(host.solve_fleet.call_args.kwargs['planning_calls'])
        self.assertIsNone(host.solve_fleet.call_args.kwargs['continue_on_plateau'])
        self.assertEqual(json.loads(out.getvalue())['planning_limit'],5)

    def test_host_can_follow_recovery_beyond_initial_coverage(self):
        import io
        from contextlib import redirect_stdout
        args=SimpleNamespace(online_connection_rank=False,continue_on_plateau=True,calls=12,resume=False,plane_y=0.,entry_budget=12000,max_trials=48,export=None,tasks=None)
        def run(**kw):
            kw['progress'](dict(stage='fleet_recovery',attempt=dict(stage='trace_resumed',
                                task='a',wave=2,skipped=6,total=9)))
            kw['progress'](dict(stage='fleet_recovery',attempt=dict(stage='follow_deferred',
                                task='a',robot='R',tool='T',rank=0,blocked_u=.4)))
            kw['progress'](dict(stage='fleet_recovery',attempt=dict(stage='entry_search',
                                task='a',robot='R',tool='T',calls=45,query_budget=100,
                                group=0,group_size=2,joined=True,ranked=5,changed=2)))
            kw['progress'](dict(stage='fleet_recovered',robot_id='R',recovered_task_ids=['a','b'],
                                pending_task_ids=['c'],completed=2,total=3))
            kw['progress'](dict(stage='fleet_temporal_inference',phase='recovery',
                                phase_forwards=4,total_forwards=7))
            return dict(status='partial',joint_verified=False,verified_count=2,pending=['c'],
                        fleet_temporal_inference=dict(forward_calls=7,by_phase=dict(launch=3,recovery=4)),
                        human_turn_forwards=2,
                        allocation=dict(requested_task_ids=['a','b','c'],covered_count=0),planning_calls=12)
        self.pl.solve_fleet.side_effect=run
        with redirect_stdout(io.StringIO()) as output:
            sample['run_fleet'](self.pl,args)
        restored,probe,entry,event,phase,summary=map(json.loads,output.getvalue().splitlines())
        self.assertEqual(entry,dict(stage='fleet_recovery',attempt_stage='entry_search',
                                    robot_id='R',task_id='a',tool='T',entry_queries=45,
                                    entry_query_budget=100,entry_group=1,entry_group_size=2,
                                    bridge_found=True,ranked=5,changed=2))
        self.assertNotIn('verified',entry)
        self.assertEqual(phase,dict(stage='fleet_temporal_inference',phase='recovery',
                                    phase_forwards=4,total_forwards=7))
        self.assertEqual(summary['fleet_temporal_inference']['by_phase'],dict(launch=3,recovery=4))
        self.assertEqual(summary['human_turn_forwards'],2)
        self.assertEqual(probe,dict(stage='fleet_recovery',attempt_stage='follow_deferred',
                                   task_id='a',robot_id='R',tool='T',candidate_number=1,blocked_u=.4))
        self.assertEqual(restored,dict(stage='trace_resumed',task_id='a',trace_wave=2,
                                       skipped_candidates=6,candidate_count=9))
        self.assertEqual((event['robot_id'],event['recovered_task_ids']),('R',['a','b']))
        self.assertEqual(summary['pending_task_ids'],event['pending_task_ids'])
        self.assertEqual((summary['connected'],summary['verified'],summary['complete']),(0,2,False))

    def test_selected_scope_cannot_claim_full_coverage(self):
        import io
        from contextlib import redirect_stdout
        args=SimpleNamespace(online_connection_rank=True,continue_on_plateau=True,calls=6,resume=False,plane_y=0.,entry_budget=12000,max_trials=48,export=None,tasks=['x'])
        self.pl.solve_fleet.return_value=dict(status='complete',joint_verified=True,verified_count=1,
            allocation=dict(requested_task_ids=['x'],covered_count=1),planning_calls=6)
        with redirect_stdout(io.StringIO()) as output:
            sample['run_fleet'](self.pl,args)
        row=json.loads(output.getvalue())
        self.assertTrue(row['complete'])
        self.assertFalse(row['all_active_complete'])
        self.assertEqual(self.pl.solve_fleet.call_args.kwargs['seam_ids'],['x'])
        self.assertEqual(self.pl.solve_fleet.call_args.kwargs['settings'],{'online_connection_rank':True})
        args.tasks=['y']
        with self.assertRaisesRegex(ValueError,'scope'):
            sample['run_fleet'](self.pl,args)

    def test_fleet_host_outputs_and_partial_gate(self):
        import io
        from contextlib import redirect_stdout
        args=SimpleNamespace(online_connection_rank=False,continue_on_plateau=True,calls=550,resume=True,plane_y=0.,entry_budget=12000,max_trials=48,export=self.out,tasks=None)
        batch=dict(status='partial',joint_verified=True,verified_count=1,
                   allocation=self.done,planning_calls=4)
        self.pl.solve_fleet.return_value=batch
        with redirect_stdout(io.StringIO()) as output:
            sample['run_fleet'](self.pl,args)
        self.assertFalse(json.loads(output.getvalue())['complete'])
        self.pl.export.assert_not_called()
        kw=self.pl.solve_fleet.call_args.kwargs
        self.assertTrue(kw['resume'])
        self.assertFalse(kw['use_motion_shapes'])
        self.assertTrue(kw['continue_on_plateau'])
        self.assertEqual(kw['planning_calls'],550)
        self.assertEqual(kw['max_trials'],48)
        event=dict(stage='fleet_coverage',call=4,completed=1,total=2,task_id='y',
                   status='pending_air_connections',layer='entry_exit',stalled_calls=2)
        with redirect_stdout(io.StringIO()) as output:
            kw['progress'](event)
        self.assertEqual(json.loads(output.getvalue()),event)
        batch.update(status='complete',verified_count=2)
        self.pl.export.return_value=dict(export_directory=str(self.out))
        with redirect_stdout(io.StringIO()) as output:
            sample['run_fleet'](self.pl,args)
        self.assertTrue(json.loads(output.getvalue())['complete'])
        self.pl.export.assert_called_once_with(batch,destination=self.out)

    def test_fresh_excludes_station_modes_and_preserves_old_results(self):
        root=self.out.parent/'station'
        planner_input=root/'workspace/abb_planner_release/backend/paper_algorithm_inputs'
        planner_input.mkdir(parents=True)
        station=SimpleNamespace(root=root,workspace=root/'workspace',identity='new-station')
        results=self.out.parent/'fresh'
        policy=planner_input/'scene_task_policy.json'
        policy.write_text('{}')
        library=planner_input/'reachable_route_library.json'
        library.write_text('{}')
        with self.assertRaisesRegex(ValueError,'precomputed'):
            sample['begin_fresh'](station,results)
        self.assertFalse(results.exists())
        library.unlink()
        with self.assertRaisesRegex(ValueError,'outside'):
            sample['begin_fresh'](station,root/'results')
        sample['begin_fresh'](station,results)
        prior=results/'fresh_start.json'
        with self.assertRaisesRegex(ValueError,'empty'):
            sample['begin_fresh'](station,results)
        sample['check_fresh_run'](prior,station)
        origin=json.loads(prior.read_text())
        self.assertEqual(len(origin.pop('solver_sha256')),64)
        self.assertEqual(origin,dict(station='new-station',empty_results=True,reuse_from=[]))

    def test_fresh_resume_rejects_modified_solver_and_embedded_feedback(self):
        root=self.out.parent/'station'
        folder=root/'workspace/abb_planner_release/backend/paper_mode_feedback'
        folder.mkdir(parents=True)
        station=SimpleNamespace(root=root,workspace=root/'workspace',identity='test')
        (folder/'provider.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'precomputed'):
            sample['begin_fresh'](station,self.out.parent/'fresh')
        marker=self.out.parent/'fresh_start.json'
        marker.write_text(json.dumps(dict(station='test',solver_sha256='other')))
        with self.assertRaisesRegex(ValueError,'weights changed'):
            sample['check_fresh_run'](marker,station)

    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out=Path(temp.name)/'checkpoint.json'
        self.pl=Mock(station=SimpleNamespace(identity='registered'))
        self.pl.catalog.return_value=dict(scenario_id='station',
            seams=[dict(seam_id='alpha'),dict(seam_id='beta'),dict(seam_id='skip',planning_disposition='deferred')])
        self.done=dict(requested_task_ids=['alpha','beta'],scenario_id='station',status='done',
            assignments=[dict(seam_id='alpha'),dict(seam_id='beta')],covered_count=2,
            covered_task_ids=['alpha','beta'],accepted=True,joint_verified=True)
        self.pl.allocate.return_value=dict(self.done,accepted=False,joint_verified=False,status='pending')
        self.pl.plan.return_value=self.done

    def test_resume_whole_request_no_duplicate_planning(self):
        with unittest.mock.patch('builtins.print'):
            r=solve(self.pl,self.out,1)
            self.assertFalse(verified(r))
            self.assertEqual(solve(self.pl,self.out,3),self.done)
            self.assertEqual(solve(self.pl,self.out,1),self.done)
        self.pl.allocate.assert_called_once_with(None)
        self.pl.plan.assert_called_once_with(r)

    def test_changed_station_or_subset_rejected(self):
        self.out.write_text(json.dumps(dict(input='registered',result=self.done)),encoding='utf8')
        with self.assertRaises(ValueError):solve(self.pl,self.out,1,['alpha'])
        self.pl.station.identity='other'
        with self.assertRaises(ValueError):solve(self.pl,self.out,1)
        self.pl.plan.assert_not_called()

    def test_no_partial_or_duplicate_export(self):
        self.assertFalse(verified(dict(self.done,covered_task_ids=['beta'])))
        self.assertFalse(verified(dict(self.done,assignments=[dict(seam_id='alpha')]*2)))
        self.assertFalse(verified(dict(self.done,joint_verified=False)))

