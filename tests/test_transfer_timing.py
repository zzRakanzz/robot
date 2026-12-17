"""Synthetic timing tests use independent identifiers and recomputed contact times."""
from types import SimpleNamespace
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch
import sys

from test_exchange_search import B, W, PointOracle, setup

with patch.object(sys, 'path', [str(B), str(W/'realistic_station_20261104'), *sys.path]):
    from sdk_transfer_timing import _first_contact, _hint, transfer_hints
    from sdk_transfer_runtime import rank_insertions
    from sdk_paired_releases import paired_releases
    from sdk_exchange_search import _order_events
    from compose_current_execution import compose_execution


class Points(PointOracle):
    threshold = .007

    def pose(self, robot, state):
        p = [state['q7'][0], 0., 0.]
        return SimpleNamespace(parts=[SimpleNamespace(lo=p, hi=p)])


class TimingTests(TestCase):
    def test_refresh_current_clock_table_after_optimization(self):
        import tempfile,csv,json
        from pathlib import Path
        with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
            from paper_closed_loop_shared import sync_verified_timetable
        with tempfile.TemporaryDirectory() as root:
            station=SimpleNamespace(results_dir=Path(root))
            run='a'*32
            folder=Path(root)/'paper_closed_loop'/run
            folder.mkdir(parents=True)
            table=folder/'task_allocation.csv'
            table.write_bytes(b'old')
            row=dict(robot_id='z',mode_id='port',order=1,seam_id='x',process_start_s=1.,process_end_s=2.)
            result=dict(run_id=run,assignment_id='A',accepted=True,joint_verified=True,replay_ready=True,
                assignments=[row],verified_playback=dict(clock_sha256='clock2',
                    paper_assignment_link=dict(run_id=run,assignment_id='A'),
                    assignments=[dict(row,process_start_s=7.,process_end_s=8.)]))
            saved=json.dumps(result)
            (folder/'result.json').write_text(saved,encoding='utf-8')
            sync_verified_timetable(station,dict(result,joint_verified=False))
            self.assertEqual(table.read_bytes(),b'old')
            with self.assertRaises(ValueError):
                sync_verified_timetable(station,dict(result,verified_playback=dict(result['verified_playback'],clock_sha256='clock1')))
            self.assertEqual(table.read_bytes(),b'old')
            sync_verified_timetable(station,result)
            with table.open(encoding='utf-8-sig') as f:
                exported,=csv.DictReader(f)
            self.assertEqual([exported['process_start_s'],exported['process_end_s']],['7.0','8.0'])
            self.assertEqual((folder/'result.json').read_text('utf-8'),saved)
            self.assertEqual(list(folder.glob('*.tmp')),[])

    def test_csv_uses_verified_times_without_changing_assignment(self):
        with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
            from paper_closed_loop_shared import _clock_allocation
        row=dict(robot_id='z',mode_id='port',order=1,seam_id='x',process_start_s=1.,process_end_s=2.)
        actual=dict(row,process_start_s=6.,process_end_s=7.)
        output,=_clock_allocation([row],dict(assignments=[actual]))
        self.assertEqual([output['process_start_s'],output['process_end_s']],[6.,7.])
        self.assertEqual(row['process_start_s'],1.)
        with self.assertRaises(ValueError):
            _clock_allocation([row],dict(assignments=[dict(actual,robot_id='peer')]))

    def test_dominated_exact_hint_only_skipped_after_full_success(self):
        from test_paired_hint_schedule import scenario, schedule_execution
        def run(reverse):
            components,profile=scenario(False,[])
            first=components['start_delay_hints_s'][0]
            wait={'A':{'air:A:A2':{'1':1.5}}}
            components['start_delay_hints_s'].append(dict(first,A=.5))
            components['start_air_node_wait_hints_s'].append(wait)
            components['start_delay_hint_sources'] *= 2
            if reverse:
                components['start_delay_hints_s'].reverse()
                components['start_air_node_wait_hints_s'].reverse()
            with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
                return schedule_execution(components,[],profile,Points(),max_candidates=2,
                    minimum_all_robot_processing_overlap_s=2.,prefer_timing_hints=True)
        a=run(False)
        b=run(True)
        self.assertEqual(a['trials'][1]['pair_result']['status'],'non_improving_timing')
        self.assertEqual(a['trials'][1]['pair_result']['checked_pairs'],0)
        self.assertFalse(a['trials'][1]['pair_result']['all_pairs_checked'])
        self.assertTrue(all(t['pair_result']['all_pairs_checked'] for t in b['trials']))
        self.assertEqual(a['selected_clock_sha256'],b['selected_clock_sha256'])

    def test_insertions_prioritize_finish_then_intact_windows(self):
        def choice(index, extra):
            return dict(from_robot='x', to_robot='y', insert_index=index, mode_id='chosen',
                        receiver_added_s=extra, donor_motion_s=3.)
        choices = [choice(0,1.),choice(1,7.),choice(2,13.)]
        ranked = rank_insertions(choices, {'x':[1,2,3], 'y':[1,2]}, {'x':20.,'y':10.})
        self.assertEqual([v['insert_index'] for v in ranked], [1,0,2])

    def test_moving_arm_can_hit_parked_arm_before_start_or_after_exit(self):
        def pose(r,t):
            return {'q7':[t if r=='a' else .5]}
        check = _first_contact({'a':1., 'b':1.},pose,Points(),.25,perf_counter()+5.)
        self.assertEqual(check('a','b',4),.5)
        self.assertEqual(check('b','a',4),1.5)
        self.assertEqual(check('b','a',-4),-.5)

    def test_prefix_preserves_other_reservations_and_checks_order(self):
        spans={'a':[(1.,3.),(8.,9.)], 'z':[(1.,2.),(9.,11.)]}
        bounds={'a1':('a',1.,3.),'a2':('a',8.,9.),'z1':('z',1.,2.),'z2':('z',9.,11.)}
        kw=dict(opt=dict(robot='a',cut=0,advance=2.),node=dict(time_s=5.,air_owner_id='m',air_source_node_index=7))
        starts={'a':2., 'z':0.}
        plan=_hint(spans,bounds,starts,[('z1','a2')],**kw)
        self.assertEqual(plan['processing_windows_s'],[(1.,2.),(10.,11.)])
        self.assertEqual(plan['air_node_waits_s'],{'a':{'m':{'7':2.}}})
        self.assertEqual(starts['a'],2.)
        self.assertIsNone(_hint(spans,bounds,starts,[('z1','a1')],**kw))
        self.assertFalse(plan['joint_verified'])

    def test_overlap_priority_changes_proposals_not_acceptance(self):
        spans={r:[(3.,4.)] if r in 'ab' else [(1.,2.)] for r in 'abcd'}
        kw=dict(spans=spans,ends=dict.fromkeys(spans,5.),pairs=[('a','b'),('c','d')],
                offset_sets=([0.],[0.]),bound_s=7.,step_s=.125,min_all_s=0.,keep_per_offset=1)
        fast,=paired_releases(**kw)
        high,=paired_releases(**kw,overlap_first=True)
        self.assertEqual(fast['predicted_Cmax_s'],5.)
        self.assertEqual(high['predicted_all_robot_processing_s'],1.)
        self.assertFalse(high['joint_verified'])

    def test_compose_independent_synthetic_clock_and_timeout(self):
        c, _, profile, _, _=setup()
        kw=dict(row=dict(from_robot='A',to_robot='B',donor_motion_s=.5),
                offsets=dict.fromkeys(c['robot_chains'],0.),oracle=Points(),bound=13.,minimum=.5,step=.25)
        self.assertTrue(transfer_hints(c,profile,deadline_s=0.,**kw)[1]['timeout'])
        hints, stats=transfer_hints(c,profile,deadline_s=perf_counter()+10,**kw)
        self.assertTrue(hints)
        self.assertFalse(stats['timeout'])
        for p in hints:
            raw=compose_execution(c,[],profile,events_only=True,start_delays_s=p['start_delays_s'],
                                  air_node_waits_s=p['air_node_waits_s'])
            spans, _, _, _=_order_events(raw)
            self.assertAlmostEqual(raw['Cmax_s'], p['predicted_Cmax_s'])
            for l,h in p['processing_windows_s']:
                self.assertTrue(all(any(x<=l and h<=y for x,y in runs) for runs in spans.values()))

