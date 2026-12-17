import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from glueplan.fleet_export import export_fleet,transitions
from glueplan.api import Planner,InputError
from glueplan.process import StationBackend


class FleetExport(TestCase):
    def test_recovery_groups_pending_and_final_assignment(self):
        from glueplan.fleet_export import recovery_rows
        f=dict(launch_owners={'a':'R1'},pending=['d'],attempts=[
            dict(stage='early_rejected',task='b',reason='peer_conflict'),
            dict(stage='entry_search',task='b',joined=False,calls=0),
            dict(stage='entry_search',task='b',joined=True,calls=3),
            dict(stage='accepted',task='b',group_tasks=['b','c'],method='opening_direct',rejected_shifts=3,
                 first_conflicts=[dict(pair=['R1','R2'],time_s=0.,gap_m=.002)],
                 human_turn=dict(adjust_wrist=True),
                 branch_stats=dict(expanded=True,order_changed=False,first_hit=38,seed_queries=50)),
            dict(stage='early_rejected',task='d',reason='budget'),
            dict(stage='early_rejected',task='d',reason='blocked'),
            dict(stage='early_rejected',task='d',reason='endpoint'),
            dict(stage='connection',task='d'),dict(stage='follow',task='d'),
            dict(stage='peer_conflict',task='e')],
            peer_retry=dict(accepted=[dict(tasks=['e'])]))
        orders=[dict(seam_id=k,robot_id='R2',order=i) for i,k in enumerate('abce',1)]
        a,b,c,d,e=list(recovery_rows(f,orders,'hash'))
        self.assertEqual((a['status'],a['launch_robot'],a['robot_id']),('initial','R1','R2'))
        self.assertEqual((b['peer_conflicts'],b['connection_failures'],b['wrist_priority_requests']),(1,0,1))
        self.assertEqual((b['reordered_searches'],b['expanded_searches'],b['expanded_seed_hits'],b['seed_queries']),(0,1,1,50))
        self.assertEqual((b['rejected_shifts'],b['first_trial_pair'],b['first_trial_time_s']),(3,'R1|R2',0.))
        self.assertEqual((c['rejected_shifts'],c['first_trial_gap_m']),(0,None))
        self.assertEqual((c['recovery_method'],c['turn_diagnoses']),('opening_direct',0))
        self.assertEqual((d['status'],d['robot_id'],d['order'],d['start_s']),('pending',None,None,None))
        self.assertEqual((d['last_rejection'],d['connection_failures']),('follow',1))
        self.assertEqual((d['blocked_candidates'],d['endpoint_failures'],d['budget_stops']),(1,1,1))
        self.assertEqual((e['status'],e['recovery_method']),('recovered','peer_retry'))

    def test_execution_summary_uses_valve_edges_and_direction_changes(self):
        from glueplan.fleet_export import execution_summary
        def arm(phases):
            return dict(time_s=list(range(len(phases)+1)),
                        q7=[[i%2]+[0]*6 for i in range(len(phases)+1)],
                        events=[dict(start=i,end=i+1,phase=v,tool='N',task=str(i))
                                for i,v in enumerate(phases)])
        clock=execution_summary({'A':arm(['air','glue','glue','wait','exit']),
                                 'B':arm(['glue','hold','glue'])})
        m=clock['execution_metrics']
        self.assertEqual(m['seconds_by_dispensing_count'],[2,2,1])
        self.assertEqual(m['simultaneous_all_s'],1)
        self.assertEqual(m['peak_dispensing'],2)
        self.assertEqual(m['robots']['B']['parked_after_finish_s'],2)
        self.assertEqual(m['robots']['A']['rail_travel_m'],5)
        self.assertEqual(m['robots']['A']['air_s'],2)
        self.assertEqual([(x['robot_id'],x['order'],x['start_s']) for x in clock['scheduled_assignments']],
                         [('A',1,1),('A',2,2),('B',1,0),('B',2,2)])
        handoff=execution_summary({'A':arm(['glue']),'B':arm(['air','glue'])})
        self.assertEqual(handoff['execution_metrics']['peak_dispensing'],1)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.run='a'*32
        self.scope='b'*64
        self.result=dict(run_id=self.run,assignment_id='alloc',scope=self.scope,
                         candidate_count=1,status='complete')
        self.source=dict(assignment_id='alloc',scenario_id='case',planning_profile_id='profile',
                         execution_domain='virtual_tcp_route_simulation',physical_components={},requested_task_ids=['T'])
        base=self.root/'paper_closed_loop'/self.run
        self.dir=base/'fleet_refinement'/self.scope
        self.dir.mkdir(parents=True)
        (base/'result.json').write_text(json.dumps(self.source))
        self.station=SimpleNamespace(results_dir=self.root,paper_physical_components={},
            scenario=SimpleNamespace(scenario_id='case',profile=SimpleNamespace(profile_id='profile')))
        self.path=dict(time_s=[0.,1.,2.,3.,4.,5.],q7=[[i]*7 for i in range(6)],
            events=[dict(phase=phase,task='T',tool='tip',start=start,end=end)
                     for phase,start,end in [('air',0,1),('glue',1,3),('exit',3,5)]])
        payload=json.dumps(dict(binding=dict(run_id=self.run,assignment_id='alloc',scope=self.scope),
                                paths={'a':self.path},pending=[])).encode()
        (self.dir/'fleet.json').write_bytes(payload)
        self.request=dict(paper_run_id=self.run,assignment_id='alloc',fleet_scope=self.scope,
                          fleet_sha256=sha256(payload).hexdigest())
    def test_glue_events(self):
        rows=transitions('a',self.path,'tool')
        self.assertEqual([(x['event_code'],x['time_s'],x['glue_on']) for x in rows
                          if x['event_code'].startswith('DISPENSE') or x['event_code']=='TASK_COMPLETE'],
                         [('DISPENSE_ON',1.,True),('DISPENSE_START',1.,True),
                          ('DISPENSE_END',3.,True),('DISPENSE_OFF',3.,False),('TASK_COMPLETE',5.,False)])
        self.assertEqual(rows[-1]['event_code'],'EXECUTION_END')
        self.assertEqual([x['q7'] for x in rows if x['event_code']=='PATH_SAMPLE'],[[2]*7,[4]*7])
    def test_nested_trip_completes_after_its_own_exit(self):
        phases=[('A','glue'),('B','air'),('B','glue'),('B','exit'),('A','exit')]
        path=dict(self.path,events=[dict(task=k,phase=p,tool='tip',start=i,end=i+1)
                                    for i,(k,p) in enumerate(phases)])
        rows=transitions('robot',path,'tip')
        self.assertEqual([(e['seam_id'],e['time_s']) for e in rows
                          if e['event_code']=='TASK_COMPLETE'],[('B',4.),('A',5.)])
        self.assertEqual([(e['seam_id'],e['time_s']) for e in rows
                          if e['event_code']=='DISPENSE_OFF'],[('A',1.),('B',3.)])

    def test_changed_result_rejected(self):
        with patch('glueplan.fleet_export.tables',return_value='ok'):
            self.assertEqual(export_fleet(self.station,self.request),'ok')
            with self.assertRaises(ValueError):
                export_fleet(self.station,dict(self.request,assignment_id='other'))
            with (self.dir/'fleet.json').open('ab')as f:f.write(b' ')
            with self.assertRaises(ValueError):export_fleet(self.station,self.request)
    def test_route_final_clock_only(self):
        planner=object.__new__(Planner)
        planner.results_dir=self.root
        planner.backend=object.__new__(StationBackend)
        with patch.object(Planner,'_request',side_effect=lambda **kw:kw),patch.object(StationBackend,'request')as call,patch('glueplan.api._publish_station_export'):
            with self.assertRaises(InputError):planner.export(self.result,destination=self.root)
            call.assert_not_called()
            planner.export(dict(self.result,fleet_sha256=self.request['fleet_sha256']),destination=self.root)
            call.assert_called_once_with('paper_export',self.request)
