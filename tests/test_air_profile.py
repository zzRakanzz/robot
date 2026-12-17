import unittest
from glueplan.air_profile import trim_rail_excursions, _rail_excursions
from copy import deepcopy

import numpy as np

from glueplan.air_profile import refine


class Arm:
    def point_and_jacobian(self, q):
        return None, None, np.eye(3,7)


class TestAirProfile(unittest.TestCase):
    def setUp(self):
        paths = {}
        self.arms = {}
        for i in range(4):
            name = str(i)
            self.arms[name,'t'] = Arm()
            t = [0., .5, 3., 4., 7.]
            events = [dict(phase=p, tool='t', task=None if p=='wait' else name,
                           start=a,end=b) for p,a,b in zip(['wait','air','glue','exit'],t,t[1:])]
            paths[name] = dict(time_s=t, q7=[[v]+[0.]*6 for v in (0.,0.,1.,1.2,0.)], events=events)
        self.fleet = dict(paths=paths, report=dict(passed=True,makespan_s=7.),
                          pending=[], binding={'run_id':'run'})

    def solve(self, gap=.02, allowed=True):
        return refine(self.fleet, self.arms, 1., [1.]*6, 1.,
                      lambda r,t,x,y,d,v: allowed and abs(x[0]-y[0])<=d,
                      lambda r,q:q[0], lambda a,b:gap)

    def return_clock(self, static=.002, peer=.02, speed=True):
        from glueplan.air_profile import coordinate_return
        return coordinate_return(self.fleet,self.arms,1.,[1.]*6,1.,
            lambda r,t,x,y,d,v: speed and abs(x[0]-y[0])<=d,
            lambda r,t,q:static,lambda r,q:q[0],lambda a,b:peer,limit=5)

    def test_joint_return_preserves_all_beads_and_final_pose(self):
        old=deepcopy(self.fleet)
        new=self.return_clock()
        self.assertEqual(self.fleet,old)
        self.assertLess(new['report']['makespan_s'],7.)
        self.assertEqual(len(new['report']['checks']),6)
        self.assertEqual(len(new['coordinated_returns']),4)
        for r,p in new['paths'].items():
            self.assertEqual(p['q7'][-1],old['paths'][r]['q7'][-1])
            self.assertEqual(p['events'][:-1],old['paths'][r]['events'][:-1])
            self.assertEqual(p['q7'][:4],old['paths'][r]['q7'][:4])
        self.assertEqual(new['execution_metrics']['simultaneous_all_s'],1.)

    def test_joint_return_rejects_speed_static_peer_or_incomplete_batch(self):
        for params in [dict(speed=False),dict(peer=.006),dict(static=.00095)]:
            self.assertIs(self.return_clock(**params),self.fleet)
        self.fleet['pending']=['unplanned']
        self.assertIs(self.return_clock(),self.fleet)

    def test_joint_return_cannot_bypass_a_wait_or_change_terminal_position(self):
        p=self.fleet['paths']['0']
        p['q7'][-1]=[.01]+[0.]*6
        self.assertIs(self.return_clock(),self.fleet)
        p['q7'][-1]=p['q7'][0]
        p['events'][-1]['phase']='wait'
        p['q7'][-2]=p['q7'][0]
        self.assertIs(self.return_clock(),self.fleet)

    def test_full_review_and_original_preserved(self):
        old = deepcopy(self.fleet)
        new = self.solve()
        self.assertEqual(old,self.fleet)
        self.assertEqual(new['binding'],old['binding'])
        self.assertGreater(new['air_profile']['saved_s'],0.)
        self.assertEqual(len(new['report']['checks']),6)
        self.assertEqual(len(new['scheduled_assignments']),4)
        self.assertAlmostEqual(new['execution_metrics']['simultaneous_all_s'],1.)
        for p in new['paths'].values():
            self.assertEqual(p['q7'][0],p['q7'][-1])
            self.assertTrue(np.all(np.diff(p['time_s'])>0))
            for e in p['events']:
                if e['phase']=='glue':
                    self.assertAlmostEqual(e['end']-e['start'],1.)

    def test_rejected_trials(self):
        self.assertIs(self.solve(gap=.006),self.fleet)
        self.assertIs(self.solve(allowed=False),self.fleet)

    def test_no_joint_window_or_pending(self):
        self.fleet['pending']=['missing']
        self.assertIs(self.solve(),self.fleet)
        self.fleet['pending']=[]
        self.fleet['paths']['1']['events'][2]['phase']='hold'
        self.assertIs(self.solve(),self.fleet)

    def test_disjoint_strokes_keep_launch_and_recheck_peers(self):
        p = self.fleet['paths']['1']
        p['time_s'] = [0., .5, 4.5, 5.5, 7.]
        for e,a,b in zip(p['events'],p['time_s'],p['time_s'][1:]):
            e.update(start=a, end=b)
        old = deepcopy(self.fleet)
        result = self.solve()
        self.assertEqual(old, self.fleet)
        self.assertLess(result['report']['makespan_s'], 7.)
        self.assertEqual(len(result['report']['checks']), 6)
        for path in result['paths'].values():
            self.assertEqual(path['time_s'][1], .5)
            glue = path['events'][2]
            self.assertAlmostEqual(glue['end']-glue['start'], 1.)
        self.assertIs(self.solve(gap=.006), self.fleet)

    def test_relaunch_after_staggered_start(self):
        from glueplan.air_profile import relaunch
        from glueplan.fleet_repair import _extend_pause
        paths = self.fleet['paths']
        paths['2'] = _extend_pause(paths['2'],0,5.)
        self.fleet['report']['makespan_s'] = 12.
        old = deepcopy(self.fleet)
        def run(gap):
            return relaunch(self.fleet, lambda r,q:q, lambda a,b:gap, step_s=1.,limit=8)
        new = run(.02)
        self.assertEqual(old,self.fleet)
        self.assertAlmostEqual(new['report']['makespan_s'],6.53)
        self.assertAlmostEqual(new['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(len(new['report']['checks']),6)
        self.assertIs(run(.005),self.fleet)
        self.fleet['pending'] = ['missing']
        self.assertIs(run(.02),self.fleet)

    def test_closed_groups_rotate_without_splitting_shared_task(self):
        from glueplan.air_profile import _home_orders
        from glueplan.window_schedule import _slice,_join
        p = self.fleet['paths']['0']
        a = _slice(p,.5,7.)
        b = deepcopy(a)
        for e in b['events']:
            e['task']='next'
        a['events'][-1].update(phase='air',task='next')
        original = _join([_slice(p,0.,.5),a,b])
        def rotations(path):
            return list(_home_orders({'arm':path},{'arm':path}))
        [(trial,move)] = rotations(original)
        self.assertEqual(move['promoted'],['next'])
        events = trial['arm']['events']
        self.assertEqual([x['task'] for x in events if x['phase']=='glue'],['next','0'])
        self.assertEqual((events[-1]['phase'],events[-1]['task']),('exit','0'))
        self.assertEqual(trial['arm']['time_s'][-1],original['time_s'][-1])
        blocked = deepcopy(original)
        blocked['q7'][blocked['time_s'].index(7.)]=[.1]*7
        self.assertFalse(rotations(blocked))
        b['events'][1]['task']='0'
        self.assertFalse(rotations(_join([a,b])))

    def test_independent_air_clocks_are_reserved_together(self):
        from glueplan.air_profile import reserve_compressed
        old = deepcopy(self.fleet)
        def solve(gap):
            return reserve_compressed(self.fleet,lambda r,t,x,y,dt:dt*.8,
                lambda r,q:q,lambda a,b:gap,step_s=1.,forecast=lambda *args:None,limit=5)
        out = solve(.02)
        self.assertEqual(self.fleet,old)
        self.assertAlmostEqual(out['report']['makespan_s'],5.43)
        self.assertAlmostEqual(out['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(len(out['report']['checks']),6)
        self.assertIs(solve(.001),self.fleet)
        self.fleet['pending']=['missing']
        self.assertIs(solve(.02),self.fleet)

    def test_station_clock_pipeline_keeps_events_and_input(self):
        from glueplan.station_fleet import optimize_verified_clock
        from glueplan.fleet_export import transitions
        before = deepcopy(self.fleet)
        phases = []
        out = optimize_verified_clock(self.fleet,self.arms,1.,[1.]*6,1.,
            lambda *args: True,lambda r,q:q,lambda a,b:.02,step_s=5.,max_trials=32,
            timing_risk=lambda *a:None,progress=lambda e:None,finish_phase=phases.append)
        self.assertEqual(before,self.fleet)
        self.assertEqual(phases,['air_profile','relaunch','compressed_reservation','paired_waits'])
        self.assertLess(out['report']['makespan_s'],7.)
        self.assertEqual(out['execution_metrics']['makespan_s'],out['report']['makespan_s'])
        for r,p in out['paths'].items():
            steps = transitions(r,p,'t')
            for code in ('DISPENSE_ON','DISPENSE_OFF','TASK_COMPLETE'):
                self.assertEqual([x['seam_id'] for x in steps if x['event_code']==code],[r])

    def test_stationary_air_edge_keeps_duration(self):
        for path in self.fleet['paths'].values():
            path['q7']=[[0.]*7]*5
        self.assertIs(self.solve(),self.fleet)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.arms = {}
        paths = {}
        for r in ('left','right','front','rear'):
            self.arms[r,'t'] = self.arms[r,'u'] = Arm()
            times = [0.,1.,2.,3.]
            events = [dict(phase=k,tool='t',task=r,start=a,end=b)
                      for k,a,b in zip(['enter','glue','exit'],times,times[1:])]
            paths[r] = dict(time_s=times,q7=[[s]+[0.]*6 for s in (0.,1.,1.1,0.)],events=events)
        p = paths['rear']
        p['time_s'] = [0.,1.,2.,4.,6.,6.4,7.4,8.4,10.,11.]
        p['q7'] = [[s]+[0.]*6 for s in (0.,1.,1.1,2.,.9,.9,1.4,.7,1.,0.)]
        p['events'] = p['events'][:2]+[
            dict(phase=k,task=task,tool=tool,start=a,end=b) for k,task,tool,a,b in
            [('exit','rear','t',2.,6.),('wait',None,'t',6.,6.4),
             ('enter','extra','u',6.4,8.4),('glue','extra','u',8.4,10.),('exit','extra','u',10.,11.)]]
        self.fleet = dict(paths=paths,pending=[],report=dict(passed=True,makespan_s=11.))

    def run_transfers(self,static=lambda *a:.01,peer=lambda *a:.03,speed=True):
        from glueplan.air_profile import shorten_transfers
        return shorten_transfers(self.fleet,self.arms,1.,[1.]*6,1.,
            lambda r,t,x,y,d,v:speed and abs(x[0]-y[0])<=d,static,
            lambda r,q:(r,q[0]),peer,limit=8)

    def test_disjoint_chords_keep_wait_glue_and_nozzle_boundaries(self):
        from glueplan.fleet_export import transitions
        old = deepcopy(self.fleet)
        result = self.run_transfers()
        self.assertEqual(self.fleet,old)
        self.assertEqual(len(result['dry_transfers']),2)
        self.assertEqual(len(result['report']['checks']),6)
        self.assertEqual(result['execution_metrics']['simultaneous_all_s'],1.)
        self.assertLess(result['report']['makespan_s'],6.)
        v = result['paths']['rear']
        p = old['paths']['rear']
        self.assertEqual(p['q7'][-1],v['q7'][-1])
        for e,f in zip(p['events'],v['events']):
            self.assertEqual((e['phase'],e['task'],e['tool']),(f['phase'],f['task'],f['tool']))
            if e['phase'] in ('glue','wait'):
                self.assertAlmostEqual(e['end']-e['start'],f['end']-f['start'])
                self.assertEqual(p['q7'][p['time_s'].index(e['start']):p['time_s'].index(e['end'])+1],
                                 v['q7'][v['time_s'].index(f['start']):v['time_s'].index(f['end'])+1])
        for code in ('NOZZLE_SELECT','DISPENSE_ON','DISPENSE_OFF','TASK_COMPLETE'):
            def events(path):
                return [e['seam_id'] for e in transitions('rear',path,'t') if e['event_code']==code]
            self.assertEqual(events(p),events(v))

    def test_reject_obstacle_nonfinite_speed_and_unfinished_batch(self):
        for gap in (.0009,float('nan')):
            self.assertIs(self.run_transfers(static=lambda *a:gap),self.fleet)
        self.assertIs(self.run_transfers(speed=False),self.fleet)
        self.assertIs(self.run_transfers(peer=lambda *a:.006),self.fleet)
        self.fleet['pending']=['unresolved']
        self.assertIs(self.run_transfers(),self.fleet)

    def test_static_subdivision_rejects_hidden_barrier(self):
        def gap(r,t,q):
            return .0005 if t=='t' and 1.024<q[0]<1.03 else .01
        result = self.run_transfers(static=gap)
        self.assertEqual([e['tool'] for e in result['dry_transfers']],['u'])

    def test_change_of_critical_arm_and_simultaneous_finish(self):
        for delay in (0.,.05):
            with self.subTest(delay=delay):
                p = deepcopy(self.fleet['paths']['rear'])
                for e in p['events']:
                    if e['task']:
                        e['task'] = 'side_'+e['task']
                p['time_s'][-1] -= delay
                p['events'][-1]['end'] -= delay
                self.fleet['paths']['front'] = p
                out = self.run_transfers()
                self.assertEqual({c['robot'] for c in out['dry_transfers']},{'rear','front'})
                self.assertLess(out['report']['makespan_s'],6.)
                self.assertEqual(out['execution_metrics']['simultaneous_all_s'],1.)
                if delay==0.:
                    blocked = self.run_transfers(static=lambda r,t,q:.0001 if r=='front' else .002)
                    self.assertIs(blocked,self.fleet)


class RailRetraction(unittest.TestCase):
    def setUp(self):
        def path(r, sign):
            ts = [0.,.1,.2,.3,.4,.5]
            states = [(0.,0.),(sign*.2,.02),(sign*.2,.02),(sign*.04,.04),(sign*.05,.05),(0.,0.)]
            q = [[x,y]+[0.]*5 for x,y in states]
            phases = ['air','wait','air','glue','exit']
            events = [dict(start=a,end=b,task=None if phase=='wait' else r,
                           phase=phase,tool='t') for a,b,phase in zip(ts,ts[1:],phases)]
            return dict(time_s=ts,q7=q,events=events)
        self.fleet = dict(paths={r:path(r,sign)for r,sign in [('left',1.),('right',-1.)]},
                          pending=[],report=dict(passed=True,makespan_s=.5))

    def solve(self, *, limit=12, static=lambda r,t,q:.04, pair=lambda a,b:.02, speed=True):
        return trim_rail_excursions(self.fleet,1.,lambda *args:speed,static,
                                    lambda r,q:(r,*q),pair,limit=limit)

    def test_both_directions_and_wait(self):
        source = deepcopy(self.fleet)
        result = self.solve()
        self.assertEqual(source,self.fleet)
        self.assertEqual(len(result['rail_trims']),2)
        self.assertAlmostEqual(sum(e['rail_saved_m'] for e in result['rail_trims']),.64)
        self.assertEqual(result['execution_metrics']['makespan_s'],.5)
        self.assertEqual(len(result['report']['checks']),1)
        for r,old in source['paths'].items():
            p = result['paths'][r]
            self.assertEqual(old['time_s'],p['time_s'])
            self.assertEqual(old['events'],p['events'])
            self.assertEqual(old['q7'][3:],p['q7'][3:])
            self.assertEqual(p['q7'][1],p['q7'][2])
            self.assertTrue(np.array_equal(np.array(old['q7'])[:,1:],np.array(p['q7'])[:,1:]))

    def test_no_switch_or_required_hold_crossing(self):
        self.fleet['paths']['left']['events'][1]['task']='required'
        self.fleet['paths']['right']['events'][2]['tool']='t2'
        self.assertIs(self.solve(),self.fleet)

    def test_geometry_speed_and_partial_batch_rejections(self):
        self.assertIs(self.solve(speed=False),self.fleet)
        self.assertIs(self.solve(static=lambda *args:0.),self.fleet)
        self.assertIs(self.solve(pair=lambda *args:.0069),self.fleet)
        self.assertIs(self.solve(limit=0),self.fleet)
        self.fleet['pending']=['other']
        self.assertIs(self.solve(),self.fleet)

    def test_interior_collision_at_neither_endpoint(self):
        def static(r,t,q):
            return 0. if .008<q[1]<.012 else .04
        self.assertIs(self.solve(static=static),self.fleet)
        self.assertIs(self.solve(pair=lambda a,b:0. if .008<a[2]<.012 else .04),self.fleet)

    def test_partial_projection_and_trial_budget(self):
        result = self.solve(limit=2,static=lambda r,t,q:0. if .019<q[1]<.021 and abs(q[0])<.1 else .02)
        self.assertEqual(len(result['rail_trims']),1)
        self.assertAlmostEqual(result['rail_trims'][0]['rail_saved_m'],.16)

    def test_no_new_unrecorded_hold(self):
        for p in self.fleet['paths'].values():
            p['q7'][3][1]=p['q7'][1][1]
        self.assertIs(self.solve(limit=1),self.fleet)

    def test_two_turns_in_one_travel(self):
        p=self.fleet['paths']['left']
        p['q7'][2]=[-.12,.03]+[0.]*5
        p['events'][1].update(phase='air',task='left')
        self.assertEqual(len(list(_rail_excursions(p))),2)
        result=self.solve()
        self.assertEqual(len(result['rail_trims']),3)
        self.assertAlmostEqual(result['execution_metrics']['robots']['left']['rail_travel_m'],.1)
