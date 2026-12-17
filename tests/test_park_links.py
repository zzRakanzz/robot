import unittest
from glueplan.park_links import park_links,shortcut

class ParkLinks(unittest.TestCase):
    def test_dry_port_switch_at_park_preserves_strokes(self):
        import numpy as np
        from types import SimpleNamespace
        from glueplan.park_links import compact_port_returns
        p=dict(time_s=list(range(7)),q7=[[x]+[0.]*6 for x in (0,.1,.11,0,.12,.13,0)],
               events=[dict(phase=phase,start=j,end=j+1,tool='a' if j<3 else 'b',
                            task='one' if j<2 else 'two')
                       for j,phase in enumerate(('air','glue','air','air','glue','exit'))])
        peer=dict(time_s=[0.,1.],q7=[[0.]*7,[0.]*7],events=[dict(phase='hold',start=0.,end=1.)])
        fleet=dict(paths={'r':p,'other':peer},report=dict(passed=True))
        arms={('r',t):SimpleNamespace(mount=np.eye(4)) for t in 'ab'}
        def run(body=.05,gap=.05):
            return compact_port_returns(fleet,arms,lambda *args:.3,lambda *args:body,
                                        lambda r,q:q,lambda a,b:gap)
        self.assertIs(run(body=.0009),fleet)
        self.assertIs(run(gap=.006),fleet)
        out=run()
        self.assertAlmostEqual(out['port_return']['net_saved_s'],1.7)
        q=out['paths']['r']
        self.assertEqual(q['q7'],p['q7'][:3]+p['q7'][4:])
        self.assertEqual([(e['task'],e['tool']) for e in q['events'] if e['phase']=='glue'],
                         [('one','a'),('two','b')])
        self.assertEqual(p['time_s'][-1],6)
        arms['r','b'].mount[0,3]=.1
        self.assertIs(run(),fleet)
        arms['r','b'].mount[0,3]=0
        p['events'][3]['phase']='wait'
        self.assertIs(run(),fleet)

    def test_detour_prefers_preserving_common_dispensing(self):
        from glueplan.park_links import compact_detours
        p=dict(time_s=list(range(7)),q7=[[x]+[0.]*6 for x in (0.,3.,1.,1.5,2.,1.,1.5)],
               events=[dict(start=a,end=b,phase=k,tool='t') for a,b,k in
                       [(0,2,'air'),(2,3,'glue'),(3,6,'exit')]])
        calls=[]
        compact_detours(dict(paths={'a':p,'b':p},report=dict(passed=True)),lambda *a:None,
                        None,None,None,limit=2,progress=calls.append)
        self.assertEqual([c['candidate']['event'] for c in calls],[2,0])

    def test_return_cut_preserves_dispensing_and_checks_the_new_edge(self):
        from glueplan.park_links import shorten_return
        p=dict(time_s=[0.,1.,2.,6.,9.],q7=[[x]+[0.]*6 for x in (0.,1.,2.,3.,0.)],
               events=[dict(phase=k,start=a,end=b,tool='tip') for k,a,b in
                       [('air',0.,1.),('glue',1.,2.),('exit',2.,9.)]])
        peer=dict(time_s=[0.,3.],q7=[[0.]*7,[0.]*7],
                  events=[dict(phase='hold',start=0.,end=3.)])
        entry=dict(paths={'arm':p,'peer':peer},report=dict(passed=True))
        def run(body=.01,clear=.03):
            return shorten_return(entry,lambda *args:2.,lambda *args:body,
                lambda r,q:q,lambda a,b:clear,limit=7)
        updated=run()
        q=updated['paths']['arm']
        self.assertEqual(q['time_s'],[0.,1.,2.,2.5,4.5])
        self.assertEqual(q['q7'][3][0],2.125)
        self.assertEqual(q['q7'][-1],p['q7'][-1])
        self.assertEqual(q['events'][:2],p['events'][:2])
        self.assertEqual(p['time_s'][-1],9.)
        self.assertIs(run(body=.0009),entry)
        self.assertIs(run(clear=.006),entry)
        p['events'][-1]['phase']='glue'
        self.assertIs(run(),entry)

    def test_blocked_early_arrival_can_wait_with_valve_off(self):
        from glueplan.park_links import compact_detours
        peer=dict(time_s=[0.,3.],q7=[[0.]*7,[3.]+[0.]*6],
                  events=[dict(phase='air',start=0.,end=3.,tool='n')])
        fleet=dict(paths={'a':self.path,'b':peer},report=dict(passed=True))
        def clearance(x,y):
            return .002 if x[0]>1.21 and y[0]<2. else .02
        out=compact_detours(fleet,lambda *a:.4,lambda *a:.01,lambda r,q:q,clearance)
        link,=out['detour_repair']['accepted']
        self.assertGreater(link['hold_s'],0)
        self.assertGreater(link['net_saved_s'],0)
        self.assertLess(out['report']['makespan_s'],5.)
        bead,=[e for e in out['paths']['a']['events'] if e['phase']=='glue']
        self.assertAlmostEqual(bead['end']-bead['start'],1.)

    def test_non_park_reversal_requires_both_static_and_peer_checks(self):
        from glueplan.park_links import compact_detours
        self.path['q7'][2][0]=2.5
        peer=dict(time_s=[0.,3.],q7=[[0.]*7,[0.]*7],
                  events=[dict(phase='wait',start=0.,end=3.)])
        fleet=dict(paths={'a':self.path,'b':peer},report=dict(passed=True))
        def run(gap=.02,distance=lambda x,y:.02):
            return compact_detours(fleet,lambda *a:.4,lambda *a:gap,lambda r,q:q,distance)
        out=run()
        self.assertAlmostEqual(out['report']['makespan_s'],3.4)
        self.assertAlmostEqual(out['detour_repair']['accepted'][0]['link']['saved_m'],2.6)
        self.assertEqual(out['paths']['a']['q7'][-3:],self.path['q7'][-3:])
        self.assertEqual(run(.0005)['paths'],fleet['paths'])
        self.assertEqual(run(distance=lambda x,y:0. if 1.058<x[0]<1.068 else .01)['paths'],fleet['paths'])
        self.assertEqual(fleet['paths']['a']['time_s'][-1],5.)

    def test_launch_keeps_incumbent_if_shortcut_conflicts(self):
        from glueplan.fleet_launch import reserve_with_returns
        peer=dict(time_s=[0.,5.],q7=[[0.]*7,[5.]+[0.]*6],
                  events=[dict(phase='air',start=0.,end=5.,tool='n')])
        chains=dict(paths={'a':self.path,'b':peer},pending_connections=[],source_selections=[])
        def run(distance):
            return reserve_with_returns(chains,lambda r,q:q,distance,lambda *a:.4,
                                        lambda *a:.01,step_s=.5,max_trials=5,progress=lambda row:None)
        chosen=run(lambda x,y:.02)
        self.assertTrue(chosen['return_comparison']['accepted'])
        self.assertTrue(chosen['joint_verified'])
        def conflict(x,y):
            return 0. if .99<y[0]<1.6 and x[0]>1.02 else .02
        # Delaying the shorter chain would fit, but the only trial must fail.
        peer['time_s'][-1]=3.
        peer['q7'][-1][0]=3.
        peer['events'][0]['end']=3.
        rejected=reserve_with_returns(chains,lambda r,q:q,conflict,lambda *a:.4,
                                       lambda *a:.01,step_s=.5,max_trials=1,progress=lambda row:None)
        self.assertFalse(rejected['return_comparison']['accepted'])
        self.assertTrue(rejected['joint_verified'])
        self.assertEqual(rejected['report']['makespan_s'],5.)
        chains['pending_connections']=['pending']
        self.assertFalse(run(lambda x,y:.02)['joint_verified'])

    def test_compact_before_launch_moves_selection_clock_and_keeps_pending(self):
        from glueplan.park_links import compact_returns
        p=self.path
        p['time_s']+=[6.,7.,8.,9.,10.]
        p['q7']+=p['q7'][1:]
        p['events']+=[dict(e,start=e['start']+5.,end=e['end']+5.) for e in p['events']]
        chains=dict(paths={'r':p},source_selections=[dict(robot_id='r',time_s=t) for t in (3.,8.)],
                    pending_connections=['pending'],joint_verified=True)
        def run():
            return compact_returns(chains,lambda *a:.4,lambda *a:.01)
        out=run()
        self.assertFalse(out['joint_verified'])
        self.assertEqual(out['pending_connections'],['pending'])
        self.assertEqual(len(out['compact_returns']),2)
        self.assertAlmostEqual(out['paths']['r']['time_s'][-1],6.8)
        self.assertEqual([e['start'] for e in out['paths']['r']['events'] if e['phase']=='glue'],
                         [x['time_s'] for x in out['source_selections']])
        self.assertEqual(p['time_s'][-1],10.)
        chains['source_selections'].append(dict(robot_id='r',time_s=2.))
        self.assertEqual(len(run()['compact_returns']),1)
        chains['source_selections'].append(dict(robot_id='r',time_s=7.))
        self.assertIs(run(),chains)

    def test_long_dense_return_does_not_starve_other_arms(self):
        from glueplan.park_links import ranked_returns
        dense=dict(time_s=list(range(36)),q7=[[x]+[0.]*6 for x in [0.,*([2.]*16),0.,*([2.5]*18)]],
                   events=[dict(phase='air',start=1,end=34,tool='tip')])
        rows=list(ranked_returns({'a':dense,'b':self.path}))
        self.assertEqual([r['robot'] for r in rows[:3]],['a','b','a'])

    def test_fixed_clock_removes_park_before_simultaneous_glue(self):
        from glueplan.park_links import retain_process_clock
        from glueplan.fleet_export import transitions
        for e in self.path['events']:e['task']='curve'
        original=dict(paths={'a':self.path,'b':self.path},report=dict(passed=True,makespan_s=5.))
        def run(gap):
            return retain_process_clock(original,lambda *a:.4,lambda *a:.01,lambda r,q:q,lambda a,b:gap)
        result=run(.02)
        p=result['paths']['a']
        self.assertEqual(result['report']['makespan_s'],5.)
        self.assertEqual(result['fixed_clock_park']['saved_m'],4.)
        self.assertEqual(len(result['fixed_clock_park']['changes']),2)
        self.assertEqual([e for e in p['events'] if e['phase']=='glue'],[self.path['events'][2]])
        self.assertEqual(p['q7'][1],p['q7'][2])
        self.assertEqual(p['q7'][-3:],self.path['q7'][-3:])
        self.assertIs(run(.006),original)
        transitions('a',p,'n')

    def test_park_hold_can_be_moved_after_shortcut(self):
        from glueplan.park_links import retain_process_clock
        peer=dict(time_s=[0.,5.],q7=[[0.]*7,[5.]+[0.]*6],
                  events=[dict(phase='air',start=0.,end=5.,tool='n')])
        fleet=dict(paths={'arm':self.path,'peer':peer},report=dict(passed=True))
        def gap(x,y):return 0. if 1.7<y[0]<2.1 and x[0]<1.1 else .01
        out=retain_process_clock(fleet,lambda *a:.4,lambda *a:.01,lambda r,q:q,gap)
        self.assertFalse(out['fixed_clock_park']['changes'][0]['hold_before'])
        self.assertEqual(out['paths']['arm']['q7'][2],out['paths']['arm']['q7'][3])

    def test_joint_repair_keeps_bead_and_skips_intermediate_park(self):
        from glueplan.park_links import reassign_park_time
        parked=dict(time_s=[0.,1.],q7=[[0.]*7,[0.]*7],
                    events=[dict(phase='wait',start=0.,end=1.,tool='n')])
        original=dict(paths={'one':self.path,'two':parked},report=dict(passed=True,makespan_s=5.))
        def run(gap):
            return reassign_park_time(original,lambda *a:.4,lambda *a:.01,lambda r,q:q,lambda a,b:gap)
        result=run(.02)
        self.assertLess(result['report']['makespan_s'],5.)
        self.assertAlmostEqual(result['park_repair']['saved_s'],1.6)
        self.assertTrue(result['report']['passed'])
        self.assertIs(run(0.),original)

    def setUp(self):
        self.path=dict(time_s=[0.,1.,2.,3.,4.,5.],q7=[[x]+[0.]*6 for x in (0.,1.,0.,1.2,1.3,0.)],
            events=[dict(phase=k,start=a,end=b,tool='n')for k,a,b in
                    [('air',0.,1.),('air',1.,3.),('glue',3.,4.),('exit',4.,5.)]])
        self.link,=park_links({'robot':self.path})
    def test_two_distant_returns_on_one_clock(self):
        from glueplan.park_links import retain_process_clock
        p=self.path
        p['time_s']+= [6.,7.,8.,9.,10.]
        p['q7']+=p['q7'][1:]
        p['events']+=[dict(e,start=e['start']+5.,end=e['end']+5.) for e in p['events']]
        fleet=dict(paths={'r':p},report=dict(passed=True))
        out=retain_process_clock(fleet,lambda *a:.4,lambda *a:.01,lambda r,q:q,lambda a,b:.01)
        self.assertEqual(out['fixed_clock_park']['saved_m'],4.)
        self.assertEqual([e['start']for e in out['paths']['r']['events']if e['phase']=='glue'],[3.,8.])
    def test_dense_withdrawal_keeps_true_process_endpoints(self):
        p=dict(time_s=list(range(36)),
               q7=[[x]+[0.]*6 for x in [0.,*([1.]*16),0.,*([1.2]*18)]],
               events=[dict(phase='air',start=1,end=34,tool='tip')])
        links=list(park_links({'r':p}))
        pairs={(v['i'],v['j']) for v in links}
        self.assertEqual(len(pairs),len(links))
        self.assertIn((1,34),pairs)
        self.assertTrue(all(1<=i<17<j<=34 for i,j in pairs))
        self.assertFalse(any(v['i']==1 for v in park_links({'r':p},after=2)))

    def test_replaces_dry_home_visit(self):
        out=shortcut(self.path,self.link,lambda *a:.4,lambda *a:.002)
        self.assertAlmostEqual(out['saved_s'],1.6)
        self.assertAlmostEqual(out['link']['saved_m'],2.)
        self.assertEqual(out['path']['q7'][2:],self.path['q7'][3:])
        self.assertAlmostEqual(out['path']['events'][2]['end']-out['path']['events'][2]['start'],1.)
    def test_rejects_interior_contact_and_invalid_speed(self):
        self.assertIsNone(shortcut(self.path,self.link,lambda *a:.4,lambda t,q:0 if 1.03<q[0]<1.04 else .02))
        self.assertIsNone(shortcut(self.path,self.link,lambda *a:None,lambda *a:.02))
        self.assertFalse(list(park_links({'r':self.path},after=1.5)))
        self.path['events'][1]['phase']='glue'
        self.assertFalse(list(park_links({'r':self.path})))
