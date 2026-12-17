import unittest
from glueplan.fleet_repair import check_peers, schedule_trip


def line(xs,events=None):
    return dict(time_s=list(range(len(xs))),q7=[[x] for x in xs],
        events=[dict(start=a,end=b,phase=p,task=t)
                for a,b,p,t in (events or [(0,len(xs)-1,'air','A')])])


def pose(r,q):
    return q[0]


def distance(a,b):
    return abs(a-b)


class LearnedEntrySelection(unittest.TestCase):
    def test_compares_full_approach_and_glue_in_both_input_orders(self):
        from glueplan.fleet_repair import _rank_entries
        from glueplan.nearby_strokes import excursion_order
        route=line([0,1,0])
        cost=excursion_order({'w':route},[1.],lambda *args:[])
        def mode(tool,via,duration):
            stroke=dict(q7=[[1.],[2.]],source_u=[0.,1.],durations_s=[duration])
            return dict(robot='w',tool=tool,process=stroke,
                        bridges=[dict(index=0,via=via,u=0.)])
        a=mode('u',[],5.)
        b=mode('v',[[4.]],1.)
        c=mode('w',[],1.)
        unlinked=dict(robot='w',tool='x')
        for rows in ([unlinked,b,c,a],[a,c,unlinked,b]):
            data=_rank_entries(rows,cost)
            self.assertEqual(rows,[c,a,b,unlinked])
            self.assertEqual([d['time_estimate_s'][0]for d in data],[4.,8.,16.])
            self.assertEqual(data[0]['tool'],'w')
        # Entry at the other end retraces the same stroke with the gun off.
        c['bridges'][0]['u']=1.
        self.assertEqual(cost(c),(6.,6.,5.))

    def test_clock_slack_can_favour_a_more_distant_robot(self):
        from glueplan.fleet_repair import _rank_entries
        from glueplan.nearby_strokes import excursion_order
        paths={'free':line([0,1,0]),'busy':line([0]*11)}
        cost=excursion_order(paths,[1.],lambda *args:[])
        modes=[dict(robot=r,tool='x',bridges=[dict(index=0,via=[],u=0.)],
                    process=dict(q7=[[x],[x+1]],source_u=[0,1],durations_s=[1.]))
               for r,x in [('busy',1.),('free',2.)]]
        ranked=_rank_entries(modes,cost)
        self.assertEqual(ranked[0]['robot'],'free')
        self.assertEqual(ranked[0]['time_estimate_s'][0],0.)

    def test_only_local_wait_preserves_the_other_reservations(self):
        from glueplan.fleet_repair import _rank_entries
        from glueplan.nearby_strokes import excursion_order
        p=line([0,0,0,0,0,1,0],[(0,4,'wait',None),(4,6,'air',None)])
        score=excursion_order({'x':p},[1.],lambda *a:[0])
        def make(indices,duration):
            return dict(robot='x',tool='y',process=dict(q7=[[.5],[1.]],source_u=[0.,1.],
                        durations_s=[duration]),bridges=[dict(index=i,u=0.,via=[])for i in indices])
        early=make([6,4],2.)
        late=make([6],1.)
        order=[late,early]
        audit=_rank_entries(order,score)
        self.assertIs(order[0],early)
        self.assertEqual(early['bridges'][0]['index'],4)
        self.assertEqual([x['time_estimate_s'][0]for x in audit],[0.,2.5])
        self.assertEqual([i['index']for i in late['bridges']],[6])

    def test_protected_hold_is_not_spent(self):
        from glueplan.nearby_strokes import excursion_order
        path=line([0,0,0,1],[(0,2,'hold','protected'),(2,3,'air',None)])
        cost=excursion_order({'x':path},[1.],lambda *a:[0])
        stroke=dict(q7=[[1.],[2.]],source_u=[0.,1.],durations_s=[1.])
        self.assertEqual(cost(dict(robot='x',process=stroke,bridges=[
            dict(index=2,via=[],u=0.)])),(4.,4.,3.))

    def test_local_and_general_traces_compete_without_duplicates(self):
        from glueplan.fleet_repair import continuation_entries
        def item(x):
            return dict(robot='x',tool='y',task='k',
                        process=dict(q7=[[1.,0.],[2.,x]],source_u=[0.,1.]))
        local=dict(item(.3),local_turn=True)
        entries=continuation_entries([local,item(.1),item(.3000001)],{'k':[]},{'x':1})
        self.assertEqual(len(entries),2)
        self.assertTrue(entries[0]['local_turn'])
        self.assertNotEqual(entries[0]['mode_id'],entries[1]['mode_id'])

    def test_verified_local_proposal_passes_schedule_and_exports(self):
        from unittest.mock import patch
        import numpy as np
        from glueplan.fleet_repair import recover_missing
        from glueplan.fleet_export import recovery_rows
        path=line([0,1,0])
        trip=line([0,1,2,0],[(0,1,'air','k'),(1,2,'glue','k'),(2,3,'exit','k')])
        seed=dict(robot='r',tool='a',goal=0,index=0,q=[0.])
        feedback=dict(reason='no_local_step',blocked_u=.2,visited=1)
        def recover(*args,**kwargs):
            if not kwargs['process_hint']:
                return dict(stage='follow',feedback=feedback)
            proposal=dict(stage='static_pass',robot='r',anchor=0,trip=trip,samples=15)
            self.assertTrue(kwargs['accept_trip'](proposal))
            return proposal
        clock=dict(joint_verified=True,report=dict(makespan_s=3.),paths={'r':trip},
                   advance_s=0.,forecasts=[],rejected=[])
        patches=[patch('glueplan.route_recovery.local_entry_pools',return_value={'k':[seed]}),
                 patch('glueplan.approach_seed.approach_seed',return_value=dict(stage='budget',queries=5)),
                 patch('glueplan.route_recovery.recover_trip',side_effect=recover),
                 patch('glueplan.human_turn.human_turn_scores',return_value=np.array([.98])),
                 patch('glueplan.branch_trace.local_trace',return_value=dict(source_u=[0.,1.])),
                 patch('glueplan.branch_trace.branch_trace',side_effect=AssertionError()),
                 patch('glueplan.fleet_repair.schedule_trip',return_value=clock)]
        from contextlib import ExitStack
        with ExitStack() as stack:
            for ctx in patches:stack.enter_context(ctx)
            out=recover_missing({'r':path},{'k':[[0,0,0],[1,0,0]]},{('r','a'):None},
                None,None,pose,distance,allowed_waits=lambda *args:[])
        self.assertEqual(out['pending'],[])
        out['launch_owners']={}
        row=next(recovery_rows(out,[dict(seam_id='k',order=1,robot_id='r')],'id'))
        self.assertEqual(row['recovery_method'],'learned_local_turn')
        self.assertEqual(row['seed_queries'],0)
        self.assertEqual(out['attempts'][-1]['local_turn']['stage'],'static_pass')


    def _exercise_early_join(self, *, budget=600, wait=True, outcome='safe'):
        from contextlib import ExitStack
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from glueplan.fleet_repair import recover_missing
        path=(line([0,0,0,0,0,0,1,0],[(0,5,'wait',None),(5,7,'air',None)])
              if wait else line([0,1,0]))
        trip=line([0,1,2,0],[(0,1,'air','k'),(1,2,'glue','k'),(2,3,'exit','k')])
        seed=dict(robot='r',tool='a',goal=0,index=0,q=[0.])
        trace=dict(source_u=[0.,1.],q7=[[.5],[.8]],durations_s=[.5])
        calls=[]
        def recover(*args,**kw):
            data=args[4]
            if kw['process_hint'] is None:
                return dict(stage='follow',feedback=dict(reason='no_local_step',blocked_u=.2,visited=2))
            kw['on_trace'](dict(robot='r',tool='a',task='k',process=trace))
            if not data.get('bridges'):
                return dict(stage='connection')
            calls.append(('recheck',kw['anchors']))
            if outcome=='body':
                return dict(stage='connection')
            candidate=dict(stage='static_pass',robot='r',anchor=0,trip=trip,samples=15)
            if kw['accept_trip'](candidate):
                return candidate
            return dict(stage='peer_conflict')
        def entry(p,modes,**kwargs):
            self.assertTrue(modes[0]['local_turn'])
            calls.append(('entry',kwargs['budget']))
            if outcome=='miss' or (calls and calls[0][0]=='branch'):
                return dict(calls=kwargs['budget'],joined=False)
            return dict(calls=21,joined=True,mode_index=0,
                        bridge=dict(index=5,u=0.,via=[[.25]]))
        def branch(*a,**kw):
            calls.append(('branch',None))
        def schedule(*a,**kw):
            calls.append(('schedule',None))
            return dict(joint_verified=outcome!='peer',report=dict(makespan_s=9. if outcome=='later' else 7.),
                        paths={'r':trip},advance_s=0.,forecasts={},rejected=[])
        with ExitStack() as stack:
            for name,options in [
                ('route_recovery.local_entry_pools',dict(side_effect=lambda *a,allowed_owners=None:{'k':[seed]})),
                ('approach_seed.approach_seed',dict(return_value=dict(stage='budget',queries=2))),
                ('route_recovery.recover_trip',dict(side_effect=recover)),
                ('human_turn.human_turn_scores',dict(return_value=np.array([.98]))),
                ('branch_trace.local_trace',dict(return_value=trace)),
                ('branch_trace.branch_trace',dict(side_effect=branch)),
                ('fleet_repair.schedule_trip',dict(side_effect=schedule))]:
                stack.enter_context(patch('glueplan.'+name,**options))
            state=[]
            out=recover_missing({'r':path},{'k':[[0,0,0],[1,0,0]]},
                  {('r','a'):SimpleNamespace(mount=np.eye(4))},None,None,pose,distance,
                  allowed_waits=lambda *a:[0] if wait else [],entry_budget=budget,
                  entry_solver=entry,axis_speeds=np.ones(1),max_trials=1,on_accept=state.append)
        return out,calls,state

    def test_local_bridge_rechecks_geometry_clock_and_budget(self):
        out,calls,state=self._exercise_early_join()
        self.assertEqual(calls,[('entry',300),('recheck',0),('schedule',None)])
        self.assertEqual(out['pending'],[])
        self.assertEqual(state[0]['search_state']['entry_left']['r'],579)
        self.assertEqual(out['attempts'][-1]['method'],'learned_local_turn')

    def test_entry_failures_keep_branch_search_and_do_not_spend_twice(self):
        out,calls,_=self._exercise_early_join(outcome='miss')
        self.assertEqual(calls,[('entry',300),('branch',None),('entry',300)])
        self.assertEqual(out['pending'],['k'])
        for failure in ('peer','body'):
            out,calls,state=self._exercise_early_join(outcome=failure)
            self.assertIn(('branch',None),calls)
            self.assertFalse(state)
            self.assertEqual(out['pending'],['k'])
            self.assertEqual(sum(k=='entry' for k,_ in calls),1)
            if failure=='body':
                self.assertNotIn(('schedule',None),calls)

    def test_slower_join_must_compete_after_branch_search(self):
        out,calls,state=self._exercise_early_join(outcome='later')
        self.assertEqual(out['attempts'][0]['local_turn']['stage'],'time_deferred')
        self.assertEqual(calls[2:4],[('schedule',None),('branch',None)])
        self.assertEqual(calls[-1],('schedule',None))
        self.assertEqual(out['pending'],[])
        self.assertEqual(state[0]['search_state']['entry_left']['r'],579)
        self.assertEqual(sum(k=='entry' for k,_ in calls),1)

    def test_no_local_opportunity_preserves_fallback_order(self):
        for kwargs in (dict(wait=False),dict(budget=80),dict(budget=0)):
            out,calls,_=self._exercise_early_join(**kwargs)
            self.assertEqual(calls[0][0],'branch')
            self.assertEqual(out['pending'],['k'])


class RecoveryPriority(unittest.TestCase):
    def test_only_arms_with_process_candidates_count(self):
        from glueplan.fleet_repair import _recovery_priority
        def rank(rows):return _recovery_priority(rows,0,lambda x:(x['time'],1.))
        a=dict(robot='a',process={},time=5.)
        b=dict(robot='b',process={},time=1.)
        self.assertLess(rank([a,a,dict(robot='b')]),rank([b,a]))
        self.assertLess(rank([b]),rank([a]))
        self.assertLess(rank([dict(a,bridges=[1]),b]),rank([a]))
        self.assertLess(rank([b]),rank([dict(robot='a',score=0.)]))
        self.assertLess(rank([dict(robot='c',score=1.)]),rank([]))


class FleetRepair(unittest.TestCase):
    def test_dense_clock_matches_scalar_probes_for_different_fleet_sizes(self):
        import numpy as np
        from glueplan.fleet_repair import _grid, _sample_peers
        rng = np.random.default_rng(1629)
        paths = {}
        for i in range(6):
            times = [0.,.013+i*.003,1.25+i,14.73+i]
            q = rng.normal(size=(4,7)).tolist()
            if i==0:
                q = [q[0]]*4
            paths[str(i)] = dict(time_s=times,q7=q,
                                 events=[dict(start=0.,end=times[-1])])
            if len(paths) not in (2,4,6):
                continue
            def key(r,x):
                return r,x.tobytes()
            def run(dense,fail_at):
                calls = []
                def gap(a,b):
                    calls.append((a,b))
                    return .006 if len(calls)==fail_at else .007
                report = _sample_peers(paths,key,gap,.007,_grid(paths,.025),dense=dense)
                return report,calls
            for fail_at in (None,1,513):
                expected = run(False,fail_at)
                self.assertEqual(run(True,fail_at),expected)
                self.assertEqual(expected[0]['passed'],fail_at is None)

    def test_donor_can_restore_part_of_wait_without_changing_other_arms(self):
        from glueplan.fleet_repair import donor_clocks
        donor=line([0,0,1,2],[(0,1,'wait',None),(1,3,'air','B')])
        peer=line([.0,.0,1.,2.])
        receiver=line([0,0,0,0])
        paths={'a':donor,'b':peer,'c':receiver}
        def gap(a,b):
            return 0. if .7<a<1.4 and abs(a-b)<.3 else .05
        options=list(donor_clocks(paths,'a','c',.5,pose,gap))
        delay,trial=options[0]
        self.assertAlmostEqual(delay,.4)
        self.assertAlmostEqual(trial['a']['time_s'][-1],3.4)
        self.assertIs(trial['b'],peer)
        self.assertIs(trial['c'],receiver)
        self.assertTrue(check_peers({'a':trial['a'],'b':peer},pose,gap)['passed'])
        self.assertEqual(donor['time_s'],[0,1,2,3])
        donor['events'][0]['task']='protected'
        self.assertEqual(list(donor_clocks(paths,'a','c',.5,pose,gap)),[])

    def test_nonloop_transfer_qualifies_dry_chord_with_source_tool(self):
        from glueplan.fleet_repair import bypass_stroke
        p=line([0,1,2,3,4,5],[(0,1,'glue','A'),(1,2,'air','B'),(2,3,'glue','B'),
                              (3,4,'air','C'),(4,5,'glue','C')])
        p['q7']=[[q[0]*.004]+[0.]*6 for q in p['q7']]
        for e in p['events']:e['tool']='T' if e['start']<3 else 'U'
        self.assertIsNone(bypass_stroke(p,2,lambda *a:.5,lambda *a:0.))
        self.assertIsNone(bypass_stroke(p,2,lambda *a:None,lambda *a:.05))
        out=bypass_stroke(p,2,lambda *a:.5,lambda t,q:.05 if t=='T' else 0.)
        self.assertEqual(out['saved_s'],1.5)
        self.assertEqual([e['task'] for e in out['path']['events']],['A',None,'C','C'])
        self.assertEqual(out['path']['q7'],p['q7'][:2]+p['q7'][3:])
        self.assertEqual(p['events'][2]['phase'],'glue')

    def test_transfer_requires_a_closed_loop_and_a_shorter_safe_clock(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from glueplan.fleet_repair import rebalance_strokes,detachable_strokes
        a=line([0,1,2,3,1,0],[(0,1,'air','B'),(1,2,'air','B'),(2,3,'glue','B'),
                               (3,4,'exit','B'),(4,5,'exit','B')])
        b=line([10,10,10],[(0,1,'air','A'),(1,2,'glue','A')])
        for e in a['events']+b['events']:e['tool']='T'
        spec=SimpleNamespace(base_zero=np.eye(4))
        spec.base_zero[1,3]=1
        arms={('a','T'):spec,('b','T'):spec}
        paths={'a':a,'b':b}
        fleet=dict(paths=paths,pending=[],report=dict(passed=True))
        trip=line([10,11,12,10],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')])
        for e in trip['events']:e['tool']='T'
        def run(gap=distance,first=None,progress=None):
            proposal=dict(stage='static_pass',robot='b',trip=trip,anchor=0,samples=9)
            def connect(*args,accept_trip,**kw):
                if first is not None and accept_trip(dict(proposal,trip=first,anchor=1)):
                    return dict(proposal,trip=first,anchor=1)
                return proposal if accept_trip(proposal) else dict(stage='peer_conflict')
            with patch('glueplan.trace_proposals.trace_proposals',return_value=iter([dict(process={})])), \
                 patch('glueplan.route_recovery.recover_trip',side_effect=connect):
                return rebalance_strokes(fleet,{'A':[],'B':[]},arms,None,None,pose,gap,centre_y=0.,limit=1,progress=progress)
        self.assertEqual(list(detachable_strokes(a)),[(2,3,1,3)])
        rejected=[]
        self.assertIs(run(progress=rejected.append),fleet)
        self.assertEqual((rejected[-1]['stage'],rejected[-1]['failure']),
                         ('fleet_transfer_rejected','no_time_gain'))
        from copy import deepcopy
        slow=deepcopy(trip)
        trip['time_s']=[0.,.5,1.,1.5]
        for e in trip['events']:
            e['start']/=2
            e['end']/=2
        self.assertIs(run(lambda x,y:0.),fleet)
        rows=[]
        out=run(first=slow,progress=rows.append)
        self.assertEqual((rows[-1]['stage'],rows[-1]['anchor'],rows[-1]['failure']),
                         ('fleet_transfer_retry',1,'no_time_gain'))
        self.assertEqual(out['report']['makespan_s'],3.5)
        self.assertEqual([e['task']for e in out['paths']['b']['events']if e['phase']=='glue'],['B','A'])
        self.assertFalse(any(e['task']=='B' for e in out['paths']['a']['events']))
        self.assertEqual(a['events'][2]['task'],'B')
        a['q7'][4]=[1.1]
        self.assertFalse(list(detachable_strokes(a)))

    def test_original_block_survives_exhausted_approach(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        paths={'a':line([0,1,2]),'b':line([8,9,10])}
        seed=dict(robot='a',tool='t',index=0,goal=0,q=[0.])
        curve=[[0.,0.,0.],[.02,0.,0.]]
        def run(reason,visited=1):
            blocked=dict(stage='follow',feedback=dict(reason=reason,blocked_u=.5,visited=visited))
            with patch('glueplan.route_recovery.local_entry_pools',return_value={'B':[seed]}), \
                 patch('glueplan.route_recovery.recover_trip',side_effect=[blocked,dict(stage='refine',feedback=dict(reason='static'))]) as test, \
                 patch('glueplan.approach_seed.approach_seed',return_value=dict(stage='budget',queries=30)), \
                 patch('glueplan.branch_trace.branch_trace',return_value=dict(source_u=[0.,1.])) as trace:
                out=recover_missing(paths,{'B':curve},{('a','t'):None},None,None,pose,distance,
                    allowed_waits=lambda *args:[],axis_speeds=[1.])
            self.assertEqual(out['pending'],['B'])
            self.assertEqual(test.call_count,1+trace.call_count)
            if trace.called:
                self.assertEqual(trace.call_args.kwargs['expand_blocked'],visited==0)
                self.assertEqual(trace.call_args.kwargs['turn'] is None,visited==0)
            return out
        self.assertEqual(run('ik')['human_turn_forwards'],0)
        self.assertTrue(run('no_local_step',0)['attempts'][0]['seed_expansion_allowed'])
        result=run('no_local_step')
        self.assertEqual(result['human_turn_forwards'],1)
        row=result['attempts'][0]
        self.assertEqual(row['branch_seed'],'original')
        self.assertFalse(row['seed_expansion_allowed'])
        self.assertEqual(row['human_turn']['blocked_u'],.5)
        self.assertEqual(row['branch_status'],'refine')

    def test_local_choices_before_branch_and_no_duplicate_follow(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        paths={'a':line([0,1,2]),'b':line([8,9,10])}
        seeds=[dict(robot=r,tool='t',index=0,goal=0,q=[0.]) for r in paths]
        calls=[]
        def follow(task,curve,path,arm,seed,*args,**kwargs):
            calls.append(('follow',seed['robot']))
            return dict(stage='follow',feedback=dict(reason='no_local_step',blocked_u=.5))
        def branch(path,arm,curve,seed,*args,**kwargs):
            calls.append(('branch',seed['robot']))
            return dict(stage='blocked',queries=1)
        with patch('glueplan.route_recovery.local_entry_pools',return_value={'B':seeds}), \
             patch('glueplan.route_recovery.recover_trip',side_effect=follow), \
             patch('glueplan.approach_seed.approach_seed',side_effect=branch):
            result=recover_missing(paths,{'B':[]},{(r,'t'):None for r in paths},
                None,None,pose,distance,allowed_waits=lambda *args:[],axis_speeds=[1.])
        self.assertEqual(calls,[('follow','a'),('follow','b'),('branch','a'),('branch','b')])
        self.assertEqual(result['pending'],['B'])

    def test_park_group_avoids_early_peer_then_restores_relative_clock(self):
        group=line([0,1,2,3,0],[(0,1,'air','B'),(1,2,'glue','B'),
                               (2,3,'glue','C'),(3,4,'exit','C')])
        for e in group['events']:e['tool']='T'
        a=line([0,0,0,0,0,0,-1,0],[(0,5,'wait',None),(5,7,'air','A')])
        b=line([8,8,8,8,8,8,8,8])
        for e in a['events']+b['events']:e['tool']='T'
        trial=dict(stage='static_pass',robot='a',anchor=5,trip=group)
        def run():
            return schedule_trip(dict(a=a,b=b),trial,pose,distance,waits=[0],
                                 peer_waits=lambda *args:[],step=.025)
        first=run()
        self.assertEqual(first['clock_delay_s'],0.)
        self.assertEqual(first['report']['makespan_s'],7.)
        b['q7']=[[8],[1],[1],[8],[8],[8],[8],[8]]
        second=run()
        self.assertGreater(second['clock_delay_s'],0.)
        self.assertTrue(check_peers(second['paths'],pose,distance,step=.025)['passed'])
        self.assertEqual(second['paths']['a']['time_s'][-1],second['paths']['b']['time_s'][-1])
        self.assertEqual([e['task']for e in second['paths']['a']['events'] if e['phase']=='glue'],['B','C'])
        self.assertEqual(a['time_s'][-1],7)

    def test_restore_passage_by_shortening_only_qualified_air(self):
        a=line([0,1,2,3,3,3,3,3,3],[(0,2,'air','A'),(2,3,'glue','A'),(3,8,'wait',None)])
        b=line([9,9,9,9,1,9,9,9,9])
        trip=line([0,-1,-2,0],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')])
        for e in a['events']+trip['events']:e['tool']='example'
        trial=dict(self.extra,anchor=0,trip=trip)
        def blocked(x,y):
            return 0. if abs(x-1)<.05 and abs(y-1)<.05 else .1
        def run(dt):
            return schedule_trip(dict(a=a,b=b),trial,pose,blocked,waits=[2],
                                 qualified_air_duration=lambda *args:dt)
        self.assertFalse(run(1.)['joint_verified'])
        result=run(.5)
        self.assertTrue(result['joint_verified'])
        self.assertGreater(result['air_saved_s'],0)
        revised=result['paths']['a']
        self.assertEqual(revised['time_s'][-1],8.)
        self.assertEqual([e['end']-e['start'] for e in revised['events'] if e['phase']=='glue'],[1.,1.])
        self.assertEqual(a['time_s'],list(range(9)))
        self.assertEqual(trip['time_s'],list(range(4)))
        self.assertFalse(run(float('nan'))['joint_verified'])

    def test_shift_only_peer_work_between_free_waits(self):
        a=line([0,0,0])
        b=line([4,4,2,4,4],[(0,1,'wait',None),(1,3,'glue','old'),(3,4,'wait',None)])
        extra=dict(self.extra,anchor=1,trip=line([0,2,3,0],
            [(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')]))
        def blocked(x,y):
            return 0. if abs(x-2.)<.02 and abs(y-2.)<.02 else .1
        result=schedule_trip(dict(a=a,b=b),extra,pose,blocked,
                             peer_waits=lambda r,p:[0,2] if r=='b' else [])
        self.assertTrue(result['joint_verified'])
        self.assertGreater(result['peer_shift_s']['b'],0.)
        peer=result['paths']['b']
        self.assertEqual(peer['time_s'][-1],4.)
        self.assertAlmostEqual(peer['events'][1]['end']-peer['events'][1]['start'],2.)
        self.assertEqual(peer['q7'],b['q7'])
        from glueplan.fleet_repair import _yield_between_waits
        self.assertFalse(list(_yield_between_waits(b,[0],2.,3.,.5)))
        b['events'][2]['task']='protected'
        self.assertFalse(list(_yield_between_waits(b,[0,2],2.,3.,.5)))

    def test_retry_only_after_peer_moves_and_rebind_exact_air_anchor(self):
        from glueplan.fleet_repair import retry_peer_conflicts
        p=line([0,0,0,0,1,0],[(0,3,'wait',None),(3,5,'air','A')])
        fleet=dict(paths={'a':p,'b':line([2,2])},pending=['B','C'])
        def retry():
            return retry_peer_conflicts(fleet,[self.extra,self.extra],pose,distance)
        self.assertFalse(retry()['peer_retry']['accepted'])
        fleet['paths']['b']=line([9,9])
        result=retry()
        self.assertEqual(result['pending'],['C'])
        self.assertEqual(result['peer_retry']['tested'],1)
        self.assertEqual(result['peer_retry']['accepted'][0]['anchor'],4)
        self.assertEqual(result['peer_retry']['accepted'][0]['advance_s'],3.)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(fleet['pending'],['B','C'])
        fleet['paths']['a']=line([0,1,0],[(0,2,'glue','A')])
        self.assertEqual(retry()['peer_retry']['tested'],0)
        fleet['paths']['a']=line([0,1.00000001,0])
        self.assertEqual(retry()['peer_retry']['tested'],0)

    def test_terminal_extension_waits_for_clearance_and_checks_parked_peer(self):
        from glueplan.fleet_repair import _terminal_slot
        paths=dict(a=line([0,0]),b=line([2,2,2,2,2,2,5]))
        trip=line([0,2,2,0],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')])
        def slot(extend):
            return _terminal_slot(paths,'a',trip,pose,distance,.1,.025,.5,extend=extend)
        self.assertIsNone(slot(False))
        outcome=slot(True)
        self.assertEqual(outcome['terminal_delay_s'],3.5)
        self.assertEqual(outcome['report']['makespan_s'],7.5)
        self.assertEqual(outcome['paths']['b'],paths['b'])
        paths['b']=line([2]*7)
        self.assertIsNone(slot(True))

    def test_terminal_slot_preserves_other_arms_and_original_prefix(self):
        # The peer blocks the requested anchor time but later moves away.
        paths=dict(a=line([0,0,0,0]),b=line([3,2,4,5,6,6,6,6,6]))
        proposal=dict(self.extra,anchor=0,
            trip=line([0,2,3,0],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')]))
        result=schedule_trip(paths,proposal,pose,distance,peer_waits=lambda r,p:[])
        self.assertTrue(result['joint_verified'])
        self.assertEqual(result['anchor'],3)
        self.assertEqual(result['terminal_delay_s'],0.)
        self.assertEqual(result['paths']['a']['q7'][:4],paths['a']['q7'])
        self.assertEqual(result['paths']['b'],paths['b'])
        self.assertEqual(result['report']['makespan_s'],8)

    def test_terminal_slot_cannot_teleport_or_overrun(self):
        from glueplan.fleet_repair import _terminal_slot
        paths=dict(a=line([1,0]),b=line([9]*9))
        def slot():
            return _terminal_slot(paths,'a',self.extra['trip'],pose,distance,.007,.025,.5)
        self.assertIsNone(slot())
        paths['a']=line([0,1])
        paths['b']=line([9,9,9])
        self.assertIsNone(slot())
        paths['b']=line([9,9,2,4,5,6,7,8,9])
        candidate=slot()
        self.assertGreater(candidate['terminal_delay_s'],0.)
        self.assertTrue(candidate['report']['passed'])
        self.assertEqual(candidate['paths']['a']['events'][1]['phase'],'wait')

    def test_adjacent_free_waits_can_absorb_one_trip(self):
        path=line([0,0,0,0,1,0],[(0,2,'wait',None),(2,3,'wait',None),(3,5,'air','A')])
        paths=dict(a=path,b=line([10,10]))
        trip=dict(self.extra,anchor=4)
        result=schedule_trip(paths,trip,pose,distance,waits=[0,1])
        self.assertEqual(result['advance_s'],3.)
        self.assertEqual(result['report']['makespan_s'],5.)
        self.assertEqual(len(path['events']),3)
        protected=schedule_trip(paths,trip,pose,distance,waits=[1])
        self.assertEqual(protected['advance_s'],1.)
        path['events'][0]['tool']='other'
        self.assertEqual(schedule_trip(paths,trip,pose,distance,waits=[0,1])['advance_s'],1.)
        del path['events'][0]['tool']
        path['q7'][1]=[.5]
        with self.assertRaisesRegex(ValueError,'Wait contains motion'):
            schedule_trip(paths,trip,pose,distance,waits=[0,1])

    def test_opening_direct_stream_commits_before_next_stroke(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        snapshots=[]
        paths=dict(self.paths,b=line([10]*10))
        def stream(current,missing):
            yield dict(task='B',robot='a',tool='gun',mode_id='one',method='opening_rail',process={})
            self.assertEqual(snapshots[0]['pending'],['C'])
            self.assertTrue(snapshots[0]['report']['passed'])
            self.assertTrue(snapshots[0]['search_state']['opening_available'])
            self.assertEqual(set(missing),{'B','C'})
            yield dict(task='B',robot='a',tool='gun',mode_id='two',method='opening',process={})
        with patch('glueplan.route_recovery.recovery_seeds',return_value={'B':[],'C':[]}), \
             patch('glueplan.route_recovery.recover_trip',return_value=dict(self.extra,samples=15)) as trip:
            result=recover_missing(paths,{'B':[],'C':[]},{('a','gun'):None},None,None,pose,distance,
                allowed_waits=lambda r,p:[],opening_search=stream,on_accept=snapshots.append)
        self.assertEqual(trip.call_count,1)
        self.assertEqual(result['pending'],['C'])
        self.assertEqual(result['attempts'][0]['method'],'opening_direct')
        self.assertEqual(result['report']['makespan_s'],9.)

    def test_opening_commit_removes_completed_stroke_from_live_neighbors(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        for other in (line([10]*10),self.paths['b']):
            with self.subTest(horizon=other['time_s'][-1]):
                traces=[dict(task=t,robot='a',tool='gun',process={}) for t in ('B','C')]
                state=dict(entry_left={'a':0,'b':0},searched=[],entries=[],branched=[],
                           static_failures=[],traces=traces,projected=[],opening_available=True)
                options=[dict(t,mode_id=t['task'],method=m)
                         for t,m in zip(traces,('opening','other'))]
                seen=[]
                def recover(task,*args,**kw):
                    if kw['anchors']==2:return dict(self.extra,samples=15)
                    if task=='C':seen.append([m['task'] for m in kw['nearby']])
                    return dict(stage='connection')
                def seeds(paths,pending,*a,**kw):return {k:[] for k in pending}
                with patch('glueplan.route_recovery.recovery_seeds',side_effect=seeds), \
                     patch('glueplan.route_recovery.recover_trip',side_effect=recover):
                    result=recover_missing(dict(self.paths,b=other),{'B':[],'C':[]},
                        {('a','gun'):None},None,None,pose,distance,allowed_waits=lambda *a:[],
                        search_state=state,opening_search=lambda *a:options)
                self.assertEqual(result['pending'],['C'])
                self.assertEqual(seen[-1],['C'])

    def test_slow_direct_link_survives_failed_full_repair(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        option=dict(task='B',robot='a',tool='gun',mode_id='one',method='opening',process={})
        with patch('glueplan.route_recovery.recovery_seeds',side_effect=lambda *a,**k:{'B':[]}), \
             patch('glueplan.route_recovery.recover_trip',side_effect=[
                  dict(self.extra,samples=15),dict(stage='connection')]) as trip:
            result=recover_missing(self.paths,{'B':[]},{('a','gun'):None},None,None,pose,distance,
                allowed_waits=lambda r,p:[],opening_search=lambda *args:[option])
        self.assertEqual(trip.call_count,2)
        self.assertEqual(result['pending'],[])
        self.assertEqual(result['attempts'][-1]['method'],'opening_coverage')
        self.assertEqual(result['attempts'][-1]['added_s'],3.)
        self.assertEqual(result['report']['makespan_s'],7.)
        self.assertTrue(check_peers(result['paths'],pose,distance)['passed'])
        self.assertEqual(result['projected_traces'],[option])

    def test_coverage_rechecks_second_link_on_updated_clock(self):
        import json
        from unittest.mock import patch
        from copy import deepcopy
        from glueplan.fleet_repair import recover_missing
        options=[dict(task=t,robot='a',tool='gun',mode_id=t,method='opening',process={})
                 for t in ('B','C')]
        def direct(*args,**kwargs):
            if kwargs.get('anchors')!=2:return dict(stage='connection')
            proposal=dict(deepcopy(self.extra),samples=15)
            for event in proposal['trip']['events']:event['task']=args[0]
            return proposal
        snapshots=[]
        with patch('glueplan.route_recovery.recovery_seeds',
                   side_effect=lambda paths,pending,*a,**k:{t:[] for t in pending}), \
             patch('glueplan.route_recovery.recover_trip',side_effect=direct):
            result=recover_missing(self.paths,{'B':[],'C':[]},{('a','gun'):None},None,None,pose,distance,
                allowed_waits=lambda r,p:[],opening_search=lambda *args:options,on_accept=snapshots.append)
            first=json.loads(json.dumps(snapshots[0]))
            self.assertEqual(first['pending'],['C'])
            resumed=recover_missing(first['paths'],{'B':[],'C':[]},{('a','gun'):None},None,None,
                pose,distance,allowed_waits=lambda r,p:[],search_state=first['search_state'])
        self.assertEqual(resumed['pending'],[])
        self.assertEqual(resumed['paths'],result['paths'])
        self.assertEqual(resumed['report'],result['report'])
        self.assertEqual(result['pending'],[])
        tasks=[e['task'] for e in result['paths']['a']['events'] if e['phase']=='glue']
        self.assertEqual(sorted(tasks),['B','C'])
        self.assertEqual(result['report']['makespan_s'],10.)

    def test_delete_only_dry_loop_after_peer_review(self):
        from glueplan.fleet_repair import shorten_return
        a=line([4,3,2,0,2,3,4],[(0,1,'glue','P'),(1,3,'exit','P'),
                                 (3,5,'air','Q'),(5,6,'glue','Q')])
        paths=dict(a=a,b=line([9,9]))
        result=shorten_return(paths,'a','Q',pose,distance)
        self.assertEqual(result['saved_s'],2.)
        self.assertEqual(result['paths']['a']['q7'],[[4],[3],[2],[3],[4]])
        self.assertEqual(result['paths']['a']['events'][-1]['start'],3.)
        paths['b']=line([9,9,9,3,9])
        self.assertIsNone(shorten_return(paths,'a','Q',pose,distance))
        self.assertEqual(a['time_s'][-1],6)
        a['events'][1]['phase']='wait'
        self.assertIsNone(shorten_return(dict(a=a,b=line([9,9])),'a','Q',pose,distance))

    def setUp(self):
        self.paths={'a':line([0,0,0,1,0],[(0,2,'wait',None),(2,4,'air','A')]),
                    'b':line([10,10])}
        self.extra=dict(stage='static_pass',robot='a',anchor=3,
            trip=line([1,2,3,1],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')]))

    def test_use_beginning_of_free_wait_when_late_launch_hits_peer(self):
        paths=dict(a=line([0]*8+[1,0],[(0,7,'wait',None),(7,9,'air','A')]),
                   b=line([5]*5+[2,2,2,5]))
        proposal=dict(self.extra,anchor=7,
            trip=line([0,2,3,0],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')]))
        out=schedule_trip(paths,proposal,pose,distance,waits=[0])
        self.assertTrue(out['joint_verified'])
        self.assertTrue(out['rejected'])
        self.assertEqual(out['advance_s'],7.)
        events=out['paths']['a']['events']
        self.assertEqual(events[-1],paths['a']['events'][-1])
        self.assertEqual((events[-2]['phase'],events[-2]['start'],events[-2]['end']),('wait',3.,7.))
        self.assertEqual(out['paths']['a']['time_s'][-1],9.)
        self.assertEqual(paths['a']['events'][0]['end'],7)

    def test_compare_delayed_launch_only_accepts_faster_verified_insertions(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import _compare_active_insertions
        def candidate(*args,accept_trip,**kw):
            accept_trip(self.extra)
            return self.extra
        def choose(bound):
            return _compare_active_insertions(self.paths,'B',[],[dict(robot='a',tool='t')],
                {('a','t'):None},None,None,pose,distance,lambda r,p:[],None,
                dict(report=dict(makespan_s=bound)),4)
        with patch('glueplan.route_recovery.recover_trip',side_effect=candidate):
            winner=choose(8)
            self.assertEqual(winner[-1]['report']['makespan_s'],7.)
            self.assertIsNone(choose(7))
            self.paths['b']=line([2.5,2.5])
            self.assertIsNone(choose(8))

    def test_undelayed_idle_launch_that_controls_finish_competes_with_moving_arm(self):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        self.paths['b']=line([10,10],[(0,1,'hold',None)])
        seeds=[dict(robot=r,tool='t',index=i,goal=0,q=[0])for r,i in [('b',0),('a',3)]]
        def candidate(task,curve,path,arm,seed,*args,accept_trip,**kw):
            if seed['robot']=='a':
                trial=dict(self.extra,samples=5)
            else:
                trip=line([10,11,12,10],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')])
                trip['time_s'][-1]=9
                trip['events'][-1]['end']=9
                trial=dict(stage='static_pass',robot='b',anchor=0,trip=trip,samples=5)
            self.assertTrue(accept_trip(trial))
            return trial
        with patch('glueplan.route_recovery.recover_trip',side_effect=candidate), \
             patch('glueplan.route_recovery.recovery_seeds',return_value={'B':seeds}):
            fleet=recover_missing(self.paths,{'B':[]},{('a','t'):None,('b','t'):None},
                                  None,None,pose,distance,allowed_waits=lambda *a:[])
        self.assertEqual(fleet['pending'],[])
        self.assertEqual(fleet['attempts'][0]['robot'],'a')
        self.assertEqual(fleet['report']['makespan_s'],7.)

    def test_first_trip_on_unassigned_arm_has_no_dummy_tail_and_checks_all_peers(self):
        paths=dict(a=line([1,1],[(0,1,'hold',None)]),b=line([10,10]),
                   c=line([20,20]),d=line([30,30]))
        proposal=dict(self.extra,anchor=0)
        out=schedule_trip(paths,proposal,pose,distance)
        self.assertTrue(out['joint_verified'])
        self.assertEqual(out['report']['makespan_s'],3.)
        self.assertEqual(len(out['report']['checks']),6)
        paths['d']=line([2.5,2.5])
        failed=schedule_trip(paths,proposal,pose,distance)
        self.assertFalse(failed['joint_verified'])
        self.assertEqual(failed['rejected'][0]['pair'],('a','d'))
        self.assertEqual(paths['a']['events'][0]['phase'],'hold')

    def test_first_trip_can_rephase_without_changing_joint_path(self):
        paths=dict(a=line([1,1],[(0,1,'hold',None)]),b=line([5,2,5]),
                   c=line([20,20]),d=line([30,30]))
        proposal=dict(self.extra,anchor=0)
        for p in [paths['b'],paths['c'],paths['d'],proposal['trip']]:
            for e in p['events']:
                e['tool']='outlet'
        out=schedule_trip(paths,proposal,pose,distance,peer_waits=lambda r,p:[])
        self.assertTrue(out['joint_verified'])
        self.assertTrue(out['rejected'])
        self.assertGreater(sum(out['launch_offsets'].values()),0.)
        self.assertEqual(len(out['report']['checks']),6)
        for r in ('a','b'):
            expected=proposal['trip'] if r=='a' else paths[r]
            self.assertEqual(out['paths'][r]['q7'][-len(expected['q7']):],expected['q7'])

    def test_last_pose_and_between_knots(self):
        result=check_peers({'a':line([0,0]),'b':line([1,1,-1])},pose,distance)
        self.assertFalse(result['passed'])
        self.assertEqual(result['time_s'],1.5)

    def test_every_pair_and_earliest_finish(self):
        self.paths.update(c=line([20,20]),d=line([30,30]))
        out=schedule_trip(self.paths,self.extra,pose,distance,waits=[0])
        self.assertEqual(out['advance_s'],2)
        self.assertEqual(out['report']['makespan_s'],5)
        self.assertEqual(len(out['report']['checks']),6)
        self.assertEqual(self.paths['a']['time_s'][-1],4)

    def test_retry(self):
        self.paths['b']=line([4,4,2,4,4,4])
        out=schedule_trip(self.paths,self.extra,pose,distance,waits=[0])
        self.assertTrue(out['joint_verified'])
        self.assertEqual(out['advance_s'],1.5)
        self.assertEqual(len(out['rejected']),1)

    def test_no_valid_time(self):
        self.paths['b']=line([2,2])
        out=schedule_trip(self.paths,self.extra,pose,distance)
        self.assertFalse(out['joint_verified'])
        self.assertNotIn('paths',out)

    def test_duplicate_on_other_robot(self):
        self.paths['b']=line([10,10],[(0,1,'glue','B')])
        with self.assertRaises(ValueError):
            schedule_trip(self.paths,self.extra,pose,distance)

    def test_forecast_ranks_equal_finishes_only(self):
        self.paths['b']=line([4,4,2,4,4,4,4,4,4,4])
        def forecast(candidate,pair,t):
            self.assertEqual(set(pair),{'a','b'})
            self.assertAlmostEqual(t,2.)
            end=candidate['a']['time_s'][-1]
            return {'collision_risk_score':abs(end-6)/3}
        out=schedule_trip(self.paths,self.extra,pose,distance,waits=[0],forecast=forecast)
        self.assertEqual(out['advance_s'],1.)
        self.assertTrue(out['joint_verified'])
        self.assertEqual(len(out['forecasts']),4)

    def test_distinct_completion_times_skip_risk_without_skipping_clearance(self):
        self.paths['b']=line([4,4,2,4,4,4])
        def unused(*args):
            self.fail('A prediction cannot reorder a singleton')
        trial=schedule_trip(self.paths,self.extra,pose,distance,waits=[0],forecast=unused)
        reference=schedule_trip(self.paths,self.extra,pose,distance,waits=[0])
        self.assertEqual(trial,reference)
        self.assertEqual(len(trial['rejected']),1)
        self.assertEqual(trial['advance_s'],1.5)

    def test_only_same_horizon_alternatives_are_compared(self):
        self.paths['b']=line([4,4,2,4,4,4,4])
        calls=[]
        def rank(candidate,pair,t):
            end=candidate['a']['time_s'][-1]
            calls.append(end)
            return {'collision_risk_score':6-end}
        result=schedule_trip(self.paths,self.extra,pose,distance,waits=[0],forecast=rank)
        self.assertEqual(sorted(calls),[5.5,6.])
        self.assertEqual(result['advance_s'],1.)
        self.assertEqual(result['report']['makespan_s'],6.)
        self.assertEqual(set(result['forecasts']),{1.,1.5})

    def test_tied_risk_preserves_larger_advance_and_invalid_score_fails(self):
        self.paths['b']=line([4,4,2,4,4,4,4,4,4,4])
        out=schedule_trip(self.paths,self.extra,pose,distance,waits=[0],
                          forecast=lambda *a:dict(collision_risk_score=.5))
        self.assertEqual(out['advance_s'],1.5)
        with self.assertRaisesRegex(ValueError,'risk score'):
            schedule_trip(self.paths,self.extra,pose,distance,waits=[0],
                          forecast=lambda *a:dict(collision_risk_score=float('nan')))

    def test_risk_never_grants_clearance(self):
        self.paths['b']=line([2,2])
        out=schedule_trip(self.paths,self.extra,pose,distance,waits=[0],
                          forecast=lambda *args:dict(collision_risk_score=0.))
        self.assertFalse(out['joint_verified'])
        self.assertEqual(len(out['rejected']),5)

    def test_shift_active_arm_within_idle_tail_after_collision(self):
        self.paths['b']=line([5,5,5,5,5,3,5,5,5,5])
        for p in [*self.paths.values(),self.extra['trip']]:
            for e in p['events']:e['tool']='t'
        self.assertFalse(schedule_trip(self.paths,self.extra,pose,distance)['joint_verified'])
        out=schedule_trip(self.paths,self.extra,pose,distance,peer_waits=lambda r,p:[])
        self.assertTrue(out['joint_verified'])
        self.assertGreater(out['launch_offsets']['a'],0)
        self.assertEqual(out['report']['makespan_s'],9.)
        self.assertEqual(out['paths']['a']['q7'][1:],[*self.paths['a']['q7'][:4],[2],[3],[1],[0]])

    def test_preserve_prefix_extend_peer_pause(self):
        self.paths['b']=line([5,5,5,5,5,3,5],[(0,3,'hold',None),(3,6,'air','C')])
        bad=schedule_trip(self.paths,self.extra,pose,distance)
        self.assertFalse(bad['joint_verified'])
        trial=schedule_trip(self.paths,self.extra,pose,distance,peer_waits=lambda r,p:[0])
        self.assertTrue(trial['joint_verified'])
        self.assertEqual(trial['extended_pauses'],{'b':0})
        self.assertEqual(trial['paths']['b']['events'][0]['end'],6)
        self.assertEqual(self.paths['b']['events'][0]['end'],3)

    def test_missing_distance(self):
        with self.assertRaises(ValueError):
            check_peers(self.paths,pose,lambda a,b:float('nan'))
