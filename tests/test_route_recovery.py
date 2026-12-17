import unittest
import numpy as np
from glueplan.route_recovery import recovery_seeds, follow_seed


class Arm:
    axis_bounds = np.tile([-1.,1.],(7,1))
    def process_point(self,q):
        return q[:3],None,None
    def point_and_jacobian(self,q):
        return q[:3],np.array([0.,0.,1.]),np.eye(3,7),np.zeros((3,7))


class Recovery(unittest.TestCase):
    def test_reconstructed_seed_lands_on_rail_stop_in_both_directions(self):
        from glueplan.rail_seeds import follow_target
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                arm=Arm()
                arm.axis_bounds=arm.axis_bounds.copy()
                arm.axis_bounds[0]=sorted([sign*.9,sign*4.1])
                q=[3.*sign]+[0.]*6
                path=dict(q7=[q,q],time_s=[0.,1.],events=[dict(phase='air',start=0.,end=1.)])
                target=[.8*sign,0.,0.]
                seed,=recovery_seeds({'A':path},{'line':[target]},{('A','T'):arm},
                                     nearest_if_empty=True)['line']
                self.assertEqual(seed['q'][0],.9*sign)
                self.assertEqual(q[0],3.*sign)
                self.assertIsNone(follow_target(arm,seed['q'],target))
                outside=[np.nextafter(.9*sign,0.)]+[0.]*6
                with self.assertRaises(ValueError):
                    follow_target(arm,outside,target)

    def test_late_outlet_uses_remaining_entry_budget_and_rechecks_bridge(self):
        from glueplan.fleet_repair import recover_missing,continuation_entries
        from unittest.mock import patch
        q=lambda x:[x]+[0.]*6
        arm=Arm()
        arm.mount=np.eye(4)
        path=dict(time_s=[0.,1.,2.,3.],q7=[q(0.),q(.4),q(.42),q(0.)],
                  events=[dict(start=float(i),end=i+1.,phase=s,task='old',tool='T')
                          for i,s in enumerate(('air','glue','exit'))])
        curves={'old':[[.4,0.,0.],[.42,0.,0.]],'new':[[.43,0.,0.],[.44,0.,0.]]}
        trace=dict(task='new',robot='A',tool='T',process=dict(source_u=[0.,1.],q7=[q(.43),q(.44)]))
        prior=dict(trace,process=dict(source_u=[0.,.5,1.],q7=[q(.43),q(.435),q(.44)]))
        self.assertEqual(continuation_entries([trace],{'new':[prior]},{'A':2}),[])
        self.assertEqual(continuation_entries([trace],{'new':[]},{'A':0}),[])
        state=dict(entry_left={'A':2},searched=['A'],entries=[],branched=[],static_failures=[],
                   traces=[trace],projected=[],opening_available=False)
        seen=[]
        def connect(path,group,**kw):
            seen.append((group[0]['method'],kw['budget']))
            return dict(calls=1,joined=True,mode_index=0,bridge=dict(index=1,u=0.,via=[q(.41)]))
        with patch('glueplan.route_recovery.local_entry_pools',side_effect=lambda *a,allowed_owners=None:{'new':[]}):
            result=recover_missing({'A':path},curves,{('A','T'):arm},lambda *a:.05,lambda *a:.1,
                lambda r,q:q,lambda *a:.05,allowed_waits=lambda *a:[],search_state=state,
                max_trials=1,entry_solver=connect,entry_budget=5)
        self.assertEqual(seen,[('continuation_entry',2)])
        self.assertEqual(result['pending'],[])
        self.assertTrue(result['report']['passed'])

    def test_local_rank_keeps_alternatives_and_prices_motion_from_actual_anchor(self):
        from glueplan.route_recovery import rank_local_entries
        path=dict(q7=[[0.]*7,[.19]+[0.]*6,[.1]+[0.]*6])
        candidates=[dict(robot='A',tool='T',index=i,q=[.2]+[0.]*6,goal=0)
                    for i in range(3)]
        pools={'x':candidates}
        rank_local_entries({'A':path},{'x':[[.2,0.,0.],[.21,0.,0.]]},
                           {('A','T'):Arm()},pools,np.ones(7),1)
        self.assertEqual([s['index'] for s in pools['x']],[1,0,2])

    def test_short_wrist_branch_survives_fast_rail_candidates(self):
        from glueplan.route_recovery import rank_local_entries
        path=dict(q7=[[v,0.,0.,0.,0.,0.,0.] for v in (.1,.11,.12,.13)]+[[0.,.03,0.,0.,0.,0.,0.]])
        pools={'x':[dict(robot='A',tool='T',index=i,q=[0.]*7,goal=0) for i in range(5)]}
        rank_local_entries({'A':path},{'x':[[0.]*3,[.1,0.,0.]]},
                           {('A','T'):Arm()},pools,np.array([10.,1.,1.,1.,1.,1.,1.]),4)
        self.assertEqual([s['index'] for s in pools['x']][:2],[0,4])

    def test_new_air_nodes_reopen_only_remaining_budget(self):
        from glueplan.fleet_repair import recover_missing
        q=lambda x:[x]+[0.]*6
        path=dict(time_s=[0.,1.,2.,3.],q7=[q(0.),q(.4),q(.42),q(0.)],
                  events=[dict(start=float(i),end=i+1.,phase=s,task='old',tool='T')
                          for i,s in enumerate(('air','glue','exit'))])
        arms={('A','T'):Arm()}
        arms['A','T'].mount=np.eye(4)
        curves={'old':[[.4,0.,0.],[.42,0.,0.]]}
        hints=[]
        for task,x in [('first',.43),('second',.45)]:
            curves[task]=[[x,0.,0.],[x+.01,0.,0.]]
            hints.append(dict(robot_id='A',tool_symbol='T',task_id=task,mode_id=task,
                body_self_verified=True,current_numeric_pass=True,method='opening',
                process=dict(source_u=[0.,1.],q7=[q(x),q(x+.01)])))
        seen=[]
        def connect(p,group,**kw):
            seen.append((len(group),kw['budget'],len(p['q7'])))
            return dict(calls=1,joined=True,mode_index=0,bridge=dict(index=0,u=0.,via=[q(.2)]))
        result=recover_missing({'A':path},curves,arms,lambda *args:.05,lambda *args:.1,
                lambda r,q:q,lambda *args:.05,allowed_waits=lambda *args:[],process_modes=hints,
                max_trials=1,entry_solver=connect,entry_budget=5)
        self.assertEqual(result['pending'],[])
        self.assertEqual([s[:2] for s in seen],[(2,5),(1,4)])
        self.assertGreater(seen[1][2],seen[0][2])

    def test_nearby_stroke_reuses_dry_pose_before_returning_to_park(self):
        from glueplan.fleet_repair import recover_missing
        from unittest.mock import patch
        q=lambda x:[x]+[0.]*6
        path=dict(time_s=[0.,1.,2.,3.],q7=[q(0.),q(.4),q(.42),q(0.)],
                  events=[dict(start=float(i),end=i+1.,phase=s,task='old',tool='T')
                          for i,s in enumerate(('air','glue','exit'))])
        points=[[.43,0.,0.],[.44,0.,0.]]
        mode=dict(robot_id='A',tool_symbol='T',task_id='new',mode_id='independent',
                  body_self_verified=True,current_numeric_pass=True,method='opening',
                  process=dict(source_u=[0.,1.],q7=[q(.43),q(.44)]))
        arm=Arm()
        arm.mount=np.eye(4)
        def connect(*args,**kwargs):
            return dict(calls=1,joined=True,mode_index=0,bridge=dict(index=0,u=0.,via=[q(.2)]))
        def solve():
            return recover_missing({'A':path},{'new':points,'old':[[.4,0.,0.],[.42,0.,0.]]},
                {('A','T'):arm},lambda *args:.05,lambda *args:.1,lambda r,q:q,
                lambda *args:.05,allowed_waits=lambda *args:[],process_modes=[mode],
                max_trials=1,entry_solver=connect,entry_budget=5)
        result=solve()
        self.assertEqual(result['pending'],[])
        self.assertIn(result['attempts'][-1]['air_projection']['index'],(1,2))
        with patch('glueplan.route_recovery.reproject_air_seeds',return_value=iter(())):
            fallback=solve()
        self.assertEqual(fallback['pending'],[])
        self.assertNotIn('air_projection',fallback['attempts'][-1])
        self.assertEqual(fallback['attempts'][-1]['anchor'],0)

    def test_disconnected_opening_reprojects_from_dry_node_then_rechecks(self):
        from glueplan.fleet_repair import recover_missing
        path=dict(time_s=[0.,1.],q7=[[0.]*7,[0.]*7],
                  events=[dict(start=0.,end=1.,phase='air',task=None,tool='T')])
        curve=[[.028,0.,0.],[.04,0.,0.]]
        process=dict(source_u=[0.,1.],q7=[p+[.8,0.,0.,0.] for p in curve])
        mode=dict(robot_id='A',tool_symbol='T',task_id='new',mode_id='free',
                  body_self_verified=True,current_numeric_pass=True,
                  process=process,method='opening_rail')
        def solve(block):
            def gap(r,t,q):
                return 0. if .15<q[3]<.65 or (block and q[3]<.15 and q[0]>.035) else .01
            return recover_missing({'A':path},{'new':curve},{('A','T'):Arm()},gap,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                process_modes=[mode],max_trials=1)
        result=solve(False)
        self.assertEqual(result['pending'],[])
        self.assertEqual(result['attempts'][-1]['air_projection']['blend'],0.)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(solve(True)['pending'],['new'])

    def test_rotation_to_exact_axis_stop_uses_commanded_endpoint(self):
        from glueplan.route_recovery import recover_trip
        arm=Arm()
        arm.axis_bounds=arm.axis_bounds.copy()
        stop=-2.8797932657906435
        arm.axis_bounds[3]=[stop,3.]
        park=[0.,0.,0.,np.pi/2,0.,0.,0.]
        self.assertLess(park[3]+(stop-park[3]),stop)
        path=dict(q7=[park,park],time_s=[0.,1.],
                  events=[dict(phase='hold',start=0.,end=1.)])
        def solve(angle):
            via=park.copy()
            via[3]=angle
            return recover_trip('task',[[0.,0.,0.],[.01,0.,0.]],path,arm,
                dict(robot='A',tool='tip',bridges=[dict(index=0,via=[via],u=0.)]),
                lambda q:.01,lambda *a:.05,anchors=0,
                process_hint=dict(source_u=[0.,1.],q7=[park,[.01,*park[1:]]]))
        self.assertEqual(solve(stop)['stage'],'static_pass')
        self.assertEqual(solve(np.nextafter(stop,-np.inf))['stage'],'connection')

    def test_direct_endpoint_failure_does_not_prove_stroke_unreachable(self):
        from glueplan.access_proposals import approach_trip
        item=dict(task='new',access_seed=dict(robot='A',tool='tip',index=2,
                  goal=0,q=[.01,.03,0.,0.,0.,0.,0.]))
        def run(repair):
            return approach_trip(self.p,self.p,[[.01,.03,0.],[.046,.03,0.]],self.arm,item,
                lambda q:0. if q[0]>.045 and abs(q[3])<.001 else .01,
                lambda *a:.05,.01,repair=repair)
        self.assertEqual(run(False)['stage'],'endpoint')
        new=run(True)
        self.assertEqual(new['stage'],'static_pass')
        self.assertFalse(new['joint_verified'])
        self.assertEqual([e['phase']for e in new['trip']['events']],['air','glue','exit'])

    def test_cold_resume_keeps_failed_endpoints_for_the_second_pass(self):
        from glueplan.fleet_repair import recover_missing
        from unittest.mock import patch
        import json
        self.arm.base_zero=np.eye(4)
        for e in self.p['events']:e.update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,'hard':[[.01,.03,0.],[.046,.03,0.]],
                'blocked':[[.08,.03,0.],[.09,.03,0.]],'easy':[[.02,.04,0.],[.024,.04,0.]]}
        saved=[]
        def order(*unused,**kwargs):
            for task in ('blocked','hard','easy'):
                yield dict(task=task,robot='A',tool='tip',mode_id=task,
                           access_seed=dict(robot='A',tool='tip',index=2,goal=0,
                                            q=curves[task][0]+[0.]*4))
        def run(paths,state=None):
            with patch('glueplan.access_proposals.approach_order',order):
                return recover_missing(paths,curves,{('A','tip'):self.arm},
                    lambda r,t,q:0. if q[0]>.045 and abs(q[3])<.001 else .01,
                    lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                    projection_paths=original,reflection_plane_y_m=0.,axis_speeds=[1.]*7,
                    max_trials=3,on_accept=saved.append,search_state=state)
        full=run(original)
        self.assertEqual([s['accepted']['method'] for s in saved],
                         ['air_anchor','endpoint_continuation','approach_continuation'])
        first=saved[0]
        state=json.loads(json.dumps(first['search_state']))
        self.assertEqual(state['endpoint_retries'],[1])
        self.assertEqual(state['blocked_retries'],[0])
        resumed=run(first['paths'],state)
        self.assertEqual(full['paths'],resumed['paths'])
        self.assertEqual(len(saved),5)
        last=run(saved[1]['paths'],saved[1]['search_state'])
        self.assertEqual(last['paths'],full['paths'])
        self.assertEqual(len(saved),6)

    def test_blocked_extension_adjusts_the_free_axis_and_resumes(self):
        import json
        from glueplan.fleet_repair import recover_missing
        self.arm.base_zero=np.eye(4)
        for e in self.p['events']:e.update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,'near':[[0.,-.43,0.],[.004,-.43,0.]],
                'far':[[0.,-.79,0.],[.004,-.79,0.]]}
        snapshots=[]
        def gap(r,t,q):
            return 0. if q[1]<-.59 and abs(q[3])<.01 else .01
        def run(paths,state=None):
            return recover_missing(paths,curves,{('A','tip'):self.arm},gap,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                projection_paths=original,reflection_plane_y_m=0.,axis_speeds=[1.]*7,
                max_trials=3,on_accept=snapshots.append,search_state=state)
        full=run(original)
        self.assertEqual(full['pending'],[])
        self.assertEqual([x['accepted']['method'] for x in snapshots],
                         ['air_anchor','extended_approach'])
        self.assertTrue(any(abs(q[3])>=.01 for q in full['paths']['A']['q7']))
        for snap in list(snapshots):
            frame=json.loads(json.dumps(snap))
            resumed=run(frame['paths'],frame['search_state'])
            self.assertEqual(resumed['paths'],full['paths'])
            self.assertEqual(resumed['pending'],[])

    def test_indirect_extensions_use_only_one_anchor_per_tip_and_arm(self):
        from glueplan.access_proposals import extension_passes, queue_obstructed
        state=dict(queue=[],before=['a','b'],wave=1,done=False)
        for r,t,k,cost in [('L','zero','a',3.),('L','zero','a',.3),('L','angle','a',2.),
                           ('R','zero','a',4.),('L','zero','b',.1)]:
            queue_obstructed(state,dict(task=k,robot=r,tool=t,access_seed=dict(approach_bound_s=cost)))
        state['before']=['a']
        rows=list(extension_passes(lambda:{},{'a':[]},{},[1.]*7,state,3,allowed_owners={'a':['L']}))
        self.assertEqual([(v['tool'],v['access_seed']['approach_bound_s']) for v in rows],
                         [('zero',.3),('angle',2.)])
        self.assertTrue(all(v['blocked_retry'] for v in rows))

    def test_accepted_air_motions_expose_distant_tasks_and_resume_in_order(self):
        from glueplan.fleet_repair import recover_missing
        import json
        self.arm.base_zero=np.eye(4)
        for e in self.p['events']:e.update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,
                'a':[[0.,-.43,0.],[.004,-.43,0.]],
                'b':[[0.,-.79,0.],[.004,-.79,0.]],
                'c':[[0.,-.94,0.],[.004,-.94,0.]]}
        snapshots=[]
        def run(paths,state=None):
            return recover_missing(paths,curves,{('A','tip'):self.arm},lambda *a:.01,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                projection_paths=original,reflection_plane_y_m=0.,axis_speeds=[1.]*7,
                max_trials=3,on_accept=snapshots.append,search_state=state)
        full=run(original)
        self.assertEqual(full['pending'],[])
        self.assertEqual([x['accepted']['method']for x in snapshots],
                         ['air_anchor','extended_air_anchor','extended_air_anchor'])
        for i in (0,1):
            snap=json.loads(json.dumps(snapshots[i]))
            resumed=run(snap['paths'],snap['search_state'])
            self.assertEqual(resumed['paths'],full['paths'])
            self.assertEqual(resumed['pending'],[])

    def test_local_cutoff_does_not_eliminate_another_robot_or_change_limits(self):
        from glueplan.access_proposals import approach_order,approach_trip
        q=[0.,-.9,0.,0.,0.,0.,0.]
        parked=dict(time_s=[0.,5.],q7=[q,q],events=[
            dict(phase='hold',start=0.,end=5.,task=None,tool=None)])
        paths={'near':self.p,'far':parked}
        arms={(r,'tip'):self.arm for r in paths}
        curves={'job':[[.01,.04,0.],[.02,.04,0.]]}
        reserve=[]
        local=list(approach_order(paths,curves,arms,[1.]*7,3,reserve=reserve))
        self.assertEqual({v['robot'] for v in local},{'near'})
        self.assertEqual([v['robot'] for v in reserve],['far'])
        self.assertGreater(reserve[0]['access_seed']['score'],.65)
        def trial(gap):
            return approach_trip(parked,parked,curves['job'],self.arm,reserve[0],
                                 gap,lambda *a:.1,.01)
        self.assertEqual(trial(lambda q:.01)['stage'],'static_pass')
        self.assertEqual(trial(lambda q:0. if q[1]>-.1 else .01)['stage'],'blocked')
        traces=[]
        blocked=approach_trip(parked,parked,curves['job'],self.arm,reserve[0],
            lambda q:0. if -.5<q[1]<-.3 else .01,lambda *a:.1,.01,on_trace=traces.append)
        self.assertEqual(blocked['stage'],'connection')
        self.assertEqual(len(traces),1)
        self.assertFalse(traces[0]['joint_verified'])
        self.assertEqual(traces[0]['task'],'job')
        reserve.clear()
        impossible={'off':[[0.,1.5,0.],[0.,1.6,0.]]}
        self.assertEqual(list(approach_order(paths,impossible,arms,[1.]*7,3,reserve=reserve)),[])
        self.assertEqual(reserve,[])

    def test_access_keeps_closest_as_alternative_to_slack_arm(self):
        from glueplan.access_proposals import access_candidates
        early=dict(time_s=[0.,1.],q7=[[0.]*7,[0.]*7],
                   events=[dict(phase='air',start=0.,end=1.)])
        paths={'short':early,'busy':self.p}
        arms={(r,'tip'):self.arm for r in paths}
        curves={'a':[[.02,.03,0.],[.04,.03,0.]]}
        rows=dict(access_candidates(paths,curves,arms,[1.]*7))['a']
        self.assertEqual([v['robot'] for v in rows[:2]],['short','busy'])
        self.assertGreater(rows[0]['approach_bound_s'],rows[1]['approach_bound_s'])

    def test_air_anchor_resume_does_not_repeat_first_task_or_reuse_stale_index(self):
        from glueplan.fleet_repair import recover_missing
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='old',tool='tip')
        self.p['events'][1].update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,'a':[[.01,.03,0.],[.014,.03,0.]],
                'b':[[.02,.04,0.],[.024,.04,0.]]}
        saved=[]
        def run(paths,state=None):
            return recover_missing(paths,curves,{('A','tip'):self.arm},lambda *a:.01,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                projection_paths=original,reflection_plane_y_m=0.,axis_speeds=[1.]*7,
                max_trials=3,on_accept=saved.append,search_state=state)
        full=run(original)
        self.assertEqual([s['accepted']['method'] for s in saved],['air_anchor','air_anchor'])
        first=saved[0]
        resumed=run(first['paths'],first['search_state'])
        self.assertEqual(full['paths'],resumed['paths'])
        self.assertEqual(resumed['pending'],[])
        self.assertEqual(len(saved),3)

    def test_access_order_uses_registered_speed_and_only_current_air(self):
        from glueplan.access_proposals import access_candidates
        paths={'A':self.p}
        arms={('A','tip'):self.arm}
        curves={'new':[[.05,.03,0.],[.02,.04,0.]]}
        for speed in (.5,2.):
            rates=[speed]+[1.]*6
            rows=dict(access_candidates(paths,curves,arms,rates))['new']
            self.assertTrue(rows)
            times=[]
            for item in rows:
                self.assertIn(item['index'],(2,3))
                q=np.array(item['q'])
                np.testing.assert_allclose(q[:3],curves['new'][item['goal']],atol=.00005)
                times.append(float(np.max(abs(q-self.p['q7'][item['index']])/rates)))
            self.assertEqual(sorted(times),[v['approach_bound_s'] for v in rows])
        with self.assertRaises(ValueError):
            list(access_candidates(paths,curves,arms,[0.]*7))

    def test_live_projection_checks_glue_once_and_replay_rechecks(self):
        from glueplan.trace_proposals import propagate_traces
        from glueplan.route_recovery import recover_trip
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='old',tool='tip')
        curves={'old':self.curve,'new':[[.028,0.,0.],[.04,0.,0.]]}
        seen=[];history={}
        def timing(r,t,x,y,on):
            if on:seen.append((tuple(x),tuple(y)))
            return .05
        def run():
            item,=propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                centre_y=0.,clearance=lambda *a:.01,duration=timing,limit=4,
                connect_to=lambda task,r:self.p,completed=history,
                on_finish=lambda wave,k,v:history.setdefault(str(wave),{}).update({k:v}))
            return item
        first=run()
        trial=first['initial_trip']
        self.assertEqual(trial['stage'],'static_pass')
        self.assertFalse(trial['joint_verified'])
        n=len(seen)
        self.assertEqual(n,len(first['process']['q7'])-1)
        replay=run()
        self.assertNotIn('initial_trip',replay)
        repeated=recover_trip('new',curves['new'],self.p,self.arm,replay,lambda q:.01,
                              lambda *a:timing('A','tip',*a),anchors=1,process_hint=replay['process'])
        self.assertEqual(len(seen),n*2)
        self.assertEqual(trial['trip'],repeated['trip'])

    def test_nearby_cycle_uses_current_stroke_when_sibling_is_cached_last(self):
        from glueplan.route_recovery import recover_trip
        def q(x,w=0.):return [x,0.,0.,w,0.,0.,0.]
        def mode(task,x,w=0.):
            return dict(task=task,robot='A',tool='tip',process=dict(
                q7=[q(x,w),q(x+.01,w)],source_u=[0.,1.],durations_s=[.01]))
        path=dict(time_s=[0.,1.],q7=[q(-.01),q(-.02)],
                  events=[dict(start=0.,end=1.,phase='air')])
        active=mode('a',0.)['process']
        for start in (.04,0.):
            with self.subTest(sibling_start=start):
                sibling=mode('a',0.,.04)
                sibling['process']['q7'][0]=q(0.,start)
                traces={'regular':mode('a',0.,.05),'blocked':sibling,'other':mode('b',.02)}
                # Updating the regular key leaves its later sibling in the cache.
                def remember(trace):traces['regular']=trace
                result=recover_trip('a',[[0.,0.,0.],[.01,0.,0.]],path,Arm(),
                    dict(robot='A',tool='tip'),lambda q:.02,lambda *a:.01,
                    process_hint=active,nearby=traces.values(),on_trace=remember,
                    accept_trip=lambda c:True)
                self.assertEqual(result['group_tasks'],['a','b'])
                trip=result['trip']
                bead=trip['events'][1]
                i,j=(trip['time_s'].index(bead[k]) for k in ('start','end'))
                self.assertEqual(trip['q7'][i:j+1],active['q7'])

    def test_nearby_checked_traces(self):
        from glueplan.route_recovery import recover_trip
        arm=Arm()
        def q(x):return [x]+[0.]*6
        path=dict(time_s=[0.,1.],q7=[q(0.),q(.005)],
                  events=[dict(start=0.,end=1.,phase='air',task='base')])
        def run(obstacle,allow_batch):
            traces=[]
            offers=[]
            for k,x in [('a',.08),('b',.02)]:
                hint=dict(q7=[q(x),q(x+.01)],source_u=[0.,1.])
                def accept(c):
                    offers.append(c.get('group_tasks',[k]))
                    return k=='b' and (allow_batch or 'group_tasks' not in c)
                result=recover_trip(k,[[x,0,0],[x+.01,0,0]],path,arm,
                    dict(robot='A',tool='tip'),lambda y:0 if obstacle and .05<y[0]<.06 else .01,
                    lambda *args:.1,process_hint=hint,nearby=traces,on_trace=traces.append,
                    accept_trip=accept,max_connections=1)
            self.assertEqual(result['stage'],'static_pass')
            return [item for item in offers if 'b' in item]
        self.assertEqual(run(False,True),[['b','a']])
        self.assertEqual(run(False,False),[['b','a'],['b']])
        self.assertEqual(run(True,True),[['b']])

    def test_one_shared_knot_preserves_full_curve_and_rejects_remote_contact(self):
        from glueplan.trace_proposals import propagate_traces
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='initial',tool='tip')
        curves={'initial':[[0.,.1,0.],[0.,0.,0.],[0.,.03,0.]],
                'long':[[.09,0.,0.],[.005,0.,0.],[-.08,0.,0.]]}
        def run(check):
            return list(propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                        centre_y=0.,clearance=check,duration=lambda *args:.03,
                        limit=4,radius=.02))
        item,=run(lambda *args:.01)
        self.assertEqual(item['method'],'local_continuation')
        x=np.asarray(item['process']['q7'])
        np.testing.assert_allclose(x[[0,-1],:3],np.array(curves['long'])[[0,-1]],atol=.00005)
        self.assertFalse(item['joint_verified'])
        self.assertEqual(run(lambda r,t,q:-1. if q[0]<-.06 else .01),[])

    def setUp(self):
        self.arm=Arm()
        q=np.zeros((4,7));q[:,1]=[.1,0.,.03,.04]
        self.p=dict(q7=q.tolist(),time_s=[0,1,2,3],events=[
            dict(phase='glue',start=0,end=2),dict(phase='exit',start=2,end=3)])
        self.curve=[[.01,0.,0.],[.03,0.,0.],[.04,0.,0.]]

    def test_propagation_only_extends_checked_strokes(self):
        from glueplan.trace_proposals import propagate_traces
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='initial',tool='tip')
        curves={'initial':[[0.,.1,0.],[0.,0.,0.],[0.,.03,0.]],
                'second':[[.03,0.,0.],[.04,0.,0.]],
                'third':[[.07,0.,0.],[.08,0.,0.]]}
        def run(check):
            return list(propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                        centre_y=0.,clearance=check,duration=lambda *args:.03,
                        limit=4,radius=.045))
        rows=run(lambda *args:.01)
        self.assertEqual([(v['task'],v['donor'],v['wave']) for v in rows],
                         [('second','initial',1),('third','second',2)])
        self.assertFalse(any(v['joint_verified'] for v in rows))
        from glueplan.station_fleet import _trace_history
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'traces.json'
            def resume(check,interrupt=False):
                history,save=_trace_history(path,'job')
                def record(wave,task,item):
                    save(wave,task,item)
                    if interrupt:raise InterruptedError()
                return list(propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                            centre_y=0.,clearance=check,duration=lambda *args:.03,
                            limit=4,radius=.045,completed=history,on_finish=record))
            with self.assertRaises(InterruptedError):resume(lambda *a:.01,True)
            resumed=resume(lambda *a:.01)
            self.assertEqual([v['task']for v in resumed],['second','third'])
            cached=resume(lambda *a:self.fail('repeated static search'))
            self.assertEqual([v['wave']for v in cached],[1,2])
            self.assertIsNone(_trace_history(path,'job')[0]['1']['third'])
            self.assertEqual(_trace_history(path,'other')[0],{})
            path.write_text(path.read_text().replace('second','altered'))
            with self.assertRaises(ValueError):_trace_history(path,'job')
        self.assertEqual(run(lambda r,t,q:-1. if .034<q[0]<.036 else .01),[])

    def test_resume_candidate_only_for_identical_ordered_pool(self):
        from glueplan.trace_proposals import propagate_traces
        from glueplan.station_fleet import _trace_history
        from unittest.mock import patch
        from pathlib import Path
        import tempfile
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='initial',tool='tip')
        curves={'second':[[.03,0.,0.],[.04,0.,0.]]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json'
            def run(values,stop=False):
                history,save=_trace_history(path,'same')
                def record(*args):
                    save(*args)
                    if stop:raise InterruptedError()
                pool=[dict(distance=.01,roll_rank=i,process=dict(q7=[[v]+[0.]*6]))
                      for i,v in enumerate(values)]
                with patch('glueplan.trace_proposals.trace_proposals',return_value=pool):
                    return list(propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                        centre_y=0.,clearance=lambda r,t,q:seen.append(q[0]) or -.01,
                        duration=lambda *args:.03,limit=4,completed=history,on_finish=record))
            seen=[]
            with self.assertRaises(InterruptedError):run([1,2,3],True)
            with self.assertRaises(InterruptedError):run([1,2,3],True)
            self.assertEqual(seen,[1,2])
            self.assertEqual(run([3,2,1]),[])
            self.assertEqual(seen,[1,2,3,2,1])
            self.assertIsNone(_trace_history(path,'same')[0]['1']['second'])

    def test_round_robin_projection_resume_preserves_donor_order(self):
        from glueplan.trace_proposals import propagate_traces
        from unittest.mock import patch
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='initial',tool='tip')
        curves={k:[[.03,0.,0.],[.04,0.,0.]] for k in ('a','b')}
        history={};order=[]
        def save(wave,task,item):
            history.setdefault(str(wave),{})[task]=item
        def probe(task,*args,on_trace,**kw):
            order.append(task)
            if task=='b' or order.count('a')==2:
                on_trace(dict(task=task,robot='A',tool='tip',process=kw['process_hint']))
        pool=[dict(distance=.01,roll_rank=i,process=dict(q7=[[i]+[0.]*6])) for i in range(3)]
        def run():
            return propagate_traces({'A':self.p},curves,[],{('A','tip'):self.arm},
                centre_y=0.,clearance=lambda *a:.01,duration=lambda *a:.03,
                limit=3,completed=history,on_finish=save)
        with patch('glueplan.trace_proposals.trace_proposals',return_value=pool), \
                patch('glueplan.route_recovery.recover_trip',side_effect=probe):
            self.assertEqual(next(run())['task'],'b')
            self.assertEqual([m['task']for m in run()],['b','a'])
            self.assertEqual([m['task']for m in run()],['b','a'])
            self.assertEqual(order,['a','b','a'])

    def test_use_air_only_and_both_arms(self):
        seeds=recovery_seeds({'A':self.p,'B':self.p},{'t':self.curve},
            {('A','0'):self.arm,('B','75'):self.arm})['t']
        self.assertEqual({s['robot']for s in seeds},{'A','B'})
        self.assertTrue(all(s['index']>=2 for s in seeds))
        result=follow_seed(self.arm,self.curve,seeds[0],lambda q:.01)
        self.assertIsNone(result['failed'])
        np.testing.assert_allclose(np.array(result['q7'])[[0,-1],:3],
                                   [self.curve[0],self.curve[-1]],atol=.00005)

    def test_no_air_moves(self):
        self.p['events']=self.p['events'][:1]
        self.assertEqual(recovery_seeds({'A':self.p},{'t':self.curve},
                                       {('A','0'):self.arm}),{'t':[]})

    def test_disconnected_mode_is_rechecked(self):
        from glueplan.route_recovery import recover_trip
        hint=dict(source_u=[0.,1.],q7=[[x,0.,0.,0.,0.,0.,0.] for x in (.01,.04)])
        def attempt(gap):
            return recover_trip('t',self.curve,self.p,self.arm,dict(robot='A',tool='0'),
                                gap,lambda a,b,g:.05,process_hint=hint,staged_anchors=1)
        self.assertEqual(attempt(lambda q:.01)['stage'],'static_pass')
        self.assertEqual(attempt(lambda q:0.)['feedback']['reason'],'static')
        hint['q7'][0][0]=.02
        self.assertEqual(attempt(lambda q:.01)['feedback']['reason'],'source_mismatch')

    def test_fleet_pool_retains_dry_and_interior_options(self):
        from glueplan.route_recovery import local_entry_pools
        args=({'A':self.p},{'t':self.curve},{('A','0'):self.arm},np.ones(7))
        seeds=local_entry_pools(*args,2)['t']
        self.assertNotIn('air_ends',seeds[0])
        self.assertEqual(seeds[1]['air_ends'],[2])
        self.assertEqual(local_entry_pools(*args,1)['t'][0],seeds[0])

    def test_interior_pool_evaluates_only_eligible_positions(self):
        from unittest.mock import patch
        with patch.object(self.arm,'process_point',wraps=self.arm.process_point) as fk:
            rows=recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm},interior=True)['t']
        self.assertEqual(fk.call_count,1)
        self.assertEqual(rows[0]['index'],1)
        np.testing.assert_allclose(fk.call_args.args[0],self.p['q7'][1])

    def test_retrace_from_air_only(self):
        from glueplan.route_recovery import recover_trip
        s=recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm},interior=True)['t'][0]
        self.assertEqual((s['index'],s['air_ends']),(1,[2]))
        result=recover_trip('t',self.curve,self.p,self.arm,s,lambda q:.01,lambda a,b,g:.05)
        self.assertEqual(result['anchor'],2)
        trip=result['trip']
        self.assertEqual([e['phase'] for e in trip['events']],['air','glue','exit'])
        self.assertEqual(trip['q7'][1],self.p['q7'][1])
        self.assertEqual(trip['q7'][-1],self.p['q7'][2])

    def test_projected_approach_and_swept_rejection(self):
        from glueplan.approach_seed import approach_seed
        from glueplan.route_recovery import recover_trip
        seed=dict(robot='A',tool='0',index=2,goal=0)
        curve=[[.2,.03,0.],[.23,.03,0.]]
        free=lambda q:.01
        a=approach_seed(self.p,self.arm,curve,seed,free)
        self.assertEqual(a['stage'],'candidate')
        self.assertEqual(len(a['seed']['approach_path']),2)
        def attempt(check):
            return recover_trip('t',curve,self.p,self.arm,a['seed'],check,lambda x,y,g:.2)
        self.assertEqual(attempt(free)['bridge_nodes'],2)
        self.assertEqual(attempt(lambda q:0 if .055<q[0]<.15 else .01)['stage'],'connection')
        self.assertEqual(approach_seed(self.p,self.arm,curve,seed,free,budget=1)['stage'],'budget')

    def test_nullspace_preserves_virtual_tip(self):
        from glueplan.approach_seed import approach_seed
        seed=dict(robot='A',tool='0',index=2,goal=0)
        curve=[[.05,.03,0.],[.06,.03,0.]]
        a=approach_seed(self.p,self.arm,curve,seed,lambda q:.01 if q[3]>.02 else 0.)
        self.assertEqual(a['stage'],'candidate')
        self.assertGreater(a['seed']['q'][3],.02)
        np.testing.assert_allclose(a['seed']['q'][:3],curve[0])

    def test_blocked_chord_repaired_in_fleet(self):
        from glueplan.fleet_repair import recover_missing
        p=dict(q7=np.zeros((2,7)).tolist(),time_s=[0.,1.],
               events=[dict(phase='air',task='a',start=0.,end=1.)])
        def gap(r,t,q):
            return 0. if .055<q[0]<.135 and abs(q[3])<.02 else .01
        result=recover_missing({'A':p,'B':p},{'t':[[.2,0.,0.],[.23,0.,0.]]},
            {('A','0'):self.arm},gap,lambda *a:.2,lambda r,q:r,
            lambda a,b:1.,allowed_waits=lambda r,p:[],max_trials=1)
        row=result['attempts'][0]
        self.assertEqual(row['initial_stage'],'connection')
        self.assertEqual(row['stage'],'accepted')
        self.assertTrue(result['report']['passed'])
        self.assertEqual(result['pending'],[])

    def test_span_seeds_ignore_waits_and_obey_rail(self):
        from glueplan.span_seeds import span_seeds
        p=dict(q7=np.zeros((3,7)).tolist(),time_s=[0.,1.,2.],
               events=[dict(phase='wait',start=0.,end=1.),dict(phase='air',start=1.,end=2.)])
        curves={'a':[[.1,0.,0.],[.5,0.,0.]],'b':[[.9,0.,0.],[1.5,0.,0.]]}
        pools=span_seeds({'A':p},curves,{('A','0'):self.arm})
        self.assertGreater(pools['a'][0]['index'],0)
        self.assertAlmostEqual(pools['a'][0]['q'][0],.3)
        self.assertAlmostEqual(pools['a'][0]['span_m'],.2)
        self.assertAlmostEqual(pools['b'][0]['q'][0],1.)
        self.assertAlmostEqual(pools['b'][0]['span_m'],.5)

    def test_explicit_bridge_keeps_order_and_rechecks_interior(self):
        from glueplan.route_recovery import recover_trip
        hint=dict(source_u=[0.,1.],q7=[[x,0.,0.,0.,0.,0.,0.] for x in (.01,.04)])
        mid=[.03,.01,0.,0.,0.,0.,0.]
        s=dict(robot='A',tool='0',bridges=[dict(index=2,u=0.,via=[mid])])
        def run(gap):
            return recover_trip('t',self.curve,self.p,self.arm,s,gap,lambda a,b,g:.1,
                                process_hint=hint,anchors=0)
        trip=run(lambda q:.01)['trip']
        self.assertEqual(trip['q7'][1],mid)
        self.assertEqual(trip['q7'][-2],mid)
        self.assertEqual(run(lambda q:0. if .015<q[1]<.025 else .01)['stage'],'connection')

    def test_checkpoint_keeps_only_unfinished_conflicts_for_retiming(self):
        import json
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing, schedule_trip
        self.arm.mount=np.eye(4)
        self.p['events'][0]['task']='old'
        curves={'old':self.curve}
        hints=[]
        for k,x in [('a',.028),('b',.21)]:
            curves[k]=[[x,0.,0.],[x+.012,0.,0.]]
            hints.append(dict(task_id=k,robot_id='A',tool_symbol='0',mode_id=k,
                              body_self_verified=True,current_numeric_pass=True,
                              process=dict(source_u=[0.,1.],q7=[[v]+[0.]*6 for v in (x,x+.012)])))
        snapshots=[]
        def solve(paths,cache,state=None):
            return recover_missing(paths,curves,{('A','0'):self.arm},lambda *a:.01,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                process_modes=hints,entry_budget=480,max_trials=1,on_accept=snapshots.append,
                search_state=state,deferred=cache)
        def conflict(paths,candidate,*args,**kwargs):
            if any(e['task']=='a' for e in candidate['trip']['events']):
                return dict(joint_verified=False,forecasts={},rejected=[])
            return schedule_trip(paths,candidate,*args,**kwargs)
        with patch('glueplan.fleet_repair.schedule_trip',side_effect=conflict):
            solve({'A':self.p},{})
        snap=json.loads(json.dumps(snapshots[0],default=lambda v:v.tolist()))
        self.assertEqual(snap['pending'],['a'])
        self.assertTrue(snap['search_state']['deferred'])
        cache={}
        resumed=solve(snap['paths'],cache,snap['search_state'])
        self.assertFalse(resumed['pending'])
        self.assertFalse(cache)
        self.assertFalse(snapshots[-1]['search_state']['deferred'])

    def test_resume_after_insertion_keeps_remaining_work_without_entry_replay(self):
        import json
        from glueplan.fleet_repair import recover_missing
        self.arm.mount=np.eye(4)
        self.p['events'][0]['task']='old'
        curves={'old':self.curve}
        hints=[]
        for task,x in [('new',.028),('next',.21)]:
            curves[task]=[[x,0.,0.],[x+.012,0.,0.]]
            hints.append(dict(task_id=task,robot_id='A',tool_symbol='0',mode_id=task,
                              body_self_verified=True,current_numeric_pass=True,
                              process=dict(source_u=[0.,1.],q7=[[v]+[0.]*6 for v in (x,x+.012)])))
        snapshots=[]
        def run(paths,state=None):
            return recover_missing(paths,curves,{('A','0'):self.arm},lambda *a:.01,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                process_modes=hints,entry_budget=480,max_trials=2,on_accept=snapshots.append,
                search_state=state)
        full=run({'A':self.p})
        self.assertEqual(len(snapshots),2)
        first=json.loads(json.dumps(snapshots[0],default=lambda v:v.tolist()))
        self.assertLess(first['search_state']['entry_left']['A'],480)
        self.assertTrue(first['search_state']['entries'])
        resumed=run(first['paths'],first['search_state'])
        self.assertFalse(any(v['stage']=='entry_search' for v in resumed['attempts']))
        self.assertEqual(resumed['pending'],[])
        self.assertEqual(resumed['paths'],full['paths'])

    def test_early_anchor_is_a_donor_not_a_target_even_after_restart(self):
        from glueplan.fleet_repair import recover_missing
        from unittest.mock import patch
        import json
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,'anchor':[[.32,.03,0.],[.34,.03,0.]],
                'next':[[.36,.03,0.],[.38,.03,0.]],'last':[[.40,.03,0.],[.42,.03,0.]]}
        saves=[]
        def run(paths,state=None):
            attempts=[]
            option=dict(task='anchor',robot='A',tool='tip',mode_id='local',
                        access_seed=dict(index=2,robot='A',tool='tip',goal=0,
                                         q=[.32,.03,0.,0.,0.,0.,0.]))
            with patch('glueplan.access_proposals.approach_order',return_value=[option]):
                result=recover_missing(paths,curves,{('A','tip'):self.arm},
                    lambda *a:.01,lambda *a:.05,lambda r,q:q,lambda *a:.1,
                    allowed_waits=lambda *a:[],projection_paths=original,
                    reflection_plane_y_m=0.,max_trials=3,on_accept=saves.append,
                    on_attempt=attempts.append,search_state=state)
            return result,attempts
        full,attempts=run(original)
        self.assertEqual([v['task'] for v in attempts if v['stage']=='trace_attempt'],['last','next'])
        self.assertEqual(full['pending'],[])
        self.assertEqual(saves[1]['search_state']['trace_tasks'],['anchor','old'])
        self.assertIsNone(saves[0]['search_state']['trace_tasks'])
        for snapshot in saves[:2]:
            saved=json.loads(json.dumps(snapshot,default=lambda v:v.tolist()))
            resumed,_=run(saved['paths'],saved['search_state'])
            self.assertEqual(full['paths'],resumed['paths'])

    def test_first_insert_before_projection_and_resume_same_schedule(self):
        from glueplan.fleet_repair import recover_missing
        self.arm.base_zero=np.eye(4)
        self.p['events'][0].update(task='old',tool='tip')
        original={'A':self.p}
        curves={'old':self.curve,'first':[[.028,0.,0.],[.04,0.,0.]],
                'later':[[.03,0.,0.],[.045,0.,0.]]}
        hints=[dict(task_id='first',robot_id='A',tool_symbol='tip',mode_id='first',
                    body_self_verified=True,current_numeric_pass=True,
                    process=dict(source_u=[0.,1.],q7=[[x,0.,0.,0.,0.,0.,0.] for x in (.028,.04)]))]
        checkpoints=[];events=[]
        def run(paths,state=None):
            return recover_missing(paths,curves,{('A','tip'):self.arm},lambda *a:.01,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                projection_paths=original,reflection_plane_y_m=0.,process_modes=hints,
                max_trials=4,on_accept=checkpoints.append,on_attempt=events.append,
                search_state=state)
        full=run(original)
        first=checkpoints[0]
        self.assertEqual(first['search_state']['projection_cursor'],1)
        self.assertEqual(first['pending'],['later'])
        self.assertEqual([e['stage'] for e in events[:3]],['early_connection','accepted','trace_attempt'])
        self.assertEqual(full['pending'],[])
        events.clear()
        resumed=run(first['paths'],first['search_state'])
        self.assertFalse(any(e['task']=='first' for e in events))
        self.assertEqual(resumed['paths'],full['paths'])

    def test_local_static_distance_cache_requires_same_axes_tool_robot_and_batch(self):
        from glueplan.station_fleet import static_history
        observed=[]
        def check(r,t,q):
            observed.append((r,t,q.copy()))
            return q[0]
        check.upper_bound_m=.0012
        lookup=static_history(check)
        x=np.zeros(7)
        lookup('A','0',x)
        self.assertEqual(lookup('A','0',x.tolist()),0)
        x[0]=np.nextafter(0.,1.)
        self.assertGreater(lookup('A','0',x),0)
        lookup('A','75',x)
        lookup('B','75',x)
        static_history(check)('B','75',x)
        self.assertEqual(len(observed),5)
        self.assertEqual(lookup.cache_info().hits,1)
        self.assertEqual(lookup.upper_bound_m,.0012)
        with self.assertRaises(ValueError):lookup('A','0',[float('nan')]*7)

    def test_timed_anchor_uses_real_axis_limits_and_never_glue_interior(self):
        from glueplan.bridge import timed_anchors
        def q(x,y):return [x,y]+[0.]*5
        p=dict(time_s=[0,1,2,3,4],q7=[q(.3,0),q(.31,0),q(0,.01),q(0,.2),q(0,.21)],
               events=[dict(start=0,end=1,phase='enter'),dict(start=1,end=3,phase='glue'),
                       dict(start=3,end=4,phase='air')])
        line=dict(q7=[q(0,0),q(0,-.01)],source_u=[0,1])
        self.assertEqual([v['index']for v in timed_anchors(p,line,[1]*7)],[3,0])
        self.assertEqual(timed_anchors(p,line,[3]+[1]*6,limit=1)[0]['index'],0)
        with self.assertRaises(ValueError):timed_anchors(p,line,[0]*7)

    def test_online_entry_in_fleet(self):
        from glueplan.fleet_repair import recover_missing
        self.arm.mount=np.eye(4)
        self.p['events'][0]['task']='old'
        hint=dict(task_id='new',robot_id='A',tool_symbol='0',mode_id='run',
                  body_self_verified=True,current_numeric_pass=True,
                  process=dict(source_u=[0.,1.],q7=[[x,0.,0.,0.,0.,0.,0.] for x in (.028,.04)]))
        curves={'old':self.curve,'new':[[.028,0.,0.],[.04,0.,0.]]}
        hint['method']='opening_rail'
        def solver(path,modes,**kw):
            from glueplan.joint_entry import joint_entry
            self.assertEqual(modes[0]['method'],'opening_rail')
            return joint_entry(path,modes,**kw)
        def run(gap):
            return recover_missing({'A':self.p},curves,{('A','0'):self.arm},gap,
                lambda *a:.05,lambda r,q:q,lambda *a:.1,allowed_waits=lambda *a:[],
                process_modes=[hint],entry_budget=24,max_trials=1,entry_solver=solver)
        result=run(lambda *a:.01)
        self.assertEqual(result['attempts'][0]['stage'],'entry_search')
        self.assertTrue(result['attempts'][-2]['joined'])
        self.assertEqual(result['pending'],[])
        self.assertTrue(result['report']['passed'])
        self.assertEqual(run(lambda *a:0.)['pending'],['new'])

    def test_near_margin_refines_between_air_samples(self):
        from glueplan.route_recovery import recover_trip
        q=[[x,0.,0.,0.,0.,0.,0.] for x in (0.,.004,.012,.016)]
        p=dict(q7=q[:2],time_s=[0.,1.],events=[dict(phase='air',start=0.,end=1.)])
        hint=dict(source_u=[0.,1.],q7=q[2:])
        seen=[]
        def gap(x):
            seen.append(x[0])
            return 0. if abs(x[0]-.005)<1e-8 else .00104
        result=recover_trip('t',[[.012,0.,0.],[.016,0.,0.]],p,self.arm,
            dict(robot='A',tool='0'),gap,lambda a,b,g:.02,process_hint=hint,anchors=1)
        self.assertTrue(any(abs(x-.005)<1e-8 for x in seen))
        self.assertEqual(result['stage'],'connection')

    def test_trace_report_independent_of_entry(self):
        from glueplan.route_recovery import recover_trip
        seen=[]
        hint=dict(source_u=[0.,1.],q7=[[x,0.,0.,0.,0.,0.,0.] for x in (.01,.04)])
        result=recover_trip('t',self.curve,self.p,self.arm,dict(robot='A',tool='0'),
            lambda q:.01,lambda a,b,g:.05,process_hint=hint,anchors=0,on_trace=seen.append)
        self.assertEqual(result['stage'],'connection')
        self.assertEqual(len(seen),1)
        self.assertFalse(seen[0]['joint_verified'])
        self.assertEqual(seen[0]['process']['source_u'],[0.,1.])

    def test_probe_is_not_a_certificate(self):
        from glueplan.route_recovery import probe_entry
        seed=recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm})['t'][0]
        args=(self.p,self.arm,self.curve,seed)
        self.assertEqual(probe_entry(*args,lambda q:.01)['stage'],'candidate')
        self.assertEqual(probe_entry(*args,lambda q:0.)['stage'],'blocked')
        self.assertNotIn('joint_verified',probe_entry(*args,lambda q:.01))

    def test_guided_bridge_rechecks_intermediate(self):
        from glueplan.route_recovery import recover_trip
        seed=recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm})['t'][0]
        seed['approach_mid']=[0.,0.,.1,0.,0.,0.,0.]
        args=('t',self.curve,self.p,self.arm,seed)
        trial=recover_trip(*args,lambda q:.01,lambda x,y,g:.05)
        self.assertEqual(trial['bridge_nodes'],1)
        trial=recover_trip(*args,lambda q:.01 if q[2]<.05 else -1.,lambda x,y,g:.05)
        self.assertEqual(trial['bridge_nodes'],0)

    def test_staged_wrist_and_rail(self):
        from glueplan.route_recovery import recover_trip
        self.p['q7']=[[0.,0.,0.,0.,0.,0.,0.]]*4
        hint=dict(source_u=[0.,1.],q7=[[x,.1,0.,0.,0.,0.,0.] for x in (.1,.11)])
        def check(q):
            return -1. if .03<q[0]<.07 and .03<q[1]<.07 else .01
        def solve(n):
            return recover_trip('t',[q[:3]for q in hint['q7']],self.p,self.arm,
                dict(robot='A',tool='0'),check,lambda x,y,g:.05,
                process_hint=hint,staged_anchors=n)
        self.assertEqual(solve(0)['stage'],'connection')
        self.assertEqual(solve(1)['bridge_nodes'],1)

    def test_trip_requires_air_and_static_clearance(self):
        from glueplan.route_recovery import recover_trip
        from glueplan.insertions import insert_trip
        self.p['events'][0]['task']='previous'
        seed = recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm})['t'][0]
        args = ('t',self.curve,self.p,self.arm,seed)
        result = recover_trip(*args,lambda q:.01,lambda x,y,g:.05)
        self.assertEqual(result['stage'],'static_pass')
        self.assertFalse(result['joint_verified'])
        p = insert_trip(self.p,result['trip'],result['anchor'])
        self.assertEqual(sum(e['phase']=='glue' for e in p['events']),2)
        blocked = recover_trip(*args,lambda q:-1. if .01<q[1]<.02 else .01,lambda x,y,g:.05)
        self.assertEqual(blocked['stage'],'connection')

    def test_recover_unassigned_without_task_hint(self):
        from glueplan.fleet_repair import recover_missing
        self.p['events'][0]['task']='old'
        curves={'old':self.curve,'new':self.curve}
        fleet={'A':self.p}
        args=(fleet,curves,{('A','0'):self.arm},lambda r,t,q:.01,
              lambda r,t,a,b,g:.05,lambda r,q:q,lambda a,b:.1)
        saved=[]
        result=recover_missing(*args,allowed_waits=lambda r,p:[],on_accept=saved.append)
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0]['pending'],[])
        self.assertTrue(saved[0]['report']['passed'])
        saved[0]['paths'].clear()
        self.assertIn('A',result['paths'])
        self.assertEqual(result['pending'],[])
        self.assertEqual(result['attempts'][-1]['task'],'new')
        self.assertEqual(result['attempts'][-1]['stage'],'accepted')
        self.assertEqual(len(self.p['events']),2)
        limited=recover_missing(*args,allowed_waits=lambda r,p:[],max_trials=0)
        self.assertEqual(limited['pending'],['new'])
        self.assertIsNone(limited['report'])

    def test_change_anchor_on_peer_conflict(self):
        from glueplan.route_recovery import recover_trip
        seed=recovery_seeds({'A':self.p},{'t':self.curve},{('A','0'):self.arm})['t'][0]
        self.p['q7'][3][1]=.24
        seen=[]
        def accept(trial):
            seen.append(trial['anchor'])
            return len(seen)==2
        result=recover_trip('t',self.curve,self.p,self.arm,seed,lambda q:.01,
                            lambda a,b,g:.1,accept_trip=accept)
        self.assertEqual(len(set(seen)),2)
        self.assertEqual(result['anchor'],seen[-1])

    def test_stationary(self):
        with self.assertRaises(ValueError):
            follow_seed(self.arm,[[0.,0.,0.]]*2,{},lambda q:.01)
