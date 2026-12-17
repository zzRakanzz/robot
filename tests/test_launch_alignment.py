import unittest
from glueplan.launch_alignment import align_launches,overlap
from glueplan.fleet_repair import check_peers

def path(start,end):
    times=[0.,start,start+1.,end]
    return dict(time_s=times,q7=[[i]*7 for i in (0,1,2,0)],
                events=[dict(start=a,end=b,phase=k,tool='T',task='x')
                       for a,b,k in zip(times,times[1:],['air','glue','exit'])])

def idle(t):
    return dict(time_s=[0.,t],q7=[[0]*7,[0]*7],
                events=[dict(start=0.,end=t,phase='hold',tool=None,task=None)])

def pose(r,q):return q[0]
def far(a,b):return .02
def predict(paths,pair,t):return .5
def initial(paths):return dict(paths=paths,report=check_peers(paths,pose,far))

class AlignmentTests(unittest.TestCase):
    def test_realign_only_after_promotion(self):
        from glueplan.launch_alignment import realign_promoted
        base=initial({'a':path(5,9),'b':path(1,4)})
        self.assertIs(realign_promoted(base,pose,far,predict),base)
        base['return_promotions']=[dict(robot='a')]
        self.assertIs(realign_promoted(base,pose,far,predict,limit=0),base)
        out=realign_promoted(base,pose,far,predict)
        self.assertEqual(overlap(out['paths'])[0],1.)
        self.assertLessEqual(out['report']['makespan_s'],9.)
        self.assertTrue(out['report']['passed'])
        self.assertEqual(out['promotion_alignment'][0]['method'],'align_launches')
        self.assertEqual(overlap(base['paths'])[0],0.)

    def test_realign_declines_clearance_failure(self):
        from glueplan.launch_alignment import realign_promoted
        base=initial({'a':path(5,9),'b':path(1,4)})
        base['return_promotions']=[dict(robot='a')]
        out=realign_promoted(base,pose,lambda a,b:0.,predict)
        self.assertEqual(out['paths'],base['paths'])
        self.assertEqual(out['promotion_alignment'],[])

    def test_promote_return_group(self):
        from glueplan.launch_alignment import promote_return_group
        from glueplan.window_schedule import _join
        from glueplan.fleet_launch import delayed
        a,b=path(1.,3.),path(1.,4.)
        for e in b['events']:e['task']='y'
        a['events'][-1].update(task='y',phase='air')
        base=initial({'a':delayed(_join([a,b]),2.),'b':path(3.,5.)})
        out=promote_return_group(base,pose,far)
        self.assertAlmostEqual(out['report']['makespan_s'],7.)
        arm=out['paths']['a']
        self.assertEqual([x['task'] for x in arm['events'] if x['phase']=='glue'],['y','x'])
        self.assertEqual(arm['events'][-1]['task'],'x')
        self.assertEqual(arm['q7'][0],arm['q7'][-1])
        self.assertEqual(overlap(out['paths'])[0],1.)
        self.assertEqual(base['paths']['a']['events'][3]['task'],'y')
        base['paths']['a']['events'][0]['task']='reserved'
        self.assertIs(promote_return_group(base,pose,far),base)

    def test_use_whole_split_launch_reservation(self):
        from glueplan.fleet_launch import delayed
        from glueplan.launch_alignment import _launch_wait
        split=delayed(delayed(path(1,3),5.),1.)
        first=initial({'a':path(2,10),'b':split})
        out=align_launches(first,pose,far,predict)
        self.assertEqual(overlap(out['paths'])[0],1.)
        self.assertAlmostEqual(out['launch_alignment']['delays']['b'],-5.)
        self.assertEqual(split['time_s'][:3],[0.,1.,6.])
        split['events'][1]['tool']='other'
        self.assertIs(_launch_wait(split),split)
        split['events'][1].update(tool='T',task='reserved')
        self.assertIs(_launch_wait(split),split)

    def test_rotate_closed_prefix_and_keep_all_glue_events(self):
        from glueplan.launch_alignment import rotate_park_prefix
        from glueplan.fleet_launch import delayed
        from glueplan.window_schedule import _join
        first=path(1,3)
        second=path(1,4)
        for e in second['events']:e['task']='y'
        first['events'][-1].update(task='y',phase='air')
        paths=dict(a=_join([first,second]),b=delayed(path(1,6),3.))
        old=initial(paths)
        new=rotate_park_prefix(old,pose,far)
        self.assertEqual(new['park_rotation']['saved_s'],2.)
        self.assertEqual(new['report']['makespan_s'],7.)
        es=new['paths']['a']['events']
        self.assertEqual([e['task'] for e in es if e['phase']=='glue'],['y','x'])
        self.assertEqual((es[-1]['phase'],es[-1]['task']),('exit','x'))
        self.assertEqual(paths['a']['events'][2]['phase'],'air')
        self.assertIs(rotate_park_prefix(old,pose,lambda a,b:0.),old)
        paths['a']['q7'][3]=[.1]*7
        self.assertIs(rotate_park_prefix(old,pose,far),old)

    def test_shared_window_prunes_unimprovable_pair_before_geometry(self):
        from glueplan.launch_alignment import _shared_windows
        paths=dict(a=path(1,5),b=path(1,4),c=path(1,3))
        events={k:[p['events'][1]] for k,p in paths.items()}
        def unexpected(*args):
            self.fail('already at the maximum common time')
        result=list(_shared_windows(paths,events,{},dict(a=0,b=1,c=2),lambda key:paths,
                                    unexpected,unexpected,predict,3))
        self.assertEqual(result,[])

    def test_shared_window_tries_another_stroke_when_first_choice_is_blocked(self):
        from glueplan.launch_alignment import _shared_windows
        from glueplan.fleet_launch import delayed
        paths=dict(a=path(9,15),b=path(9,13),c=path(1,4),d=path(1,4))
        c=paths['c']
        c['time_s'] += [5.,6.,7.]
        c['q7'] += [[3]*7,[4]*7,[0]*7]
        c['events'] += [dict(start=i,end=i+1,phase=k,tool='T',task='y')
                        for i,k in enumerate(['air','glue','exit'],4)]
        def shifted(key):
            return dict(paths,**{r:delayed(paths[r],s) for r,s in key})
        def gap(x,y):
            pos=dict([x,y])
            return 0. if 1<pos.get('a',0)<2 and 3<pos.get('c',0)<4 else .02
        events={r:[e for e in p['events'] if e['phase']=='glue'] for r,p in paths.items()}
        slack={r:15-p['time_s'][-1] for r,p in paths.items()}
        fn=lambda r,q:(r,q[0])
        key,risk,t=next(_shared_windows(paths,events,{},slack,shifted,fn,gap,predict,6))
        self.assertEqual(dict(key),{'c':8.,'d':8.})
        self.assertEqual(t,9.5)
        self.assertTrue(check_peers(shifted(key),fn,gap)['passed'])
        self.assertEqual(overlap(shifted(key))[0],1.)

    def test_advance_last_wait_releases_conflicting_peer(self):
        from glueplan.launch_alignment import advance_last_wait
        from glueplan.fleet_launch import delayed
        def gap(a,b):
            return 0. if a>1.85 and b>1.85 else .05
        paths=dict(a=delayed(path(1,3),5.),b=delayed(path(1,3),3.))
        fleet=initial(paths)
        self.assertTrue(check_peers(paths,pose,gap)['passed'])
        self.assertIs(advance_last_wait(fleet,pose,gap,limit=1),fleet)
        result=advance_last_wait(fleet,pose,gap)
        self.assertEqual(result['last_wait_repair']['advances_s'],{'a':2.,'b':1.})
        self.assertAlmostEqual(result['report']['makespan_s'],6.)
        self.assertEqual(paths['a']['time_s'][-1],8.)
        self.assertTrue(check_peers(result['paths'],pose,gap,step=.025)['passed'])
        paths['b']['events'][0]['task']='protected'
        self.assertIs(advance_last_wait(fleet,pose,gap,limit=1),fleet)
        with self.assertRaises(ValueError):advance_last_wait(fleet,pose,gap,step_s=0.)

    def test_last_finisher_yields_priority_only_at_a_park(self):
        from glueplan.launch_alignment import exchange_park_wait
        from glueplan.window_schedule import _join
        from glueplan.fleet_launch import delayed
        def gap(a,b):
            return 0. if a>.9 and b>.9 else .05
        head=idle(1.)
        tail=path(1,3)
        paths=dict(a=_join([head,delayed(tail,5.)]),b=_join([head,tail]))
        fleet=initial(paths)
        self.assertIs(exchange_park_wait(fleet,pose,gap,limit=1),fleet)
        result=exchange_park_wait(fleet,pose,gap)
        self.assertEqual(result['park_exchange']['yielding'],'b')
        self.assertLess(result['report']['makespan_s'],9.)
        self.assertEqual(result['paths']['b']['events'][1]['phase'],'wait')
        self.assertTrue(check_peers(result['paths'],pose,gap,step=.025)['passed'])
        self.assertEqual(paths['a']['time_s'][-1],9.)

    def test_delay_only_after_park_within_slack(self):
        from glueplan.launch_alignment import align_park_departure
        from glueplan.window_schedule import _join
        chain=_join([path(1,3),path(1,3)])
        f=initial(dict(a=chain,b=path(6,9),c=path(6,9),d=path(6,9)))
        out=align_park_departure(f,pose,far)
        self.assertEqual(out['park_departure']['delay_s'],2.)
        self.assertEqual(overlap(out['paths'])[0],1.)
        self.assertEqual(out['report']['makespan_s'],9.)
        self.assertEqual(out['paths']['a']['events'][:3],chain['events'][:3])
        self.assertEqual(out['paths']['a']['q7'],chain['q7'][:3]+[[0]*7]+chain['q7'][3:])
        self.assertIs(align_park_departure(f,pose,lambda a,b:0.),f)
        self.assertIs(align_park_departure(f,pose,far,limit=0),f)
        chain['q7'][3]=[.5]*7
        self.assertIs(align_park_departure(f,pose,far),f)

    def test_repeated_conflict_moves_pair_together(self):
        f=initial(dict(a=path(1,3),b=path(3,5),c=path(2,4),d=path(4,10)))
        def gap(x,y):
            return 0. if (x[0],y[0])==('a','b') and 1<x[1]<2 and 1<y[1]<2 else .05
        out=align_launches(f,lambda r,q:(r,q[0]),gap,predict,limit=2)
        self.assertEqual(out['launch_alignment']['delays'],{'a':1.,'b':1.})
        self.assertEqual(out['report']['makespan_s'],10.)
        self.assertEqual(overlap(out['paths']),(0.,2.))
        self.assertTrue(out['report']['passed'])

    def test_release_internal_wait_only(self):
        from glueplan.launch_alignment import release_tail
        from glueplan.window_schedule import _join
        from glueplan.fleet_launch import delayed
        late=_join([path(1,3),delayed(path(1,3),3.)])
        first=initial(dict(a=path(1,5),b=late))
        result=release_tail(first,pose,far)
        self.assertAlmostEqual(result['report']['makespan_s'],6.03)
        self.assertEqual(result['paths']['b']['q7'],late['q7'])
        self.assertEqual(overlap(result['paths'])[0],1.)
        self.assertIs(release_tail(first,pose,lambda a,b:0.),first)

    def test_advance_pair_keeps_mutual_offsets(self):
        from glueplan.launch_alignment import advance_groups
        from glueplan.fleet_launch import delayed
        first=initial(dict(a=path(4,6),b=path(4,6),
                           c=delayed(path(1,4),6.),d=delayed(path(2,5),5.)))
        result=advance_groups(first,pose,far,predict)
        self.assertEqual(result['group_advance']['group'],('c','d'))
        self.assertEqual(result['report']['makespan_s'],7.)
        self.assertEqual(overlap(result['paths'])[0],1.)
        self.assertEqual(len(result['report']['checks']),6)
        self.assertEqual(result['paths']['c']['q7'],first['paths']['c']['q7'])
        self.assertEqual(first['paths']['d']['time_s'][-1],10.)
        self.assertIs(advance_groups(first,pose,lambda x,y:0.,predict),first)

    def test_advance_never_cuts_process_or_mandatory_hold(self):
        from glueplan.launch_alignment import advance_groups
        first=initial(dict(a=path(4,6),b=path(1,10)))
        self.assertIs(advance_groups(first,pose,far,predict),first)

    def test_local_hold_preserves_previous_strokes_and_clock_limit(self):
        from glueplan.launch_alignment import extend_overlap
        from glueplan.window_schedule import _join
        moving=_join([path(1,3),path(1,3)])
        first=initial(dict(a=path(6,9),b=moving,c=path(6,9),d=path(6,9)))
        result=extend_overlap(first,pose,far,predict)
        self.assertEqual(result['report']['makespan_s'],9)
        self.assertEqual(result['local_alignment']['full_overlap_s'],1.)
        self.assertEqual(result['paths']['b']['events'][1],moving['events'][1])
        self.assertEqual(result['paths']['b']['q7'][-1],moving['q7'][-1])
        self.assertEqual(overlap(first['paths'])[0],0.)
        self.assertIs(extend_overlap(first,pose,lambda x,y:0.,predict),first)

    def test_fit_one_arm_near_the_end_of_a_long_critical_bead(self):
        from glueplan.launch_alignment import extend_overlap
        critical=path(1,14)
        critical['time_s'][2]=11
        critical['events'][1]['end']=critical['events'][2]['start']=11
        original=initial(dict(a=critical,b=path(9,12),c=path(9,12),d=path(1,3)))
        aligned=extend_overlap(original,pose,far,predict)
        self.assertEqual(overlap(aligned['paths'])[0],1.)
        self.assertEqual(aligned['local_alignment']['offsets'],{'d':8.})
        self.assertEqual(aligned['report']['makespan_s'],14)
        for r in 'abc':
            self.assertEqual(aligned['paths'][r],original['paths'][r])

    def test_hold_requires_slack(self):
        from glueplan.launch_alignment import extend_overlap
        fleet=initial(dict(a=path(1,7),b=path(5,7)))
        self.assertIs(extend_overlap(fleet,pose,far,predict),fleet)

    def test_align_by_spending_initial_idle_instead_of_delaying_critical_arm(self):
        from glueplan.fleet_launch import delayed
        p=delayed(path(1,5),3.)
        f=initial(dict(a=path(2,8),b=p,c=path(2,8),d=path(2,8)))
        out=align_launches(f,pose,far,predict)
        self.assertEqual(out['launch_alignment']['delays'],{'b':-2.})
        self.assertEqual(out['report']['makespan_s'],8.)
        self.assertEqual(overlap(out['paths'])[0],1.)
        self.assertEqual(out['paths']['b']['events'][0]['end'],1.)
        self.assertEqual(p['events'][0]['end'],3.)

    def test_move_only_across_air_and_preserve_arrival(self):
        from glueplan.launch_alignment import move_hold
        from glueplan.fleet_launch import delayed
        p=delayed(path(1,4),2)
        self.assertIsNone(move_hold(p,0,3))
        v=move_hold(p,0,2)
        self.assertEqual(v['events'][2:],p['events'][2:])
        self.assertEqual(v['time_s'],[0.,1.,3.,4.,6.])
        self.assertEqual(v['q7'][1],v['q7'][2])
        self.assertEqual(v['events'][1]['phase'],'wait')

    def test_relocate_conflicting_wait(self):
        from glueplan.launch_alignment import align_wait_windows
        from glueplan.fleet_launch import delayed
        peer=path(4,8)
        peer['q7'][-1]=[3]*7
        f=initial(dict(a=delayed(path(1,4),1),b=peer))
        def gap(a,b):
            return 0 if a==0 and .49<b<.51 else .05
        out=align_wait_windows(f,pose,gap,predict)
        self.assertEqual(overlap(out['paths']),(1.,1.))
        self.assertTrue(out['report']['passed'])
        self.assertEqual(out['paths']['a']['events'][1]['phase'],'wait')
        self.assertFalse(out['wait_alignment']['trials'][0]['passed'])

    def test_idle_does_not_set_finish(self):
        f=initial(dict(a=path(1,4),b=path(5,9),c=idle(15)))
        out=align_launches(f,pose,far,predict)
        self.assertEqual(out['report']['makespan_s'],9)
        self.assertEqual(out['paths']['c']['time_s'],[0.,9])
        self.assertEqual(overlap(out['paths']),(0.,1.))
        self.assertEqual(out['paths']['a']['q7'][1:],f['paths']['a']['q7'])
        self.assertEqual(f['paths']['c']['time_s'],[0.,15])

    def test_forecast_cannot_override_collision(self):
        f=initial(dict(a=path(1,4),b=path(5,9)))
        out=align_launches(f,pose,lambda a,b:0. if 1<a<2 and 1<b<2 else .05,predict)
        self.assertFalse(out['launch_alignment']['trials'][0]['passed'])
        self.assertEqual(out['paths'],f['paths'])

    def test_align_four_then_three_without_changing_finish(self):
        for n in (4,3):
            f=initial({str(i):path(i+1,i+4)for i in range(n)})
            out=align_launches(f,pose,far,predict)
            self.assertEqual(out['report']['makespan_s'],n+3)
            self.assertEqual(overlap(out['paths']),(1.,n*(n-1)/2))
            self.assertEqual(len(out['report']['checks']),n*(n-1)//2)

    def test_no_slack(self):
        f=initial(dict(a=path(1,8),b=path(4,8)))
        self.assertEqual(align_launches(f,pose,far,predict)['paths'],f['paths'])
