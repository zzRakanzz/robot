import unittest
from glueplan.solo_timing import retime_solo


def path(times,q,phases):
    return dict(time_s=times,q7=[[x] for x in q],events=[
        dict(phase=phase,tool='t',start=a,end=b)for phase,a,b in zip(phases,times,times[1:])])


class SoloTiming(unittest.TestCase):
    def test_prefix_uses_wait_plus_motion_and_preserves_interlocks(self):
        from glueplan.solo_timing import compress_before_overlap
        a=path([0.,1.,4.,5.],[0,0,1,2],['wait','air','glue'])
        b=path([0.,3.,4.,5.],[0,0,1,2],['wait','air','glue'])
        for p in (a,b):
            for e in p['events']:e['task']=None
        fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True))
        def solve(gap):
            return compress_before_overlap(fleet,lambda *args:1.,lambda r,q:q[0],
                lambda x,y:gap,align_prefix=True)
        new=solve(.02)
        self.assertAlmostEqual(new['prefix_advance']['saved_s'],2.995)
        self.assertAlmostEqual(new['report']['makespan_s'],2.005)
        self.assertIs(solve(0.),fleet)
        b['events'][0]['task']='interlock'
        self.assertIs(solve(.02),fleet)

    def test_interval_alignment_on_different_fleet_sizes(self):
        from glueplan.window_extension import align_intervals
        from glueplan.launch_alignment import overlap
        for n in (2,3,4,6):
            paths={}
            for i in range(n):
                t=1.5 if i else 1.
                p=path([0,t,t+1,t+2,t+3],[0,0,1,2,0],['wait','air','glue','exit'])
                for e in p['events']:e['task']=str(i) if e['phase']=='glue' else None
                paths[str(i)]=p
            v=dict(paths=paths,report=dict(passed=True),binding='same')
            new=align_intervals(v,lambda r,q:q[0],lambda x,y:.02)
            self.assertEqual(new['binding'],'same')
            self.assertEqual(overlap(new['paths'])[0],1.)
            self.assertEqual(overlap(paths)[0],.5)
            self.assertEqual(new['report']['makespan_s'],4.5)
            self.assertIs(align_intervals(v,lambda r,q:q[0],lambda x,y:0.),v)
            paths['0']['events'][0]['task']='interlock'
            moved=align_intervals(v,lambda r,q:q[0],lambda x,y:.02)
            self.assertEqual(moved['paths']['0'],paths['0'])
            for item in paths.values():item['events'][0]['task']='interlock'
            self.assertIs(align_intervals(v,lambda r,q:q[0],lambda x,y:.02),v)

    def test_free_motion_keeps_common_process_and_shortens_both_chains(self):
        from glueplan.solo_timing import compress_free_motion
        a=path([0,1,2,2.04,3.04,4.04],[0,1,2,3,4,5],['enter','glue','air','glue','exit'])
        b=path([0,1,2,4,5],[10,11,12,13,13],['air','glue','exit','wait'])
        fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True))
        out=compress_free_motion(fleet,lambda *args:args[-1]/2,lambda r,q:q[0],lambda x,y:abs(x-y))
        self.assertEqual(out['report']['makespan_s'],4.)
        self.assertEqual(out['free_motion']['changed_edges'],3)
        self.assertEqual(out['paths']['a']['q7'],a['q7'])
        self.assertEqual(out['paths']['a']['time_s'][:3],[0,1,2])
        self.assertAlmostEqual(out['paths']['a']['time_s'][3],2.02)
        self.assertAlmostEqual(out['paths']['a']['time_s'][4],3.02)
        self.assertEqual(out['paths']['b']['time_s'],[0,1,2,3,4])
        self.assertEqual(b['time_s'][-1],5)

    def test_free_motion_restores_conflicting_prefix_then_retries_suffix(self):
        from glueplan.solo_timing import compress_free_motion
        a=path([0,2,4],[0,2,4],['air','exit'])
        b=path([0,1,2],[3,2,3],['glue','glue'])
        fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True))
        def gap(x,y):return 0. if abs(x-2)<.01 and abs(y-2)<.01 else 1.
        out=compress_free_motion(fleet,lambda *args:args[-1]/2,lambda r,q:q[0],gap)
        self.assertEqual(out['paths']['a']['time_s'],[0,2,3])
        self.assertTrue(out['report']['passed'])
        self.assertEqual(out['free_motion']['changed_edges'],1)
        fleet['pending']=['unassigned']
        self.assertIs(compress_free_motion(fleet,None,None,None),fleet)

    def test_tail_keeps_original_nodes_glue_and_fleet_gate(self):
        from glueplan.solo_timing import compress_tail
        a=path([0,1,2,4,5,7],[0,1,2,4,5,0],['air','glue','air','glue','exit'])
        b=path([0,2,3],[10,11,11],['glue','wait'])
        fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True,makespan_s=7))
        def solve(speed,distance=lambda x,y:abs(x-y)):
            return compress_tail(fleet,speed,lambda r,q:q[0],distance)
        half=lambda *args:args[-1]*.5
        out=solve(half)
        self.assertEqual(out['report']['makespan_s'],5.)
        self.assertEqual(out['tail_timing']['edges'],2)
        p=out['paths']['a']
        self.assertEqual(p['time_s'][:3],[0,1,2])
        self.assertEqual([(e['start'],e['end']) for e in p['events'] if e['phase']=='glue'],[(1,2),(3,4)])
        self.assertEqual([p['q7'][p['time_s'].index(e['end'])] for e in p['events']],a['q7'][1:])
        self.assertIs(solve(half,lambda x,y:0.),fleet)
        self.assertIs(solve(lambda *args:args[-1]),fleet)
        with self.assertRaises(ValueError):solve(lambda *args:float('nan'))
        self.assertEqual(a['time_s'],[0,1,2,4,5,7])

    def test_joint_advance_preserves_dispense_and_reserved_wait(self):
        from glueplan.solo_timing import compress_before_overlap
        a=path([0,3,5,8],[0,1,2,0],['air','glue','exit'])
        b=path([0,3,4,6],[8,8,9,8],['wait','glue','exit'])
        fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True))
        def solve(gap):
            return compress_before_overlap(fleet,lambda *args:1.,lambda r,q:q[0],lambda x,y:gap)
        self.assertIs(solve(.005),fleet)
        result=solve(.02)
        self.assertEqual(result['common_advance']['saved_s'],2.)
        self.assertEqual(result['paths']['a']['time_s'],[0,1,3,6])
        self.assertEqual(result['paths']['b']['time_s'],[0,1,2,4])
        self.assertEqual(a['time_s'],[0,3,5,8])
        b['events'][0]['task']='interlock'
        self.assertIs(solve(.02),fleet)

    def test_only_return_changes_and_peer_can_block_it(self):
        from glueplan.solo_timing import compress_return
        a=path([0,3,4,7],[0,1,2,0],['air','glue','exit'])
        def solve(b):
            fleet=dict(paths=dict(a=a,b=b),report=dict(passed=True))
            return compress_return(fleet,lambda *args:1.,lambda r,q:q[0],lambda x,y:abs(x-y))
        result=solve(path([0,6],[8,8],['hold']))
        self.assertEqual(result['paths']['a']['time_s'],[0,3,4,5])
        self.assertEqual(result['return_timing']['saved_s'],1.)
        self.assertEqual(result['paths']['a']['events'][1],a['events'][1])
        blocked=solve(path([0,4.5,5],[-3,1,-3],['air','air']))
        self.assertIs(blocked['paths']['a'],a)
        self.assertEqual(a['time_s'][-1],7)

    def test_final_trip_only_and_reject_new_crossing(self):
        from glueplan.solo_timing import retime_final_excursion
        a=path([0,1,2,5,6,9],[0,1,0,2,3,0],['air','exit','air','glue','exit'])
        def solve(b):
            return retime_final_excursion(dict(a=a,b=b),'a',lambda *args:1.,
                                         lambda r,q:q[0],lambda x,y:abs(x-y))
        result=solve(path([0,7],[8,8],['hold']))
        self.assertEqual(result['paths']['a']['time_s'],[0,1,2,3,4,5])
        self.assertEqual((result['after'],result['edges'],result['saved_s']),(2.,2,2.))
        self.assertIsNone(solve(path([0,3,4],[8,2,8],['air','air'])))
        self.assertIsNone(solve(path([0,10],[8,8],['hold'])))
        self.assertEqual(a['time_s'][-1],9)
        a['events'][2]['phase']='wait'
        self.assertIsNone(solve(path([0,7],[8,8],['hold'])))

    def test_parallel_and_glue_fixed(self):
        a=path([0,2,4,6,8],[0,2,4,6,8],['air','glue','air','exit'])
        b=path([0,1,4,6],[0,0,0,1],['wait','wait','air'])
        out=retime_solo({'a':a,'b':b},lambda *args:1.)
        self.assertEqual(out['changed_edges'],2)
        self.assertEqual(out['paths']['a']['time_s'],[0.,1.,3.,5.,6.])
        self.assertEqual(out['paths']['b']['time_s'],[0.,.5,3.,5.])
        self.assertEqual(out['paths']['b']['events'][-1]['start'],3.)
        self.assertEqual(a['time_s'][-1],8)

    def test_moving_wait(self):
        with self.assertRaises(ValueError):
            retime_solo({'a':path([0,1],[0,2],['wait'])},lambda *args:1.)

    def test_partial_overlap(self):
        a=path([0,5],[0,2],['exit'])
        b=path([0,2],[1,2],['glue'])
        self.assertEqual(retime_solo({'a':a,'b':b},lambda *args:1.)['saved_s'],0.)

    def test_broken_duration(self):
        for dt in (0.,-1.,float('nan'),3.):
            with self.assertRaises(ValueError):
                retime_solo({'a':path([0,2],[0,1],['air'])},lambda *args:dt)
