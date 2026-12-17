from unittest import TestCase
import numpy as np
from glueplan.progress_corridor import progress_corridor


class ProgressCorridorTests(TestCase):
    def test_long_pair_grid_keeps_boundary_columns_and_arm_order(self):
        from glueplan.progress_corridor import sample_pair
        from test_launch_alignment import path
        paths={'a':path(1.,3.),'b':path(1.,513.)}
        visits=[]
        def gap(a,b):
            self.assertEqual((a,b),('a','b'))
            visits.append(1)
            return .02
        _,grid=sample_pair(paths,('a','b'),lambda r,q:r,gap)
        self.assertEqual(len(visits),4*514)
        self.assertEqual(grid['connected'].shape,(4,514))
        self.assertTrue(grid['connected'].all())

    def test_screen_before_peer_retiming(self):
        from glueplan.progress_corridor import corrected_air, screen_air_changes
        from test_launch_alignment import path
        p=path(2.,4.)
        q=corrected_air(p,{2:[.02]+[0.]*6},.5)
        reject=screen_air_changes(p,q,lambda *a:False,lambda *a:self.fail('geometry before speed'))
        self.assertEqual(reject['reason'],'speed')
        blocked=screen_air_changes(p,q,lambda *a:True,lambda t,x:0 if .38<x[0]<.4 else .01)
        self.assertEqual(blocked['reason'],'static')
        self.assertIsNone(screen_air_changes(p,q,lambda *a:True,lambda *a:.01))
        moved=dict(p,q7=[list(x) for x in p['q7']])
        moved['q7'][1][0]+=.1
        self.assertEqual(screen_air_changes(p,moved,lambda *a:True,lambda *a:.01)['reason'],'fixed')

    def test_pair_clock_preserves_process_and_wait_positions(self):
        from glueplan.progress_corridor import apply_clock, corrected_air, repair_frontier
        from test_launch_alignment import path
        from glueplan.shift_forecast import command_at
        p=path(1.75,4.)
        offset=np.array([.01]+[0]*6)
        q=corrected_air(p,{3:offset},.5)
        self.assertEqual(q['q7'][q['time_s'].index(1.75)],p['q7'][1])
        self.assertNotIn(2.,q['time_s'])
        self.assertAlmostEqual(command_at(q,1.5)['q7'][0],1.5/1.75+.01)
        trial=apply_clock(q,[0,0,1,2,2,3,4,5,6,7,8],.5)
        self.assertEqual(trial['time_s'][-1],5.)
        self.assertEqual(command_at(trial,1.5)['q7'].tolist(),command_at(trial,1.9)['q7'].tolist())
        np.testing.assert_allclose(command_at(trial,3.1)['q7'],command_at(p,2.1)['q7'])
        with self.assertRaises(ValueError):corrected_air(p,{4:offset},.5)
        with self.assertRaises(ValueError):apply_clock(p,[0,1,2,3,4,4,5,6,7,8],.5)
        result=repair_frontier([[True,True]],[0],[0,0],include_clock=True)
        self.assertEqual(result['clock'],[(0,0),(0,1)])

    def test_no_pose_change_at_a_repeated_progress_index(self):
        from glueplan.progress_corridor import repair_frontier
        clear=np.ones((3,4),bool)
        clear[1,:]=False
        self.assertIsNone(repair_frontier(clear,[1,0,1],[0]*4,isolate_repairs=True))
        clear=np.ones((4,5),bool)
        clear[1,:]=False
        trial=repair_frontier(clear,[1,0,0,0],[0]*5,isolate_repairs=True)
        self.assertEqual(trial['conflicts'][0]['samples'],[1,1])

    def test_failed_body_repair_changes_pair_order(self):
        from glueplan.progress_corridor import repair_frontier
        clear=np.ones((3,3),bool)
        clear[1,:]=False
        off=[False]*3
        same=repair_frontier(clear,off,off)
        self.assertEqual(same['conflicts'][0]['samples'],[1,1])
        retry=repair_frontier(clear,off,off,excluded=[(1,1)])
        self.assertEqual(retry['ticks'],3)
        self.assertNotEqual(retry['conflicts'][0]['samples'],[1,1])
        self.assertIsNone(repair_frontier(clear,off,off,excluded=[(1,k) for k in range(3)]))

    def test_dry_repair_excludes_endpoints_and_glue(self):
        from glueplan.progress_corridor import repair_frontier
        clear=np.eye(3,dtype=bool)
        clear[1,1]=False
        out=repair_frontier(clear,[1,1,1],[1,0,1])
        self.assertEqual(out,dict(fixed=0,conflicting=1,ticks=2,
            conflicts=[dict(samples=[1,1],movable=[1])]))
        locked=repair_frontier(~np.eye(3,dtype=bool),[1]*3,[1]*3)
        self.assertEqual(locked['fixed'],3)
        self.assertTrue(all(not r['movable'] for r in locked['conflicts']))

    def test_dry_repair_wait_or_block(self):
        from glueplan.progress_corridor import repair_frontier
        self.assertIsNone(repair_frontier([[True,True]],[1],[0,0]))
        self.assertEqual(repair_frontier([[True,True]],[0],[0,0])['conflicting'],0)
        with self.assertRaises(ValueError):
            repair_frontier([[True]],[0],[0,0])

    def test_interpolated_wait_preserves_original_bead(self):
        from glueplan.progress_corridor import _dry_hold
        from test_launch_alignment import path
        p=path(2.,5.)
        q=_dry_hold(p,1.,3.)
        self.assertEqual(q['time_s'],[0.,1.,4.,5.,6.,8.])
        self.assertEqual(q['q7'][1],q['q7'][2])
        self.assertEqual(q['q7'][-3:],p['q7'][-3:])
        self.assertIsNone(_dry_hold(p,2.4,3.))

    def test_choose_separated_clocks_from_current_schedule(self):
        from glueplan.progress_corridor import conflicting_pair
        from test_launch_alignment import path
        pairs=dict(a=path(2.,8.),b=path(1.5,8.),c=path(1.2,8.),d=path(4.,8.))
        self.assertEqual(conflicting_pair(pairs,[]),('c','d'))
        self.assertEqual(conflicting_pair(pairs,[dict(pair=['d','a'])]),('a','d'))
        pairs['d']=path(1.9,8.)
        self.assertIsNone(conflicting_pair(pairs,[]))

    def test_isolated_glue_is_free_but_not_reachable(self):
        clear=np.ones((5,5),bool)
        clear[1:3,1:3]=False
        clear[2,2]=True
        result=progress_corridor(clear,[0,0,1,0,0],[0,0,1,0,0])
        self.assertTrue(result['complete'])
        self.assertFalse(result['inbound'][2,2])
        self.assertTrue(result['outbound'][2,2])
        self.assertFalse(result['simultaneous'].any())

    def test_exit_bottleneck_and_transpose(self):
        clear=np.ones((5,6),bool)
        clear[2:4,3:5]=False
        clear[2,3]=True
        a=[0,0,1,0,0];b=[0,0,0,1,0,0]
        result=progress_corridor(clear,a,b)
        self.assertTrue(result['inbound'][2,3])
        self.assertFalse(result['outbound'][2,3])
        np.testing.assert_array_equal(result['connected'],progress_corridor(clear.T,b,a)['connected'].T)

    def test_glue_hold_cannot_resolve_blocked_diagonal(self):
        clear=np.array([[1,0,0],[0,1,1],[0,0,1]],bool)
        self.assertTrue(progress_corridor(clear,[0,1,0],[0,1,0])['simultaneous'][1,1])
        clear=clear[:2,:]
        self.assertFalse(progress_corridor(clear,[0,1],[0,1,0])['complete'])
        self.assertTrue(progress_corridor(clear,[0,0],[0,1,0])['complete'])
