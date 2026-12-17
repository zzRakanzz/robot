import unittest
from unittest.mock import patch
import numpy as np
from glueplan.opening_modes import trace_pose
from glueplan.fleet_repair import recover_missing


class OpeningRecovery(unittest.TestCase):
    def test_full_span_rechecks_interpolated_edges(self):
        from glueplan.opening_modes import opening_modes
        from types import SimpleNamespace
        import sys
        q=lambda x,y:[x,y,0.,0.,0.,0.,0.]
        curve=[[0.,0.,0.],[.01,.003,0.],[.02,0.,0.]]
        a=SimpleNamespace(joint_count=5,axis_bounds=np.tile([-1.,1.],(7,1)),
                          process_point=lambda q:(q[:3],),point_and_jacobian=lambda q:(q[:3],None,np.eye(3,7),None))
        hint=dict(robot='A',tool='tip',source_u=[0.,1.],q7=[q(0,0),q(.02,0)],span=1.)
        path=dict(q7=[q(0,0)],time_s=[0.],events=[dict(phase='air',start=0.,end=0.)])
        with patch.dict(sys.modules,{'analytic_spray_ik':SimpleNamespace(AnalyticArm=None)}),patch(
                'glueplan.opening_modes._approaches',return_value=[]):
            modes=list(opening_modes({'A':path},{'x':curve},{('A','tip'):a},None,
                        lambda *args:.02,lambda *args:.1,0.,partials={'x':{'edge':hint}}))
        self.assertEqual([m['method'] for m in modes],['opening_refinement'])
        self.assertGreater(len(modes[0]['process']['q7']),2)
        self.assertFalse(modes[0]['joint_verified'])

    def test_interior_extension_requires_dense_recheck(self):
        from glueplan.opening_modes import opening_modes
        from types import SimpleNamespace
        import sys
        q=lambda x:[x,0.,0.,0.,0.,0.,0.]
        path=dict(q7=[q(0)],time_s=[0.],events=[dict(phase='air',start=0.,end=0.)])
        a=SimpleNamespace(joint_count=5,axis_bounds=np.tile([-1.,1.],(7,1)),
                          process_point=lambda q:(q[:3],),point_and_jacobian=lambda q:(q[:3],None,np.eye(3,7),None))
        partial=dict(robot='A',tool='tip',source_u=[.25,.75],q7=[q(.005),q(.015)])
        def run(clearance):
            with patch.dict(sys.modules,{'analytic_spray_ik':SimpleNamespace(AnalyticArm=None)}),patch(
                    'glueplan.opening_modes._approaches',return_value=[]):
                return list(opening_modes({'A':path},{'x':[[0.,0.,0.],[.02,0.,0.]]},
                    {('A','tip'):a},None,clearance,lambda *args:.05,0.,
                    partials={'x':{'interior':dict(partial,span=.5)}}))
        modes=run(lambda *args:.01)
        self.assertEqual([m['method'] for m in modes],['opening_extension'])
        self.assertFalse(modes[0]['joint_verified'])
        self.assertEqual(run(lambda r,t,q:0. if .009<q[0]<.011 else .01),[])

    def test_first_along_only_hit_keeps_other_bank_turn_search(self):
        from types import SimpleNamespace
        from glueplan.opening_modes import opening_modes
        import sys
        paths={}
        arms={}
        for r,y in [('far',-1.),('near',1.)]:
            base=np.eye(4)
            base[1,3]=y
            arms[r,'t']=SimpleNamespace(joint_count=5,base_zero=base,
                axis_bounds=np.tile([-1.,1.],(7,1)),process_point=lambda q:(np.zeros(3),),
                tool=lambda q:np.eye(4))
            paths[r]=dict(q7=[[0.]*7],time_s=[0.],events=[dict(phase='air',start=0.,end=0.)])
        curves={'job':[[0.,.8,0.],[0.,.9,0.]]}
        def trace(a,q,pts,R,free):
            return {} if a.base_zero[1,3]<0 or R.ndim==3 else None
        def accept(task,pts,path,arm,mode,*args,on_trace,**kwargs):
            on_trace(dict(mode,task=task))
        with patch.dict(sys.modules,{'analytic_spray_ik':SimpleNamespace(AnalyticArm=None)}), \
             patch('glueplan.opening_modes.gun_tests',return_value=(None,None)), \
             patch('glueplan.opening_modes.screen_stroke',return_value=[(0,np.eye(3),[0.,0.,1.])]), \
             patch('glueplan.opening_modes.turn_strokes',return_value=[(1,np.stack([np.eye(3)]*2),[0.,0.,1.])]), \
             patch('glueplan.opening_modes.trace_pose',side_effect=trace), \
             patch('glueplan.opening_modes.recover_trip',side_effect=accept):
            modes=list(opening_modes(paths,curves,arms,None,None,None,0.,rounds=1))
        self.assertEqual([(m['robot'],m['method']) for m in modes],
                         [('far','opening'),('near','opening_turn')])

    def test_opening_resume_preserves_rng_and_interrupted_scope(self):
        from types import SimpleNamespace
        from glueplan.opening_modes import opening_modes
        import sys
        a=SimpleNamespace(joint_count=5,base_zero=np.eye(4),
                          axis_bounds=np.tile([-1.,1.],(7,1)),
                          process_point=lambda q:(np.zeros(3),),tool=lambda q:np.eye(4))
        paths={'r':dict(q7=[[0.]*7],time_s=[0.],events=[dict(phase='air',start=0.,end=0.)])}
        curves={key:[[0.,1.,0.],[0.,1.1,0.]] for key in ('a','b')}
        saved={}
        seeds=[]
        def run(history,callback):
            return list(opening_modes(paths,curves,{('r','t'):a},None,None,None,0.,
                        rounds=2,completed=history,on_complete=callback))
        def stop(wave,task,row):
            if task=='b':
                raise InterruptedError
            saved[task]=row
        with patch.dict(sys.modules,{'analytic_spray_ik':SimpleNamespace(AnalyticArm=None)}), \
             patch('glueplan.opening_modes.gun_tests',return_value=(None,None)), \
             patch('glueplan.opening_modes.screen_stroke',return_value=[(1,np.eye(3),[0.,0.,1.])]), \
             patch('glueplan.opening_modes.turn_strokes',return_value=[]), \
             patch('glueplan.opening_modes.trace_pose',side_effect=lambda a,q,*x:seeds.append(q)):
            with self.assertRaises(InterruptedError):
                run({},stop)
            self.assertEqual(list(saved),['a'])
            self.assertEqual(len(seeds),8)
            previous=seeds[4:]
            seeds.clear()
            self.assertEqual(run(saved,None),[])
            np.testing.assert_array_equal(previous,seeds)

    def test_launch_seed_survives_many_air_nodes_and_other_tasks(self):
        from types import SimpleNamespace
        from glueplan.opening_modes import opening_modes
        import sys
        arm=SimpleNamespace(joint_count=5,base_zero=np.eye(4),axis_bounds=np.tile([-1.,1.],(7,1)),
                            process_point=lambda q:(q[:3],),tool=lambda q:np.eye(4))
        path=dict(q7=[[.9]*7]+[[0.]*7 for _ in range(45)],time_s=list(range(46)),
                  events=[dict(phase='air',start=0.,end=45.)])
        traces=[]
        with patch.dict(sys.modules,{'analytic_spray_ik':SimpleNamespace(AnalyticArm=None)}), \
             patch('glueplan.opening_modes.gun_tests',return_value=(None,None)), \
             patch('glueplan.opening_modes.screen_stroke',return_value=[(1,np.eye(3),[0.,0.,1.])]), \
             patch('glueplan.opening_modes.turn_strokes',return_value=[]), \
             patch('glueplan.opening_modes.trace_pose',side_effect=lambda a,q,*x:traces.append(q)):
            curves={k:[[0.,0.,0.],[0.,.1,0.]] for k in ('a','b')}
            list(opening_modes({'arm':path},curves,{('arm','t'):arm},None,None,None,0.,rounds=3))
        np.testing.assert_array_equal(traces[0],path['q7'][15])
        np.testing.assert_array_equal(traces[2],path['q7'][0])
        np.testing.assert_array_equal(traces[:6],traces[6:])

    def test_stroke_side_is_relative_to_station_plane(self):
        from glueplan.opening_modes import _approaches
        points=np.array([[0.,2.,0.],[1.,2.5,0.]])
        from types import SimpleNamespace
        def model(y):
            base=np.eye(4)
            base[1,3]=y
            return SimpleNamespace(base_zero=base)
        arms={('r','tool'):model(1.),('s','tool'):model(3.)}
        self.assertEqual(list(_approaches(points,2.,set(),arms,2)),[-.5,.5])
        covered=set()
        sides=_approaches(points,2.,covered,arms,6)
        self.assertEqual(next(sides),-.5)
        covered.add(('r','tool'))
        self.assertEqual(list(sides),[.5])
        self.assertEqual(list(_approaches(points,2.,covered,arms,2)),[.5])
        self.assertEqual(list(_approaches(points,2.,set(arms),arms,6)),[])
        points[:,1]=2.
        self.assertEqual(list(_approaches(points,2.,set(),arms,2)),[1.,-1.])

    def test_arm_failure_reopens_turns_after_gun_clears(self):
        from glueplan.opening_modes import _stroke_rounds
        fixed=[(1.,'a',1,np.eye(3))]
        with patch('glueplan.opening_modes.turn_strokes',
                   return_value=[('2-5',None,[0.,0.,.6])]) as retry:
            rows=list(_stroke_rounds(fixed,[('a',(123,))],set(),6))
            retry.assert_called_once_with(123)
        self.assertEqual([rank for rank,_ in rows],list(range(6))*2)
        self.assertEqual(rows[6][1],[(.6,'a','2-5',None)])

    def test_full_trace_skips_deferred_turns_and_empty_budget(self):
        from glueplan.opening_modes import _stroke_rounds
        covered=set()
        with patch('glueplan.opening_modes.turn_strokes') as retry:
            it=_stroke_rounds([], [('a',())], covered,2)
            next(it)
            covered.add(('r','a'))
            self.assertEqual(list(it),[(1,[])])
            self.assertEqual(list(_stroke_rounds([], [('a',())],set(),0)),[])
            retry.assert_not_called()

    def test_timed_starts_use_only_dry_anchors_and_real_wrist_limits(self):
        from scipy.spatial import cKDTree
        from glueplan.opening_modes import timed_starts,dry_anchors
        path=dict(time_s=[0.,1.,2.,3.],q7=[[v]+[0.]*6 for v in (0.,1.,2.,3.)],
                  events=[dict(start=0.,end=1.,phase='air'),dict(start=1.,end=3.,phase='glue')])
        anchors=dry_anchors(path)
        self.assertEqual(anchors[:,0].tolist(),[0.,1.])
        speed=np.array([.1,1.,1.,1.,1.,1.,1.])
        tree=cKDTree(anchors/speed)
        choices=np.zeros((2,7))
        choices[0,0]=.2
        choices[1,6]=6.
        limits=np.tile([-6.1,6.1],(7,1))
        ranked=timed_starts(choices,limits,tree,speed)
        self.assertAlmostEqual(ranked[0,6],6.-2*np.pi)
        self.assertEqual(len(ranked),3)
        limits[6,0]=0.
        self.assertEqual(timed_starts(choices,limits,tree,speed)[0,0],.2)
        self.assertEqual(choices[1,6],6.)

    def test_arc_turn_uses_source_order_and_intermediate_orientation(self):
        from scipy.spatial.transform import Rotation
        from types import SimpleNamespace
        from glueplan.wrist_directions import turn_strokes
        arm=SimpleNamespace(physical_tip=np.zeros(3),virtual_extension_m=0.,
                            spray_axis=np.array([0.,0.,1.]))
        pts=np.array([[0.,0.,0.],[.01,0.,0.],[.04,0.,0.]])
        start=np.eye(3)
        end=Rotation.from_rotvec([0.,0.,1.]).as_matrix()
        def clear(T):
            return np.isclose(Rotation.from_matrix(T[:3,:3]).as_rotvec()[2],T[0,3]/.04)
        rotations=[(0,start,np.ones(3)),(1,end,np.ones(3))]
        with patch('glueplan.wrist_directions.wrist_directions',return_value=rotations):
            args=(arm,pts,[0,1,0],[0,0,1],lambda T:True)
            rows=list(turn_strokes(*args,clear))
            self.assertEqual(len(rows),1)
            self.assertEqual(list(turn_strokes(*args,lambda T:clear(T) and T[0,3]!=.01)),[])
        def follow(a,q,p,R):
            self.assertTrue(np.isclose(Rotation.from_matrix(R).as_rotvec()[2],p[0]/.04))
            return np.r_[p,0.,0.,0.,0.]
        with patch('glueplan.opening_modes.tool_pose_seed',side_effect=follow):
            trace=trace_pose(arm,None,pts,rows[0][1],lambda q:True)
        self.assertGreater(len(trace['q7']),len(pts))
        self.assertEqual(trace['q7'][-1][0],.04)

    def test_rail_candidates_use_bounds_and_interior_points_then_rank_by_history(self):
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from glueplan.opening_modes import rail_seeds
        a=SimpleNamespace(mount=np.eye(4),axis_bounds=np.array([[2.,4.]]))
        def solve(point,axis,roll,rails):
            if point[0]==1:
                rails=rails[rails<=3.]
            return np.column_stack([rails,np.zeros((len(rails),6))])
        model=SimpleNamespace(arm=a,a0=np.array([0.,0.,1.]),
                              alignment=lambda axis:Rotation.identity(),solve=solve)
        points=np.array([[0,0,0],[1,0,0],[2,0,0]])
        rows=rail_seeds(model,points,np.eye(3),[[4.,0.,0.,0.,0.,0.,0.]])
        self.assertEqual((rows[0,0],rows[-1,0]),(3.,2.))
        a.axis_bounds[0]=[3.25,4.]
        self.assertEqual(len(rail_seeds(model,points,np.eye(3),rows)),0)

    def test_turn_retains_source_corner_and_stops_on_contact(self):
        pts=[[0,0,0],[.012,0,0],[.012,.032,0]]
        with patch('glueplan.opening_modes.tool_pose_seed',
                   side_effect=lambda a,q,x,R:np.r_[x,0.,0.,0.,0.]):
            trace=trace_pose(None,None,pts,None,lambda q:True)
            self.assertEqual(trace['source_u'][0],0.)
            self.assertEqual(trace['source_u'][-1],1.)
            self.assertTrue(any(np.allclose(q[:3],pts[1]) for q in trace['q7']))
            self.assertIsNone(trace_pose(None,None,pts,None,lambda q:q[1]<.01))

    def test_failed_air_bridge_never_counts_as_a_completed_task(self):
        calls=[]
        mode=dict(task='s',robot='a',tool='t',process={},mode_id='opening/s')
        def generate(paths,missing):
            calls.append(list(missing))
            return [mode]
        with patch('glueplan.route_recovery.recovery_seeds',side_effect=lambda *a,**k:{'s':[]}), \
             patch('glueplan.route_recovery.recover_trip',return_value=dict(stage='connection')) as solve:
            result=recover_missing({'a':dict(events=[])},{'s':[[0,0,0],[0,.01,0]]},
                {('a','t'):None},None,None,None,None,allowed_waits=None,opening_search=generate)
        self.assertEqual(calls,[['s']])
        self.assertEqual(solve.call_count,1)
        self.assertEqual(result['pending'],['s'])
        self.assertIsNone(result['report'])
