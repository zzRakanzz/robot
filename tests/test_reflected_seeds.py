import unittest
import numpy as np
from glueplan.reflected_seeds import reflected_neighbors, reflected_seeds


class Arm:
    rail_sign=-1.
    axes=np.array([[0.,0.,1.],[0.,1.,0.],[1.,0.,0.]])
    axis_bounds=np.tile([-2.,2.],(4,1))
    def __init__(self,x,y):
        self.base_zero=np.eye(4)
        self.base_zero[:2,3]=[x,y]
    def process_point(self,q):
        point=self.base_zero[:3,3]+np.array([-q[0],q[1],q[2]])
        return point,np.array([0.,np.sin(q[3]),np.cos(q[3])]),point
    def point_and_jacobian(self,q):
        p,d,_=self.process_point(q)
        return p,d,np.diag([-1.,1.,1.,1.])[:3],np.zeros((3,4))


class Reflection(unittest.TestCase):
    def test_joint_reach_after_rail_projection_does_not_move_the_stop(self):
        from glueplan.trace_proposals import trace_proposals
        class RedundantArm(Arm):
            def process_point(self,q):
                p,d,o=super().process_point(q)
                p[0]+=np.sin(q[3])
                return p,d,o
            def point_and_jacobian(self,q):
                p,d,J,D=super().point_and_jacobian(q)
                J[0,3]=np.cos(q[3])
                return p,d,J,D
        a,b=Arm(0.,1.),RedundantArm(0.,1.)
        b.axis_bounds=b.axis_bounds.copy()
        b.axis_bounds[0]=[.35,.70]
        prior=dict(process=dict(q7=[[.1,0.,0.,0.],[.11,0.,0.,0.]]))
        refs=[[-.1,1.,0.],[-.11,1.,0.]]
        self.assertFalse(list(trace_proposals(prior,a,b,refs)))
        trial=next(trace_proposals(prior,a,b,refs,allow_joint_reach=True))
        q=np.array(trial['process']['q7'])
        self.assertTrue(np.all((q[:,0]>=.35)&(q[:,0]<=.70)))
        np.testing.assert_allclose([b.process_point(x)[0] for x in q],refs,atol=.00005)
        b.axis_bounds[3,1]=.01
        self.assertFalse(list(trace_proposals(prior,a,b,refs,allow_joint_reach=True)))

    def test_adjacent_carriage_reprojects_without_exceeding_its_own_stop(self):
        from glueplan.trace_proposals import trace_proposals
        a,b=Arm(1.,-1.),Arm(1.3,-1.)
        b.axis_bounds=b.axis_bounds.copy()
        b.axis_bounds[0]=[.4,.5]
        prior=dict(process=dict(q7=[[.1,.2,.3,.4],[.11,.2,.3,.4]]))
        refs=[[.9,-.8,.3],[.89,-.8,.3]]
        row=next(trace_proposals(prior,a,b,refs))
        q=np.array(row['process']['q7'])
        self.assertTrue(np.all((q[:,0]>=.4)&(q[:,0]<=.5)))
        np.testing.assert_allclose([b.process_point(x)[0] for x in q[[0,-1]]],refs,atol=.00005)
        self.assertEqual(prior['process']['q7'][0][0],.1)
        b.axis_bounds[0]=[1.,2.]
        self.assertFalse(list(trace_proposals(prior,a,b,refs)))

    def test_local_reflection_with_unmatched_extent(self):
        from glueplan.trace_proposals import reflected_starts
        a,b=Arm(1.,-1.),Arm(1.02,1.)
        mode=dict(task='reference',robot='a',tool='x',
                  process=dict(q7=[[.1,.2,.3,.4],[.11,.2,.3,.4]]))
        curve=[[.35,.8,.3],[.89,.8,.3],[1.45,.8,.3]]
        arms={('a','x'):a,('b','y'):b}
        rows=list(reflected_starts(mode,arms,curve,centre_y=0.,radius=.015))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual((row['robot'],row['goal']),('b',1))
            np.testing.assert_allclose(b.process_point(np.array(row['q']))[0],curve[1],atol=.00005)
        self.assertFalse(list(reflected_starts(mode,arms,curve,centre_y=.3,radius=.015)))

    def test_pool_uses_current_glue_and_opposite_air_only(self):
        from glueplan.reflected_seeds import reflected_pool
        arms={('a','tip'):Arm(1.,-1.),('b','tip'):Arm(1.,1.)}
        paths={'a':dict(time_s=[0.,1.],q7=[[.1,.2,.3,.4],[.11,.2,.3,.4]],
                        events=[dict(phase='glue',task='src',start=0.,end=1.,tool='tip')]),
               'b':dict(time_s=[0.,1.],q7=[[.1,-.3,.3,0.],[.1,-.2,.3,0.]],
                        events=[dict(phase='air',start=0.,end=1.)])}
        curves={'src':[[.9,-.8,.3],[.89,-.8,.3]],'dst':[[.89,.8,.3],[.9,.8,.3]]}
        rows=reflected_pool(paths,curves,['dst'],arms,centre_y=0.)['dst']
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual((row['robot'],row['donor']),('b','src'))
            np.testing.assert_allclose(arms['b','tip'].process_point(np.array(row['q']))[0],
                                       curves['dst'][row['goal']],atol=.00005)
        paths['a']['events'].clear()
        self.assertEqual(reflected_pool(paths,curves,['dst'],arms,centre_y=0.)['dst'],[])

    def test_both_directions_and_offset(self):
        curves={'donor':[[.1,-.4,0.],[.2,-.4,0.]],
                'opposite':[[.2,.6,0.],[.1,.6,0.]],'partial':[[.1,.6,0.]]}
        pairs=reflected_neighbors(curves,['donor'],['opposite','partial'],centre_y=.1,radius=.02)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0][1],'opposite')
        self.assertEqual(curves['opposite'][0][1],.6)

    def test_registered_base_and_new_target(self):
        source,target=Arm(1.,-1.),Arm(1.02,1.)
        x=np.array([.1,.2,.3,.4])
        goal=np.array([.905,.798,.29])
        q=next(reflected_seeds(source,target,x,goal))
        np.testing.assert_allclose(target.process_point(q)[0],goal,atol=.00005)
        np.testing.assert_allclose(x,[.1,.2,.3,.4])
        self.assertTrue((np.abs(q)<=2.).all())
        self.assertAlmostEqual(q[-1],-.4)

    def test_bridge_retains_air_anchor_and_target_limits(self):
        from glueplan.reflected_seeds import reflected_bridges
        a,b=Arm(1.,-1.),Arm(1.,1.)
        path=dict(q7=[[0.,.8,0.,0.],[0.,.4,0.,0.],[0.,.1,0.,0.],[0.,.2,0.,0.]],
                  time_s=[0.,1.,2.,3.])
        target=dict(q7=[[0.,-.8,0.,0.],[0.,-.7,0.,0.],[0.,-.1,0.,0.]],
                    time_s=[0.,1.,2.],events=[dict(start=0.,end=1.,phase='air')])
        results=list(reflected_bridges(path,dict(start=2.,end=3.),a,b,target,np.array([0.,-.1,0.,0.])))
        self.assertTrue(results)
        for index,via in results:
            self.assertLessEqual(index,1)
            self.assertTrue(np.all(np.abs(via)<=2.))
            self.assertLess(via[-1][1],0.)

    def test_project_curve_keeps_new_point_order(self):
        from glueplan.trace_proposals import trace_proposals
        a,b=Arm(1.,-1.),Arm(1.02,1.)
        prior=dict(process=dict(q7=[[.1,.2,.3,.4],[.11,.2,.3,.4]]))
        targets=[[.89,.8,.3],[.9,.81,.3],[.91,.8,.31]]
        row=next(trace_proposals(prior,a,b,targets,reflect=True))
        q=row['process']['q7']
        np.testing.assert_allclose([b.process_point(np.array(x))[0] for x in (q[0],q[-1])],
                                   [targets[0],targets[-1]],atol=.00005)
        self.assertFalse(list(trace_proposals(prior,a,b,targets,reflect=False)))

    def test_other_kinematics_not_forced(self):
        source,target=Arm(1.,-1.),Arm(1.,1.)
        target.axes=target.axes.copy()
        target.axes[0]=[1.,0.,0.]
        self.assertFalse(list(reflected_seeds(source,target,np.zeros(4),np.zeros(3))))
