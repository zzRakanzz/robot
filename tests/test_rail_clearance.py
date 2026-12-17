import unittest
import numpy as np
from glueplan.rail_clearance import separate_bases,shift_stroke


class Arm:
    axis_bounds=np.tile([-1.,1.],(7,1))
    J=np.eye(3,7,k=1)
    J[0,0]=1.
    def process_point(self,q):return self.J@q,None,None
    def point_and_jacobian(self,q):return self.J@q,None,self.J,None


class TestBaseShift(unittest.TestCase):
    def test_stretch_only_changed_dry_edges(self):
        from glueplan.rail_clearance import stretch_joins
        p=dict(time_s=[0.,1.,2.,3.,4.,5.],q7=[[0.]*7 for _ in range(6)],
               events=[dict(start=a,end=b,phase=k,tool=k)for a,b,k in
                       [(0.,2.,'air'),(2.,3.,'glue'),(3.,5.,'exit')]])
        out=stretch_joins(p,1,lambda t,x,y:2. if t=='air' else 3.)
        self.assertEqual(out['time_s'],[0.,1.,3.,4.,7.,8.])
        self.assertEqual([e['end'] for e in out['events']],[3.,4.,8.])
        self.assertEqual(p['time_s'][-1],5.)

    def test_preserve_spray_direction_when_position_has_multiple_solutions(self):
        class Coupled(Arm):
            J=Arm.J.copy()
            J[0,4]=1.
            def process_point(self,q):
                return self.J@q,np.array([np.sin(q[1]),0.,np.cos(q[1])]),None
            def point_and_jacobian(self,q):
                point,direction,_=self.process_point(q)
                angular=np.zeros((3,7))
                angular[:,1]=[np.cos(q[1]),0.,-np.sin(q[1])]
                return point,direction,self.J,angular
        a=Coupled()
        p=dict(time_s=[0.,1.,2.,3.],q7=[[0.,v,0.,0.,0.,0.,0.] for v in (0.,.2,.3,0.)],
               events=[dict(phase=k,start=i,end=i+1)for i,k in enumerate(['air','glue','exit'])])
        changed=shift_stroke(p,1,a,.35)
        for i in (1,2):
            x,d,_=a.process_point(p['q7'][i])
            y,u,_=a.process_point(changed['q7'][i])
            self.assertLess(np.linalg.norm(d-u),1.e-4)
            self.assertLess(np.linalg.norm(x-y),2.e-5)
            self.assertAlmostEqual(changed['q7'][i][0],.35)

    def test_preserve_targets(self):
        arm=Arm()
        p=dict(time_s=[0.,1.,2.,3.],q7=[[0.,v,0.,0.,0.,0.,0.] for v in (0.,.2,.3,0.)],
               events=[dict(phase=k,start=i,end=i+1)for i,k in enumerate(['air','glue','exit'])])
        self.assertIsNone(shift_stroke(p,1,arm,1.1))
        out=next(separate_bases(p,1,arm,[[0.]],lambda q,x:abs(q[0]-x[0]),step=.02,margin=.05))
        self.assertAlmostEqual(out['q7'][1][0],-.06)
        for x,y in zip(p['q7'],out['q7']):
            self.assertTrue(np.linalg.norm(arm.J@x-arm.J@y)<.00002)
        self.assertEqual(p['q7'][1][0],0.)
        p['events'][0]['phase']='wait'
        self.assertIsNone(shift_stroke(p,1,arm,.5))
