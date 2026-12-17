import unittest
import numpy as np
from glueplan.rail_coordination import coordinate_rails


class Model:
    axis_bounds=np.tile([-.5,.5],(7,1))
    J=np.eye(3,7,k=1)
    J[0,0]=1.
    def process_point(self,q):return self.J@q,None,None
    def point_and_jacobian(self,q):return self.J@q,None,self.J,None


def path(t,values,phases):
    q=[[0.,v,0.,0.,0.,0.,0.] for v in values]
    events=[dict(start=a,end=b,phase=phase,task=task,tool='tip')
            for a,b,(phase,task) in zip(t,t[1:],phases)]
    return dict(q7=q,time_s=t,events=events)


class Coordination(unittest.TestCase):
    def setUp(self):
        a=path([0.,.1,.6,.7],[0.,.1,.2,0.],[('air',None),('glue','long'),('exit',None)])
        b=path([0.,.2,.3,.8,.9,1.,1.1],[0.,0.,.05,.05,.3,.35,0.],
               [('wait',None),('glue','one'),('wait',None),('air',None),('glue','two'),('exit',None)])
        self.fleet=dict(paths={'west':a,'east':b},report=dict(passed=True))
        self.curves={'long':[[.1,0,0],[.2,0,0]]}

    def solve(self,clearance):
        def distance(a,b):
            x,y=(a[1],b[1]) if a[0]=='west' else (b[1],a[1])
            return 0. if y[1]>.26 and abs(x[0])<.01 and x[1]>.08 else .1
        return coordinate_rails(self.fleet,{(r,'tip'):Model() for r in self.fleet['paths']},
                self.curves,np.ones(7)*10,10.,10.,lambda *args:True,clearance,
                lambda r,q:(r,q),distance,forecast=lambda p,pair,t:abs(p['west']['q7'][1][0]-.02))

    def test_recover_and_rank(self):
        out=self.solve(lambda *args:.02)
        meta=out['rail_coordination']
        self.assertEqual(meta['shifted_task'],'long')
        self.assertAlmostEqual(meta['rail_m'],.02)
        self.assertAlmostEqual(meta['new_s'],.2)
        self.assertEqual(out['report']['makespan_s'],1.1)
        self.assertEqual(self.fleet['paths']['west']['q7'][1][0],0.)

    def test_static_reject_keeps_original(self):
        self.assertIs(self.solve(lambda *args:0.),self.fleet)

    def test_reject_source_mismatch(self):
        self.curves['long']=[[.15,0.,0.],[.2,0.,0.]]
        self.assertIs(self.solve(lambda *args:.01),self.fleet)
