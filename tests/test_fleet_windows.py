import unittest
from glueplan.fleet_windows import aligned_targets,trace_at_rail
import numpy as np
from glueplan.fleet_launch import delayed
from glueplan.fleet_repair import check_peers


def path(x,d=1.):
    return dict(time_s=[0.,d],q7=[[x],[x+1]],
                events=[dict(phase='glue',task=str(x),tool='t',start=0.,end=d)])


class Windows(unittest.TestCase):
    def test_relocated_trace(self):
        class Arm:
            rail_bounds=(0.,2.)
            axis_bounds=[[0.,2.],[-2.,2.]]
            def process_point(self,q):
                return sum(q),None,None
            def solve(self,x,u,rail,seed,**kwargs):
                return [rail,x-rail],{}
        p=path(0)
        p['q7']=[[0.,0.],[0.,1.]]
        def run(rail,ok):
            return trace_at_rail(p,p['events'][0],Arm(),[rail,0.],ok,lambda a,b:1.)
        seg=run(.5,lambda y:True)
        np.testing.assert_allclose(seg['q7'],[[.5,-.5],[.5,0.],[.5,.5]])
        self.assertEqual(run(.5,lambda y:y[1]>=0)['reason'],'static')
        self.assertEqual(run(3.,lambda y:True)['reason'],'rail')

    def test_alignment(self):
        paths={i:path(2*i,1.+i) for i in range(4)}
        result=aligned_targets(paths,lambda r,q:q[0],lambda a,b:abs(a-b))
        self.assertEqual(len(result['pairs']),6)
        self.assertEqual(result['compatible_groups'],1)
        item=result['targets'][0]
        self.assertEqual(item['starts'],{0:1.5,1:1.,2:.5,3:0.})
        self.assertEqual((item['span_s'],item['overlap_s']),(4.,1.))

    def test_blocking_pair(self):
        paths={i:path(i) for i in range(4)}
        res=aligned_targets(paths,lambda r,q:r,lambda a,b:0 if {a,b}=={0,3} else 1.)
        self.assertFalse(res['targets'])
        self.assertEqual(res['compatible_groups'],0)

    def test_centre_does_not_certify_approach(self):
        paths={0:path(0),1:path(0)}
        pose=lambda r,q:(r+1)*q[0]
        gap=lambda a,b:abs(a-b)
        item=aligned_targets(paths,pose,gap)['targets'][0]
        fleet={r:delayed(p,item['starts'][r]) for r,p in paths.items()}
        self.assertFalse(check_peers(fleet,pose,gap)['passed'])

    def test_idle_arm(self):
        p=path(1)
        p['events'][0]['phase']='hold'
        p['q7'][1]=p['q7'][0]
        self.assertFalse(aligned_targets({'idle':p},lambda r,q:q,lambda a,b:1.)['targets'])
