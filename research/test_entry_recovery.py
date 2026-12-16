import unittest
import numpy as np
from entry_recovery import progress_bridge

class ProgressBridgeTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros(7)
        self.y=np.array([1.,1.,.2,-.9,1.,-.5,.5])
        self.rates=np.array([1.,2.,2.,2.,3.,3.,3.])

    def test_diagonal_hits_obstacle(self):
        def gap(p):
            return np.hypot(p[0]-.5,p[1]-.5)-.155
        via=progress_bridge(self.x,self.y,self.rates,gap)
        self.assertTrue(via)
        path=np.asarray([self.x,*via,self.y])
        self.assertTrue(np.allclose(path[:,2],.2*path[:,1]))
        self.assertTrue(np.allclose(path[:,6],.5*path[:,4]))
        self.assertTrue(np.all(np.diff(path[:,[0,1,4]],axis=0)>=-1e-12))
        for a,b in zip(path,path[1:]):
            self.assertGreaterEqual(min(gap(p) for p in np.linspace(a,b,200)),.001)

    def test_blocked_at_any_phase(self):
        calls=[]
        def barrier(q):
            calls.append(tuple(q))
            return abs(q[1]-.5)-.04
        self.assertIsNone(progress_bridge(self.x,self.y,self.rates,barrier,budget=16))
        self.assertLessEqual(len(calls),16)
        self.assertEqual(len(calls),len(set(calls)))

    def test_direct_and_bounds(self):
        self.assertEqual(progress_bridge(self.x,self.y,self.rates,lambda x:1.),[])
        self.assertIsNone(progress_bridge(self.x,self.y,self.rates,lambda x:0.))
        self.assertIsNone(progress_bridge(self.x,self.x,self.rates,lambda x:1.))
        with self.assertRaises(ValueError):
            progress_bridge(self.x,self.y,np.zeros(7),lambda x:1.)

    def test_endpoint_uses_incremental_follow(self):
        from unittest.mock import patch
        import entry_recovery as e
        anchor=[0.]*7
        path=dict(q7=[anchor,self.y.tolist()],time_s=[0.,1.],
                  events=[dict(phase='air',start=0.,end=1.)])
        with patch.object(e,'probe_entry',return_value={'stage':'endpoint'}), \
             patch.object(e,'recover_trip',return_value={'stage':'follow'}) as follow:
            result=e.local_trip(path,'sample',[],None,anchor,dict(index=20),None,None)
            self.assertEqual(result['stage'],'follow')
            self.assertEqual(follow.call_args.args[4]['index'],0)

    def test_reject_anchor_in_bead(self):
        import entry_recovery as e
        path=dict(q7=[self.x,self.y],time_s=[0.,1.],
                  events=[dict(phase='glue',start=0.,end=1.)])
        self.assertEqual(e.phase_trip(path,'sample',[],1,2,{},None,0,0,
                                      self.rates,None,None)['stage'],'no_air_anchor')

    def test_wave_deduplication_and_termination(self):
        from unittest.mock import patch
        import entry_recovery as e
        x=lambda i:dict(robot='A',tool='tip',index=i,q=[.2]*7,goal=0,approach_bound_s=.2)
        fleet=dict(paths={'A':{'q7':[self.x,self.y]}},pending=['a','b'])
        with patch.object(e,'pools',side_effect=[{'a':[x(0)],'b':[x(0)]},{'b':[x(0),x(1)]}]):
            gen=e.entry_waves(lambda:fleet,{'a':[],'b':[]},None,None,self.rates)
            self.assertEqual(next(gen)[0],'a')
            fleet['pending'].remove('a')
            self.assertEqual([row[2]['index'] for row in gen],[0,1])

if __name__=='__main__':unittest.main()
