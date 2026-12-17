import unittest
import numpy as np
from glueplan.entry_recovery import progress_bridge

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
        from glueplan import entry_recovery as e
        anchor=[0.]*7
        path=dict(q7=[anchor,self.y.tolist()],time_s=[0.,1.],
                  events=[dict(phase='air',start=0.,end=1.)])
        with patch.object(e,'probe_entry',return_value={'stage':'endpoint'}), \
             patch.object(e,'recover_trip',return_value={'stage':'follow'}) as follow:
            result=e.local_trip(path,'sample',[],None,anchor,dict(index=20),None,None)
            self.assertEqual(result['stage'],'follow')
            self.assertEqual(follow.call_args.args[4]['index'],0)

    def test_reject_anchor_in_bead(self):
        from glueplan import entry_recovery as e
        path=dict(q7=[self.x,self.y],time_s=[0.,1.],
                  events=[dict(phase='glue',start=0.,end=1.)])
        self.assertEqual(e.phase_trip(path,'sample',[],1,2,{},None,0,0,
                                      self.rates,None,None)['stage'],'no_air_anchor')


class ResidualTests(unittest.TestCase):
    def setUp(self):
        from test_route_recovery import Arm
        self.arm=Arm()
        self.q=lambda x:[x]+[0.]*6
        self.path=dict(time_s=[0.,1.,2.,3.],q7=list(map(self.q,[0.,.05,.07,0.])),
                       events=[dict(phase=p,start=i*1.,end=i+1.,tool='T',task='initial')
                               for i,p in enumerate(('air','glue','exit'))])
        self.curves={'initial':[[.05,0.,0.],[.07,0.,0.]],'m':[[.05,.01,0.],[.05,.02,0.]],
                     'n':[[.07,.03,0.],[.07,.04,0.]]}
        self.saved=[]
    def solve(self,paths,state=None,peers=False,deny=False):
        from unittest.mock import patch
        from glueplan.fleet_repair import recover_missing
        owners={k:{'A'} for k in self.curves}
        if deny:owners['n']=set()
        def gap(r,t,q):
            self.assertEqual(r,'A')
            return .01
        def distance(a,b):
            return 0. if peers and max(a[1],b[1])>.005 else .05
        with patch('glueplan.route_recovery.local_entry_pools',
                   side_effect=lambda current,todo,*args,**kw:{k:[] for k in todo}):
            return recover_missing(paths,self.curves,{('A','T'):self.arm},gap,
                lambda *a:.05,lambda r,q:q,distance,allowed_waits=lambda *a:[],
                axis_speeds=np.ones(7),allowed_owners=owners,search_state=state,
                on_accept=self.saved.append,deferred={},max_trials=4)
    def test_real_trip_resume(self):
        import json
        full=self.solve({'A':self.path})
        self.assertEqual(full['pending'],[])
        self.assertEqual(len(self.saved),2)
        first=json.loads(json.dumps(self.saved[0],default=lambda x:x.tolist()))
        self.assertTrue(first['search_state']['residual']['queue'])
        self.saved=[]
        resumed=self.solve(first['paths'],first['search_state'])
        self.assertEqual(len(self.saved),1)
        self.assertEqual(full['paths'],resumed['paths'])
        self.assertTrue(resumed['report']['passed'])
        self.assertEqual(full['paths']['A']['q7'][-1],self.q(0))
    def test_forbidden_owner_is_never_added(self):
        result=self.solve({'A':self.path},deny=True)
        self.assertEqual(result['pending'],['n'])
        self.assertEqual(len(self.saved),1)
    def test_peer_conflict_is_not_accepted(self):
        other=dict(time_s=[0.,1.],q7=[self.q(0),self.q(0)],
                   events=[dict(phase='wait',start=0.,end=1.,task=None,tool='T')])
        result=self.solve({'A':self.path,'B':other},peers=True)
        self.assertEqual(self.saved,[])
        self.assertEqual(result['pending'],['m','n'])
        self.assertTrue(any(e['stage']=='peer_conflict' for e in result['attempts']))
    def test_phase_query_limit_is_consumed(self):
        from glueplan.entry_recovery import residual_trials
        from unittest.mock import patch
        state={'wave':1,'queue':[],'seen':[],'phases':False,'count':1}
        mode=dict(task_id='m',robot_id='A',tool_symbol='T',mode_id='mode',
                  current_numeric_pass=True,body_self_verified=True,
                  process=dict(q7=[self.q(.051),self.q(.059)],source_u=[0.,1.]))
        limit={'A':3}
        with patch('glueplan.entry_recovery.pools',return_value={}):
            trials=list(residual_trials(lambda:{'A':self.path},{'m':self.curves['m']},
                {('A','T'):self.arm},{'m':{'A'}},np.ones(7),[mode],state,limit,
                lambda *args:.05,lambda *args:.1,4,None))
        self.assertEqual(limit['A'],0)
        self.assertEqual(sum(row['phase_queries'] for row,_ in trials),3)
        self.assertTrue(all(trial['stage']=='unlinked' for _,trial in trials))
