"""When a local start is blocked the other endpoint must still be examined."""
import unittest
from unittest.mock import patch
import numpy as np
from glueplan.branch_trace import _merge_traces, competing_traces
from glueplan.fleet_repair import recover_missing


class Arm:
    axis_bounds=np.tile([-1.,1.],(7,1))
    def process_point(self,q):
        return (q[:3],)
    def point_and_jacobian(self,q):
        return q[:3],None,np.eye(3,7),None


curve=[[0.,0.,0.],[.01,0.,0.]]


class Prior:
    def scores(self,arm,centre,target,directions,turn):
        return np.full(len(directions),turn)


def entries():
    return {i:dict(proposal=dict(robot=r,tool=t,goal=i,q=[0.]*7,index=0),
                   turn=dict(turn_score=v),stats={})
            for i,(r,t,v) in enumerate([('a','t',.1),('b','u',.9)])}


class TestProbes(unittest.TestCase):
    def test_lazy_and_stable(self):
        calls=[]
        def probe(k,scores):
            for x in scores:
                yield x
                calls.append((k,x))
            return k
        streams=_merge_traces((k,probe(k,v)) for k,v in
                               [(0,[.9,.4]),(1,[]),(2,[.9,.7])])
        self.assertEqual(next(streams),(1,1))
        self.assertEqual(calls,[])
        self.assertEqual(next(streams),(2,2))
        self.assertEqual(calls,[(0,.9),(2,.9),(2,.7)])
        self.assertEqual(list(streams),[(0,0)])

    def test_joint_ranking_preserves_tool_and_dispense_order(self):
        calls=[]
        items=entries()
        arms={('a','t'):Arm(),('b','u'):Arm()}
        lead_calls=[]
        def check(r,t,q):
            if r=='a':
                lead_calls.append(t)
                if len(lead_calls)<=25+24:return 0.
            if np.linalg.norm(q[3:])<=.32+1e-8:return 0.
            calls.append((r,t))
            return .01
        gen=competing_traces(curve,items,arms,check,Prior())
        idx,hint=next(gen)
        self.assertEqual(idx,1)
        self.assertEqual(set(calls),{('b','u')})
        self.assertEqual(len(lead_calls),25+24)
        self.assertEqual(items[0]['stats']['seed_queries'],len(lead_calls))
        self.assertEqual(hint['source_u'],[0.,.5,1.])
        np.testing.assert_allclose(np.asarray(hint['q7'])[:,0],[0.,.005,.01],atol=5e-5)
        self.assertEqual(next(gen)[0],0)
        self.assertIn(('a','t'),calls)

    def test_early_hit_skips_all_other_branch_work(self):
        items=entries()
        arms={('a','t'):Arm(),('b','u'):Arm()}
        def check(r,t,q):
            self.assertEqual((r,t),('a','t'))
            return .01 if np.linalg.norm(q[3:])>.32+1e-8 else 0.
        prior=Prior()
        with patch.object(prior,'scores',wraps=prior.scores) as rank:
            gen=competing_traces(curve,items,arms,check,prior)
            idx,hint=next(gen)
            self.assertEqual(idx,0)
            self.assertIsNotNone(hint)
            self.assertEqual(items[0]['stats']['seed_queries'],26)
            self.assertEqual(items[1]['stats'],{})
            rank.assert_called_once()
            gen.close()

    def test_no_rank_without_block_and_finite_scores(self):
        items=entries()
        arms={('a','t'):Arm(),('b','u'):Arm()}
        items[0]['turn']['turn_score']=np.nan
        opts=(curve,items,arms)
        ok=list(competing_traces(*opts,lambda *a:.02,Prior()))
        self.assertTrue(all(x is not None for _,x in ok))
        with self.assertRaisesRegex(ValueError,'finite'):
            list(competing_traces(*opts,lambda *a:0.,Prior()))
        items[0]['turn']=None
        self.assertEqual(sorted(competing_traces(*opts,lambda *a:0.,Prior())),[(0,None),(1,None)])
        self.assertTrue(all(v['stats']['seed_queries']<=91 for v in items.values()))

    def test_peer_failure_does_not_discard_second_goal(self):
        park=dict(time_s=[0.,1.],q7=[[0.]*7]*2,
                  events=[dict(phase='air',task=None,start=0,end=1)])
        paths={'a':park}
        seeds=[dict(robot='a',tool='t',index=0,goal=i,q=[0.]*7) for i in (0,1)]
        inspected=[]
        accepted=[]
        def recover(task,c,p,arm,seed,*args,**kw):
            if kw['process_hint'] is None:
                return dict(stage='follow',feedback=dict(visited=0,blocked_u=float(seed['goal']),
                                                          reason='no_local_step'))
            inspected.append(seed['goal'])
            self.assertEqual(kw['process_hint']['source_u'],[0.,.5,1.])
            trial=dict(stage='static_pass',trip=park,anchor=0,samples=3,robot='a')
            if not kw['accept_trip'](trial):trial['stage']='peer_conflict'
            return trial
        def schedule(*args,**kwargs):
            return dict(joint_verified=len(inspected)==2,forecasts=[],rejected=[],advance_s=0.,
                        paths=paths,report=dict(makespan_s=1.))
        with patch('glueplan.route_recovery.local_entry_pools',return_value={'S':seeds}), \
             patch('glueplan.route_recovery.recover_trip',side_effect=recover), \
             patch('glueplan.fleet_repair.schedule_trip',side_effect=schedule) as gate, \
             patch('glueplan.approach_seed.approach_seed',return_value=dict(stage='budget',queries=30)), \
             patch('glueplan.body_field.BlockedPoseOrder',return_value=Prior()):
            result=recover_missing(paths,{'S':curve},{('a','t'):Arm()},
                lambda r,t,q:.02 if np.linalg.norm(q[3:])>.32+1e-8 else 0.,
                None,None,None,allowed_waits=lambda *a:[],axis_speeds=np.ones(7),
                geometry=object(),max_trials=2,on_accept=accepted.append)
        self.assertEqual(gate.call_count,2)
        self.assertEqual(inspected,[0,1])
        self.assertEqual([r['stage'] for r in result['attempts']],['peer_conflict','accepted'])
        self.assertEqual(result['pending'],[])
        self.assertEqual(result['human_turn_forwards'],1)
        self.assertIn('S',accepted[0]['search_state']['turn_scores'])

