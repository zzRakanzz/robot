from itertools import combinations,product
from pathlib import Path
from unittest.mock import patch
import random
import sys
import unittest
import glueplan

backend=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(backend),*sys.path]):
    from temporal_reservation_policy import simultaneous_process_group
    from temporal_reservation_policy import schedule_launches,TemporalProposalRanker,reserve_approaches


class LaunchTests(unittest.TestCase):
    def test_parallel_modes_match_exhaustive_with_shared_tasks(self):
        rng=random.Random(183)
        for n in range(2,6):
            robots=list(range(n))
            for _ in range(12):
                groups=[[(r,i) for i in range(4)] for r in robots]
                pool={k:(k[0],rng.randrange(7),rng.randint(1,15)) for group in groups for k in group}
                blocked={frozenset(p) for p in combinations(pool,2) if rng.random()<.2}
                def ok(i,j):return frozenset((i,j)) not in blocked
                expected=max((min(pool[k][2] for k in choice) for choice in product(*groups)
                    if len({pool[k][1] for k in choice})==n and all(ok(i,j) for i,j in combinations(choice,2))),default=0)
                result=simultaneous_process_group(pool,robots=robots,compatible=ok)
                self.assertEqual(result['overlap_s'] if result else 0,expected)
                if result:
                    self.assertEqual(set(result['modes']),set(robots))
                    self.assertEqual(len({pool[k][1] for k in result['modes'].values()}),n)

    def test_parallel_missing_arm_and_conflict(self):
        pool={0:('a','x',5),1:('b','y',3)}
        self.assertIsNone(simultaneous_process_group(pool,robots='abc',compatible=lambda *_:True))
        self.assertIsNone(simultaneous_process_group(pool,robots='ab',compatible=lambda *_:False))

    def test_station_midpoint_and_idle(self):
        from types import SimpleNamespace as NS
        import numpy as np
        def gap(x,y):
            return NS(distance_m=0. if abs(x-.5)<.02 and abs(y-.5)<.02 else .05)
        src=NS(station=NS(scenario=NS(profile=NS(robot_ids=['a','b','idle']))),
               geometry=NS(cap_m=.05,pose=lambda arm,x:x[1],pair_clearance=gap),
               arm=lambda r,t:NS(axis_bounds=np.array([[-1.,1.]]*7)))
        paths={r:dict(q7=[[0.]*7,[0.,float(r!='idle')]+[0.]*5],time_s=[0.,.25],tool_symbol='T')
               for r in ('a','b','idle')}
        def trial():
            return reserve_approaches(src,paths,step_s=.25,deadline_s=1.,clearance_m=.007,learned=False)
        report=trial()
        self.assertEqual(report['arrival_s'],.5)
        self.assertEqual(len(report['pair_evidence']),3)
        self.assertTrue(all(v['lower_bound_m']>=.007 for v in report['pair_evidence']))
        self.assertGreater(report['reused_samples'],0)
        src.geometry.pair_clearance=lambda x,y:NS(distance_m=0.)
        self.assertEqual(trial()['status'],'no_schedule_in_grid')
        src.geometry.pair_clearance=gap
        paths['a']['glue_on']=[False,True]
        with self.assertRaises(ValueError):trial()
        paths['a']['glue_on']=[False]*2
        paths.pop('idle')
        with self.assertRaises(ValueError):trial()

    def test_network_history_includes_delayed_hold_and_motion(self):
        snapshots=[]
        def predict(history,describe,**kwargs):
            snapshots.append(history)
            return dict(collision_risk_score=0.)
        m=TemporalProposalRanker(backend/'neural_temporal/temporal_ranker.npz',None,None)
        m.model.predict=predict
        m._normalizer=lambda a,b:{}
        paths={k:dict(time_s=[0.,1.],q7=[[0.]*7,[1.]*7],tool_symbol='outlet')for k in 'ab'}
        report=TemporalProposalRanker.schedule_approaches(m,paths,step_s=.25,deadline_s=2.,
            screen=lambda a,b,d:.9 if d==0 else None,verify=lambda *args:None)
        self.assertEqual(report['arrival_s'],1.25)
        self.assertEqual(m.windows,len(snapshots))
        self.assertEqual(len(snapshots),2)
        self.assertEqual(len(snapshots[0]),8)
        self.assertTrue(any(h[0]['state_b']['phase']=='hold'for h in snapshots))
        self.assertEqual(sorted(round(h[-1]['state_b']['q7'][0],3)for h in snapshots),[.35,.85])
        self.assertTrue(all(not row['state_a']['glue_on'] for h in snapshots for row in h))

    def test_compare_with_enumeration(self):
        rng=random.Random(104)
        for n in range(1,6):
            for _ in range(10):
                lengths={i:rng.randint(1,4) for i in range(n)}
                banned={(i,j,t) for i,j in combinations(lengths,2) for t in range(-4,5) if rng.random()<.35}
                best=min((max(t+lengths[i] for i,t in enumerate(x))
                    for x in product(*(range(6-d) for d in lengths.values()))
                    if not any((i,j,x[j]-x[i]) in banned for i,j in combinations(lengths,2))),default=None)
                def check(i,j,d):return -1. if (i,j,d) in banned else None
                result=schedule_launches(lengths,step_s=1.,deadline_s=5.,screen=lambda *k:None,
                    verify=check,risk=lambda *args:rng.random())
                self.assertEqual(result.get('arrival_s'),best)
                self.assertFalse(result['accepted'])
                if best is not None:
                    x=result['starts']
                    self.assertTrue(all((i,j,x[j]-x[i]) not in banned for i,j in combinations(lengths,2)))

    def test_duplicate_delay_branches_skip_network_inference(self):
        forecasts=[];checks=[]
        result=schedule_launches({'a':1.,'b':1.},step_s=1.,deadline_s=8.,
            screen=lambda a,b,d:0. if abs(d)<2 else None,
            verify=lambda a,b,d:checks.append(d),
            risk=lambda a,b,d,w:forecasts.append(d) or 1.)
        self.assertEqual(result['arrival_s'],3.)
        self.assertEqual(result['forecasts'],4)
        self.assertEqual(sorted(forecasts),[-2.,-1.,1.,2.])
        self.assertEqual(checks,[2.])

    def test_risk_guides_only_ties(self):
        def trial(sign):
            return schedule_launches({'left':1.,'right':1.},step_s=.25,deadline_s=2.,
                screen=lambda a,b,d:0. if d==0 else None,verify=lambda *x:None,
                risk=lambda a,b,d,w:sign*d)
        self.assertEqual(trial(1)['starts'],{'left':.25,'right':0.})
        self.assertEqual(trial(-1)['starts'],{'left':0.,'right':.25})

    def test_exhaustion(self):
        def trial(n):
            return schedule_launches({'left':1.,'right':1.},step_s=.5,deadline_s=2.,
                screen=lambda *x:0.,verify=lambda *x:self.fail(),max_states=n)
        self.assertEqual(trial(1)['status'],'budget_pending')
        self.assertEqual(trial(100)['status'],'no_schedule_in_grid')
        self.assertNotIn('starts',trial(100))

    def test_dense_failure_excludes_only_this_offset(self):
        calls=[]
        def check(a,b,delta):
            calls.append((a,b,delta))
            return 0. if abs(delta)<1 else None
        result=schedule_launches({'a':2.,'b':1.,'c':3.},step_s=.5,deadline_s=6.,
            screen=lambda *x:None,verify=check)
        self.assertEqual(result['arrival_s'],3.)
        self.assertEqual(len(calls),len(set(calls)))
