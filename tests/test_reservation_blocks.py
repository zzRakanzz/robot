import unittest
from unittest.mock import patch
import numpy as np
from glueplan.reservation_blocks import align_reservations, _gains


def path(r,phases):
    t=[0.]
    q=[[0.]*7]
    events=[]
    for name,d in phases:
        events.append(dict(start=t[-1],end=t[-1]+d,phase=name,tool='a',
                           task=r if name=='glue' else None))
        t.append(t[-1]+d)
        q.append([q[-1][0]+float(name!='wait')]+[0.]*6)
    return dict(q7=q,time_s=t,events=events)


def fleet():
    return dict(paths={'one':path('a',[('wait',1.),('glue',1.),('wait',2.),('air',1.)]),
                       'two':path('b',[('air',2.),('glue',1.),('air',2.)])},
                pending=[],report={'passed':True})


def run(data,metric=lambda a,b:.1):
    return align_reservations(data,lambda r,q:q[0],metric,limit=8)


class IntervalAlignment(unittest.TestCase):
    def test_piecewise_overlap_matches_direct_sum(self):
        rng=np.random.default_rng(7)
        for _ in range(70):
            a=np.sort(rng.random(12)*10).reshape(-1,2)
            b=np.sort(rng.random(6)*10).reshape(-1,2)
            def total(x):
                return sum(max(0.,min(t+x,v)-max(s+x,u)) for s,t in a for u,v in b)
            for x,g in _gains(a,b,-3.,2.,(-.72,.56)):
                self.assertAlmostEqual(g,total(x)-total(0.))

    def test_reallocate_waits_and_keep_terminal(self):
        data=fleet()
        after=run(data)
        self.assertEqual(after['paths']['one']['time_s'],[0.,2.,3.,4.,5.])
        self.assertEqual(after['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(data['paths']['one']['time_s'],[0.,1.,2.,4.,5.])
        self.assertEqual(after['paths']['one']['q7'],data['paths']['one']['q7'])
        self.assertEqual(len(after['report']['checks']),1)

    def test_delayed_peer_is_checked(self):
        data=fleet()
        self.assertIs(run(data,lambda a,b:0.),data)

    def test_unverified_or_unassigned_never_changes(self):
        data=fleet()
        data['pending']=['additional']
        self.assertIs(run(data),data)
        data['pending']=[]
        data['report']['passed']=False
        self.assertIs(run(data),data)

    def test_stationary_only(self):
        data=fleet()
        data['paths']['one']['q7'][1][0]=.1
        with self.assertRaisesRegex(ValueError,'motion'):
            run(data)

    def test_full_pair_failure_retains_previous_result(self):
        data=fleet()
        with patch('glueplan.reservation_blocks.check_peers',return_value={'passed':False}):
            self.assertIs(run(data),data)

    def test_critical_tail_release_with_three_arms(self):
        data=fleet()
        data['paths']['third']=path('c',[('air',2.),('glue',1.),('wait',2.),('exit',2.)])
        after=run(data)
        self.assertEqual(len(after['report']['checks']),3)
        self.assertAlmostEqual(after['report']['makespan_s'],5.001)
        self.assertAlmostEqual(after['execution_metrics']['simultaneous_all_s'],1.)


class SharedStarts(unittest.TestCase):
    def solve(self,paths,metric=lambda a,b:.04,limit=32):
        from glueplan.reservation_blocks import advance_shared_wait
        return advance_shared_wait(dict(paths=paths,pending=[],report=dict(passed=True)),
                                   lambda r,q:q[0],metric,limit=limit)

    def test_joint_shift_of_tied_arms_only(self):
        paths={r:path(r,[('wait',2.),('glue',1.),('air',3.)]) for r in ('x','y')}
        paths['z']=path('z',[('air',1.),('glue',1.),('exit',1.)])
        result=self.solve(paths)
        self.assertEqual(result['shared_release']['arms'],('x','y'))
        self.assertAlmostEqual(result['report']['makespan_s'],4.005)
        self.assertAlmostEqual(result['execution_metrics']['simultaneous_all_s'],.005)
        self.assertEqual(result['paths']['z'],paths['z'])

    def test_common_shift_keeps_interior_events_intact(self):
        poses={r:path(r,[('wait',w),('glue',2.),('air',1.)])
               for r,w in zip('abcd',[.5,1.,.6,.5])}
        a=self.solve(poses,limit=1)
        self.assertEqual(len(a['report']['checks']),6)
        self.assertAlmostEqual(a['report']['makespan_s'],3.505)
        self.assertEqual(a['shared_release']['trials'],1)
        for r,v in a['paths'].items():
            self.assertEqual(poses[r]['q7'],v['q7'])
            np.testing.assert_allclose(np.diff(v['time_s'][1:]),[2.,1.])
        self.assertEqual(poses['b']['time_s'][1],1.)

    def test_task_wait_is_not_free(self):
        data={r:path(r,[('wait',3.),('glue',1.)]) for r in ('x','y')}
        data['x']['events'][0]['task']='mandatory'
        self.assertIs(self.solve(data)['paths'],data)

    def test_keep_schedule_on_dense_contact(self):
        data={r:path(r,[('wait',2.),('glue',1.)]) for r in ('x','y')}
        def blocked(a,b):
            return 0. if .123<a<.133 else .04
        self.assertIs(self.solve(data,blocked)['paths'],data)

    def test_conflict_memory_rechecks_both_local_times(self):
        from glueplan.reservation_blocks import _conflict_repeats
        paths={r:path(r,[('wait',1.),('glue',1.)]) for r in ('x','y')}
        m=dict(arms=('x',),offset=-.2)
        history=[('x','y',1.7,1.1)]
        hit=lambda a,b:0. if abs(a-.3)<1.e-7 and abs(b-.1)<1.e-7 else .04
        self.assertTrue(_conflict_repeats(paths,m,history,lambda r,q:q[0],hit))
        self.assertFalse(_conflict_repeats(paths,{**m,'offset':-.1},history,lambda r,q:q[0],hit))

    def test_disable_and_incomplete(self):
        from glueplan.reservation_blocks import advance_shared_wait
        f=fleet()
        self.assertIs(self.solve(f['paths'],limit=0)['paths'],f['paths'])
        f['pending']=['bead']
        self.assertIs(advance_shared_wait(f,None,None,limit=4),f)
