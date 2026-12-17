import unittest
from glueplan.fleet_launch import reserve_chains


def arm(q):
    return dict(time_s=[0.,1.,2.],q7=[[v]for v in q],events=[
        dict(phase='air',start=0.,end=2.,task='x',tool='a')])


class Launch(unittest.TestCase):
    def setUp(self):
        self.inputs=dict(paths={'l':arm([-1,0,-1]),'r':arm([1,0,1])},
                         pending_connections=['abc'],source_selections=[
                             dict(robot_id=r,time_s=.5)for r in ['l','r']])
    def reserve(self,**params):
        return reserve_chains(self.inputs,lambda r,q:q[0],
                              lambda x,y:abs(x-y),**params)
    def test_recheck_and_switch(self):
        x=self.reserve()
        self.assertTrue(x['peer_pass'])
        self.assertFalse(x['joint_verified'])
        self.assertEqual(x['report']['makespan_s'],2.5)
        self.assertEqual(sorted(y['time_s']for y in x['selections']),[.5,1.])
        self.assertEqual(self.inputs['source_selections'][0]['time_s'],.5)
    def test_screen_miss(self):
        self.inputs['pending_connections']=[]
        x=self.reserve(screen_s=3.)
        self.assertGreater(x['full_checks'],1)
        self.assertTrue(x['joint_verified'])
    def test_infeasible_park(self):
        self.inputs['paths']['r']=arm([0,0,0])
        x=self.reserve(max_trials=7)
        self.assertFalse(x['peer_pass'])
        # Five distinct offsets exhaust both stationary-peer bounds.
        self.assertEqual(x['trials'],5)
        self.assertEqual(x['excluded'],5)
    def test_old_witness_requires_current_geometry(self):
        self.inputs['paths']['r']=arm([1,1,1])
        result=self.reserve(prior_witnesses=[dict(pair=['l','r'],shift_s=0.,time_a_s=1.)])
        self.assertTrue(result['peer_pass'])
        self.assertEqual(result['excluded'],0)
        self.assertEqual(result['starts'],{'l':0.,'r':0.})

    def test_common_delay_does_not_consume_pair_search_budget(self):
        for r,q in (('l',-1.),('r',1.)):
            self.inputs['paths'][r].update(time_s=[0.,.25,1.75,2.],q7=[[q],[0.],[0.],[q]])
        events=[]
        result=self.reserve(step_s=.25,finish_limit_s=3.5,on_conflict=events.append)
        self.assertFalse(result['peer_pass'])
        self.assertEqual({e['shift_s'] for e in events},{i*.25 for i in range(-6,7)})
        self.assertEqual(result['trials'],13)
        opened=self.reserve(step_s=.25,max_trials=14)
        self.assertTrue(opened['peer_pass'])
        self.assertEqual(sorted(opened['starts'].values()),[0.,1.75])

    def test_shift_guide_cannot_exclude_a_clear_offset_or_approve_a_conflict(self):
        self.inputs['pending_connections']=[]
        for estimate in (0.,1.,float('nan'),None):
            calls=[]
            def guide(paths,pair,t):
                calls.append(t)
                return estimate
            result=self.reserve(shift_guide=guide)
            self.assertTrue(calls)
            self.assertTrue(result['joint_verified'])
            self.assertEqual(result['report']['makespan_s'],2.5)
            self.assertEqual(result['excluded'],1)

    def test_clear(self):
        self.inputs['paths']['r']=arm([1,1,1])
        self.assertEqual(self.reserve()['starts'],{'l':0.,'r':0.})

    def test_unequal_finish_times_do_not_require_a_forecast(self):
        self.inputs['paths']['r']['time_s'][-1]=3.
        self.inputs['paths']['r']['events'][0]['end']=3.
        out=self.reserve(forecast=lambda *args:self.fail('Strictly ordered launch candidates'))
        self.assertTrue(out['peer_pass'])
        self.assertEqual(out['starts'],{'l':.5,'r':0.})
        self.assertEqual(out['report']['makespan_s'],3.)

    def test_history_breaks_equal_cost_ties_but_does_not_certify(self):
        self.inputs['pending_connections']=[]
        calls=[]
        def risk(paths,pair,when):
            calls.append((pair,when))
            return .01 if paths['l']['events'][0]['phase']=='wait' else .99
        preferred=self.reserve(forecast=risk)
        self.assertEqual(calls,[(('l','r'),1.)]*2)
        self.assertEqual(preferred['starts'],{'l':.5,'r':0.})
        self.assertTrue(preferred['joint_verified'])
        self.assertGreater(preferred['report']['checks'][0]['count'],0)
        self.assertFalse(self.reserve(forecast=risk,finish_limit_s=2.)['peer_pass'])
        self.inputs['paths']['r']=arm([0,0,0])
        self.assertFalse(self.reserve(forecast=lambda *args:0.,max_trials=3)['peer_pass'])

class ReservationBounds(unittest.TestCase):
    @staticmethod
    def root(n):
        return tuple(tuple(0 if i==j else float('-inf') for j in range(n)) for i in range(n))

    def test_propagate_and_reject_positive_cycle(self):
        from glueplan.fleet_launch import _earliest, _separate
        root=self.root(4)
        first=_separate(root,1,2,3)
        second=_separate(first,2,3,-1)
        third=_separate(second,0,1,4)
        self.assertEqual(_earliest(first),(0,0,3,0))
        self.assertEqual(_earliest(third),(0,4,7,6))
        self.assertEqual(_separate(third,3,0,-6)[0][3],6)
        self.assertIsNone(_separate(third,3,0,-5))

    def test_closed_bounds_match_exhaustive_integer_clocks(self):
        from itertools import product
        from random import Random
        from glueplan.fleet_launch import _earliest, _separate
        rng=Random(27)
        for n in (2,3,4):
            starts=list(product(range(5),repeat=n))
            for _ in range(24):
                feasible=starts
                bounds=self.root(n)
                for _ in range(n*2):
                    i,j=rng.sample(range(n),2)
                    d=rng.randint(-3,3)
                    feasible=[x for x in feasible if x[j]>=x[i]+d]
                    bounds=_separate(bounds,i,j,d)
                    if bounds is None:
                        self.assertFalse(feasible)
                        break
                    minimum=_earliest(bounds)
                    if feasible:
                        self.assertEqual(minimum,tuple(map(min,zip(*feasible))))
                    else:
                        self.assertGreater(max(minimum),4)

    def test_four_arms_compete_for_one_time_window(self):
        inputs=dict(paths={str(i):arm([0,1,0]) for i in range(4)},
                    pending_connections=[],source_selections=[])
        def gap(a,b):
            return 0. if min(a,b)>.75 else 1.
        result=reserve_chains(inputs,lambda r,q:q[0],gap,step_s=.5,finish_limit_s=3.5)
        self.assertTrue(result['joint_verified'])
        self.assertEqual(sorted(result['starts'].values()),[0.,.5,1.,1.5])
        self.assertEqual(len(result['report']['checks']),6)
        self.assertFalse(reserve_chains(inputs,lambda r,q:q[0],gap,
                                       step_s=.5,finish_limit_s=3.)['peer_pass'])
