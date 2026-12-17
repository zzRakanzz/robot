"""Exact reservation timing, model ranking and proposal-only semantics."""
from copy import deepcopy
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan
B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    import sdk_reservation_windows as windows
    import sdk_group_runtime as run
    from sdk_exchange_search import _concurrency


def hold(r, begin, end, index):
    key='air_wait:air:'+r+':job:'+str(index)
    return [dict(owner_id=key, time_s=t, event_code=e, glue_on=False)
            for t,e in [(begin,'WAIT_START'),(end,'WAIT_END')]]


class WindowsTest(unittest.TestCase):
    def test_risk_sensitivity_preserves_known_overlap(self):
        self.assertEqual(windows._risk_range([.3]),(.3,.3))
        self.assertEqual(windows._risk_range([0.,.25,.5]),(.125,.375))
        # An outlying prediction can change only the order of indistinguishable
        # candidates. The clearly risky proposal stays behind both.
        rows=[((10.,-1.),.62,.95,'high'),((10.,-1.),.10,.23,'more_overlap'),
              ((10.,-1.),.08,.14,'lower_mean'),((11.,-2.),0.,0.,'slower')]
        self.assertEqual(windows._stable_order(rows),['more_overlap','lower_mean','high','slower'])

    def test_overlapping_intervals_do_not_reverse_a_strict_preference(self):
        rows=[(1,.4,.7,'high'),(1,.1,.6,'ambiguous'),(1,.1,.2,'low')]
        self.assertEqual(windows._stable_order(rows),['ambiguous','low','high'])

    def test_four_arm_overlap_can_replace_pair_time_but_never_override_conflict(self):
        spans={r:[(0.,1.)] for r in 'abcd'}
        events=(spans,dict.fromkeys(spans,1.),lambda r,t:dict(q7=[0.]*7),{})
        answer={'status':'clear'}
        def oracle(a,x,b,y):
            return answer
        oracle.results={}
        with patch.object(run,'compose_execution',return_value={}), patch.object(run,'_order_events',return_value=events):
            args=({},None,{}, {2:2.,3:0.,4:0.},oracle)
            def screen(prefer):
                return run.delay_screen(*args,deadline_s=float('inf'),prefer_all=prefer)['status']
            self.assertEqual(screen(False),'objective_or_precedence')
            self.assertEqual(screen(True),'screen_clear')
            answer.update(status='blocked',lower_bound_m=.002)
            self.assertEqual(screen(True),'conflict')

    def test_event_sweep_against_full_recount(self):
        rng=Random(226)
        count=0
        for size in range(2,9):
            for _ in range(20):
                spans={}
                for r in range(size):
                    ts=sorted(rng.sample(range(1,550),2*rng.randint(0,6)))
                    spans[r]=[(a/35,b/35)for a,b in zip(ts[::2],ts[1::2])]
                moving=rng.sample(range(size),rng.randint(1,size-1))
                lo=rng.uniform(-4,.5)
                hi=lo+rng.uniform(0,7)
                for shift,values in windows.offsets(spans,moving,lo,hi):
                    exact=_concurrency(spans,dict.fromkeys(moving,shift))
                    for k,value in zip(range(size,1,-1),values):
                        self.assertAlmostEqual(exact[k],value,places=8)
                    count+=1
        self.assertGreater(count,5000)

    def test_constraint_can_cut_through_an_interval(self):
        endpoints=list(windows._intersections([(2.,(1.,4.)),(6.,(5.,0.))],(2.,2.)))
        self.assertEqual(endpoints,[(3.,(2.,3.)),(4.,(3.,2.))])

    def test_delay_between_existing_stops_does_not_extend_finish(self):
        spans={'rear':[(2.,3.)],'port':[(3.,4.)],'other':[(3.,4.)]}
        nodes={'rear':hold('rear',0.,1.,1)+hold('rear',4.,6.,2),'port':[],'other':[]}
        starts=dict.fromkeys(spans,0.)
        waits={'rear':{'air:rear:job':{'1':1.,'2':2.}}}
        source=deepcopy(waits)
        regions={'one':('port','other'),'two':('rear',)}
        with patch.object(windows,'rail_region_groups',return_value=(regions,{})):
            result=windows.reservation_windows(None,nodes,spans,dict.fromkeys(spans,7.),starts,waits)
        best=result[0]
        self.assertEqual(best['controls']['air_node_waits_s']['rear']['air:rear:job'],{'1':2.,'2':1.})
        self.assertEqual(best['predicted_Cmax_s'],7.)
        self.assertEqual(best['predicted_all_robot_s'],1.)
        self.assertEqual(waits,source)
        self.assertNotIn('joint_verified',best)

    def test_group_shifts_do_not_extend_the_allocated_rail_domain(self):
        spans={'a':[(3.,4.)],'b':[(3.,4.)],'c':[(4.,5.)],'d':[(4.,5.)]}
        nodes={k:[] for k in spans}
        ends=dict(a=6.,b=6.,c=7.,d=7.)
        profile=SimpleNamespace(to_dict=lambda:dict(
            robots={r:dict(rail_region=g,vehicle_side=s,center_world_X_bounds_m=[0.,L],shared_rail_id=r)
                    for r,g,s,L in [('a','blue','left',2.),('b','blue','right',1.7),
                                    ('c','red','left',3.),('d','red','right',3.6)]},
            rails={r:dict(world_X_interval_m=[0.,L])for r,L in zip('abcd',[2.,1.7,3.,3.6])}))
        best=windows.reservation_windows(profile,nodes,spans,ends,dict.fromkeys(spans,0.),{})[0]
        self.assertEqual(best['group'],('a','b'))
        self.assertEqual(best['controls']['start_delays_s'],dict(a=1.,b=1.,c=0.,d=0.))
        self.assertEqual(best['predicted_all_robot_s'],1.)

    def test_no_gun_on_cut_or_empty_moving_set(self):
        node=hold('r',1.,2.,0)[0]
        node['glue_on']=True
        with self.assertRaises(ValueError):
            windows._cuts({'r':[node]},{},{},('r',))
        with self.assertRaises(ValueError):
            list(windows.offsets({'a':[],'b':[]},[],0.,1.))

    def test_neural_order_only_breaks_tied_objectives(self):
        def commands(*args, **kw):
            t=2.+kw['start_delays_s']['a']
            return dict(command_chains={r:dict(original_clock_nodes=[
                dict(time_s=t,event_code='DISPENSE_START'),
                dict(time_s=t+1.,event_code='DISPENSE_END')])for r in ('a','b')})
        ranker=SimpleNamespace(model=SimpleNamespace(model_sha256='test',forecast_horizon_s=.3),
            proposals=0,windows=0,ranking_wall_s=0.,trace=[],disabled_reason=None,
            _forecast_pair=lambda nodes,times,a,b,at:1./times['a'][0])
        def choice(t,end):
            return dict(group=('a',),from_s=0.,until_s=None,offset_s=t,
                        predicted_Cmax_s=end,predicted_all_robot_s=1.,
                        controls=dict(start_delays_s={'a':t}))
        options=[choice(0.,9.),choice(.1,9.),choice(.2,10.)]
        with patch.object(windows,'compose_execution',side_effect=commands):
            ranked=windows.rank_windows(options,{},None,ranker)
        self.assertEqual([v['offset_s']for v in ranked],[.1,0.,.2])
        self.assertEqual(ranker.proposals,3)
        self.assertFalse(any(v['temporal_neural_ranking']['physical_acceptance_claimed']for v in ranked))

