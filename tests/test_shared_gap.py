"""Joint gun-off compression across an input-defined roster."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_joint_intervals import shared_gaps,shared_gap_candidates
    from sdk_exchange_search import _concurrency


class CommonAdvanceTests(unittest.TestCase):
    def test_occluded_and_touching_intervals_are_not_gaps(self):
        spans={'one':[(1.,5.),(7.,9.)],'two':[(1.5,3.),(4.,6.),(6.,8.)]}
        self.assertEqual(shared_gaps(spans,{'one':15.,'two':10.},'one'),[])

    def test_returning_arm_caps_gain_even_when_gun_off(self):
        spans={'a':[(1.,2.),(10.,14.)],'b':[(1.,3.),(13.,14.)],'c':[(3.,4.)]}
        self.assertEqual(shared_gaps(spans,dict(a=20.,b=17.,c=19.),'a'),
            [(1.,4.,10.,dict(a=1,b=1))])
        self.assertFalse(shared_gaps(spans,dict(a=20.,b=17.,c=20.),'a'))

    def test_skip_future_arm_without_a_prior_transfer(self):
        self.assertFalse(shared_gaps({'a':[(1.,3.),(7.,9.)],'b':[(9.,12.)]},
                                    dict(a=20.,b=15.),'a'))

    def fixture(self,n):
        arms=[f'unit_{j}' for j in range(n)]
        spans={r:[(1.,2.),(8.+.25*i,10.+.25*i)] for i,r in enumerate(arms)}
        ends={r:25.-i for i,r in enumerate(arms)}
        paths={r:[dict(task_id=r+str(i), incoming_air_path=dict(time_s=[0.,5.],glue_on=[False]*2)) for i in range(2)] for r in arms}
        data=dict(run_id='run',assignment_id='alloc',robot_chains=paths,final_exits=[])
        timing=dict(start_delays_s={},air_node_waits_s={})
        return arms,spans,ends,data,timing

    def candidates(self,fixture,deadline=float('inf')):
        arms,spans,ends,data,timing=fixture
        def qualify(r,path,*args,max_gain_s):
            saved=min(max_gain_s,1.25 if r==arms[-1] else 3.)
            return dict(path,time_s=[0.,5.-saved]),dict(robot_id=r,saved_s=saved)
        with patch('sdk_joint_intervals._intervals',return_value=(arms,spans,ends)), \
             patch('sdk_joint_intervals.compress_air_time',side_effect=qualify):
            return list(shared_gap_candidates(data,timing,arms[0],SimpleNamespace(groups={}),
                arm_for=None,limits=None,air_speed=1.,deadline_s=deadline,progress=lambda _:None))

    def test_recompute_lead_for_slower_peer_and_retry_at_common_offsets(self):
        for n in [2,3,4,5]:
            fix=self.fixture(n)
            arms,spans,ends,data,timing=fix
            original=deepcopy(data)
            got=self.candidates(fix)
            self.assertEqual([ch['saved_s'] for _,ch,_ in got],[1.25,.625,.3125])
            for trial,choice,ctl in got:
                self.assertFalse(trial['accepted'] or trial['joint_verified'])
                self.assertEqual(set(choice['interval_selection']),set(arms))
                self.assertEqual(ctl,timing)
                revised={}
                for r in arms:
                    speedup=5.-trial['robot_chains'][r][1]['incoming_air_path']['time_s'][-1]
                    self.assertEqual(speedup,choice['saved_s'])
                    revised[r]=[spans[r][0],tuple(t-speedup for t in spans[r][1])]
                self.assertEqual(_concurrency(spans,{}),_concurrency(revised,{}))
            self.assertEqual(data,original)

    def test_open_segment_and_expired_budget_never_produce_a_move(self):
        fix=self.fixture(4)
        self.assertEqual(self.candidates(fix,-1.),[])
        fix[3]['robot_chains']['unit_2'][1]['incoming_air_path']['glue_on'][0]=True
        self.assertEqual(self.candidates(fix),[])

    def test_combine_speed_and_explicit_holds_without_mutating_parent(self):
        fix=self.fixture(3)
        arms,_,_,_,timing=fix
        r=arms[-1]
        owner='air:'+r+':'+r+'1'
        timing['air_node_waits_s'][r]={owner:{'0':.5,'1':1.},'other':{'0':9.}}
        original=deepcopy(timing)
        got=self.candidates(fix)
        trial,proposal,child=got[0]
        self.assertAlmostEqual(proposal['saved_s'],2.75)
        self.assertEqual(proposal['released_holds'][r]['saved_s'],1.5)
        self.assertEqual(child['air_node_waits_s'][r],{'other':{'0':9.}})
        self.assertEqual(timing,original)
        self.assertTrue(any(not c['released_holds'] and s==timing for _,c,s in got))
        for trial,choice,ctl in got:
            for robot in arms:
                dt=5.-trial['robot_chains'][robot][1]['incoming_air_path']['time_s'][-1]
                dt+=choice['released_holds'].get(robot,{}).get('saved_s',0.)
                self.assertAlmostEqual(dt,choice['saved_s'])

    def test_wait_only_preserves_nodes_and_caps_start_shift(self):
        fix=self.fixture(2)
        for r in fix[0]:
            fix[-1]['air_node_waits_s'][r]={'air:'+r+':'+r+'1':{'0':7.}}
        trial,choice,ctl=self.candidates(fix)[0]
        self.assertEqual(choice['saved_s'],6.)
        self.assertEqual(choice['air_shortcuts'],[])
        self.assertEqual(trial['robot_chains'],fix[3]['robot_chains'])
        for r in fix[0]:
            self.assertEqual(ctl['air_node_waits_s'][r]['air:'+r+':'+r+'1'],{'0':1.})

    def test_single_remaining_arm_has_no_group(self):
        self.assertFalse(self.candidates(self.fixture(1)))

    def test_shorter_window_offers_larger_joint_advance(self):
        arms,_,_,data,timing=self.fixture(2)
        spans={r:[(1.,2.),(12.,13.),(17.,18.)] for r in arms}
        ends=dict(zip(arms,[22.,21.]))
        for r,ops in data['robot_chains'].items():
            ops[1]['incoming_air_path']['cap']=.8 if r==arms[1] else 4.
            ops.append(dict(task_id=r+'2',incoming_air_path=dict(time_s=[0.,4.],glue_on=[False]*2,cap=2.)))
        def qualify(r,path,*args,max_gain_s):
            gain=min(path['cap'],max_gain_s)
            return dict(path,time_s=[0.,path['time_s'][-1]-gain]),dict(robot_id=r,saved_s=gain)
        with patch('sdk_joint_intervals._intervals',return_value=(arms,spans,ends)), \
             patch('sdk_joint_intervals.compress_air_time',side_effect=qualify):
            result=list(shared_gap_candidates(data,timing,arms[0],SimpleNamespace(groups={}),
                arm_for=None,limits=None,air_speed=1.,deadline_s=float('inf'),progress=lambda _:None))
        self.assertEqual([v['saved_s'] for _,v,_ in result],[2.,1.,.8,.5,.4,.2])
        self.assertEqual(result[0][1]['shared_gap_s'],[13.,17.])
        for proposal,choice,_ in result:
            self.assertTrue(all(action['saved_s']==choice['saved_s'] for action in choice['air_shortcuts']))
            self.assertFalse(proposal['joint_verified'])

    def test_window_without_any_certified_advance_terminates(self):
        arms,spans,ends,data,timing=self.fixture(3)
        with patch('sdk_joint_intervals._intervals',return_value=(arms,spans,ends)), \
             patch('sdk_joint_intervals.compress_air_time',return_value=None):
            self.assertEqual(list(shared_gap_candidates(data,timing,arms[0],SimpleNamespace(groups={}),
                arm_for=None,limits=None,air_speed=1.,deadline_s=float('inf'),progress=lambda _:None)),[])

