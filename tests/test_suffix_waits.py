from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from compose_current_execution import compose_execution
    from sdk_exchange_search import _order_events
    from sdk_suffix_waits import prepare_suffix_waits, redistribute_suffix_waits


def air():
    return dict(q7=[[0.]*7,[0.]*7], time_s=[0.,1.], tool_symbol='tool', glue_on=[False,False])


def arm(name):
    return [dict(task_id=name+str(i), tool_symbol='tool', mode_id='mode:'+name+str(i),
                 process=dict(time_s=[0.,1.], q7=[[0.]*7,[0.]*7]), incoming_air_path=air())
            for i in range(3)]


class SuffixWaitTest(unittest.TestCase):
    def setUp(self):
        self.robots = ['long-arm', 'aux', 'idle-1', 'idle-2', 'idle-3']
        self.profile = SimpleNamespace(profile_id='scene', initial_q7=lambda r:[0.]*7,
            to_dict=lambda:dict(robots={r:dict(source_initial_tool_symbol='tool') for r in self.robots}))
        self.components = dict(run_id='parent', robot_chains={
            r:(arm(r) if i<2 else []) for i,r in enumerate(self.robots)},
            final_exits=[dict(robot_id=r,path=air()) for r in self.robots[:2]])
        self.controls = dict(start_delays_s={'long-arm':5.},air_node_waits_s={'aux':{
            'air:aux:aux0':{'1':.25}, 'air:aux:aux1':{'0':3.}, 'exit:aux':{'1':.5}}})
        events,self.spans,self.ends = self.simulate(self.controls)
        self.execution = dict(self.controls,common_clock=dict(original_events=events))
        self.target = [(2.25,3.25),(4.25,5.25),(6.25,7.25)]

    def simulate(self,controls):
        raw = compose_execution(self.components,[],self.profile,events_only=True,**controls)
        spans,ends,_,_ = _order_events(raw)
        return raw['original_events'],spans,ends

    def test_donor_before_last_task_and_existing_target(self):
        saved = deepcopy(self.execution)
        controls,spans = redistribute_suffix_waits(
            self.execution,self.spans,self.ends,'long-arm',self.target)
        self.assertEqual(self.execution,saved)
        self.assertEqual(controls['start_delays_s'],self.controls['start_delays_s'])
        self.assertEqual(controls['air_node_waits_s']['aux'],{
            'air:aux:aux0':{'1':1.25}, 'exit:aux':{'1':.5}})
        _,actual,ends = self.simulate(controls)
        self.assertEqual(spans['long-arm'],self.target)
        self.assertEqual(actual['aux'],spans['aux'])
        self.assertEqual(actual['aux'],self.target)
        self.assertAlmostEqual(ends['aux'],self.ends['aux']-2.)
        self.assertEqual(spans['idle-3'],[])

    def test_candidates_never_leak_into_each_other(self):
        f = prepare_suffix_waits(self.execution,self.spans,self.ends,'long-arm')
        original = deepcopy(self.controls)
        first,spans = f(self.target)
        first['air_node_waits_s']['aux'].clear()
        spans['long-arm'].clear()
        second,new = f(self.spans['aux'])
        self.assertEqual(original,second)
        self.assertEqual(new['long-arm'],self.spans['aux'])
        self.assertEqual(original,self.controls)

    def test_stale_reference_inputs_are_rejected(self):
        for key in ('start_delays_s','air_node_waits_s'):
            broken = deepcopy(self.execution)
            broken[key] = {}
            with self.assertRaises(ValueError):
                prepare_suffix_waits(broken,self.spans,self.ends,'long-arm')
        changed = deepcopy(self.spans)
        changed['aux'][0] = (1.5,2.5)
        with self.assertRaises(ValueError):
            prepare_suffix_waits(self.execution,changed,self.ends,'long-arm')
        stale = dict(self.ends,aux=900.)
        with self.assertRaises(ValueError):
            prepare_suffix_waits(self.execution,self.spans,stale,'long-arm')

    def test_no_available_wait_and_nonuniform_budget(self):
        controls = deepcopy(self.controls)
        controls['air_node_waits_s'] = {}
        events,spans,ends = self.simulate(controls)
        execution = dict(controls,common_clock=dict(original_events=events))
        out,adjusted = redistribute_suffix_waits(execution,spans,ends,'long-arm',self.target)
        self.assertEqual(out,controls)
        self.assertEqual(adjusted['long-arm'],self.target)
        self.assertEqual(adjusted['aux'],spans['aux'])
        out,adjusted = redistribute_suffix_waits(self.execution,self.spans,self.ends,
                                                 'long-arm',self.target,step_s=.7)
        _,real,new_ends = self.simulate(out)
        self.assertLessEqual(new_ends['aux'],self.ends['aux'])
        for actual,predicted in zip(real['aux'],adjusted['aux']):
            for a,b in zip(actual,predicted):
                self.assertAlmostEqual(a,b)
