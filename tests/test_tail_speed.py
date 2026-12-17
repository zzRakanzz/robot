"""Fixed geometry can be reused only on the same directed SDK sampling grid."""
import sys
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import unittest

import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class Slide:
    joint_count = 6
    rail_sign = 1.
    rail_bounds = (-.8, .8)
    limits_rad = np.tile([-np.pi,np.pi],(6,1))
    virtual_extension_m = .05
    base_zero = mount = np.eye(4)
    pivots = np.zeros((6,3))
    axes = np.tile([0.,0.,1.],(6,1))
    physical_tip = np.array([0.,0.,.4])
    spray_axis = np.array([0.,0.,1.])
    def transforms(self,q):
        T=np.eye(4)
        T[0,3]=q[0]
        return [T]*7
    def process_point(self,q):
        return np.array([q[0],0.,.45]),self.spray_axis,self.physical_tip

def air(x,times,tools=None):
    return dict(q7=[[v]+[0.]*6 for v in x],time_s=times,
                tool_symbols=tools or ['a']*len(x),glue_on=[False]*len(x))

class SpeedTest(unittest.TestCase):
    def run_speed(self,path,limit=5.,deadline=float('inf')):
        with patch.object(sys,'path',[str(B), *sys.path]):
            from sdk_tail_shortcuts import compress_air_time
            return compress_air_time('front',path,{'a':'arm1','b':'arm1'},lambda *_:Slide(),
                [.35]+[2.]*6,1.,deadline,max_gain_s=limit)

    def test_same_directional_samples_and_speed_limits(self):
        p=air([0.,.3,.1],[0.,1.6,2.8])
        old=deepcopy(p)
        new,proof=self.run_speed(p)
        self.assertEqual(old,p)
        self.assertEqual(p['q7'],new['q7'])
        self.assertFalse(new['joint_verified'])
        self.assertGreater(proof['saved_s'],1.)
        self.assertEqual(proof['before_edges_sha256'],proof['after_edges_sha256'])
        self.assertTrue(all(v['maximum_axis_speed_ratio']<=1 and v['max_speed_upper_m_s']<=1. for v in proof['changes']))
        self.assertEqual([0,1,2],new['source_node_indices'])

    def test_limited_by_idle_slack_and_grid(self):
        p=air([0.,.3],[0.,1.60])
        _,proof=self.run_speed(p,.1)
        self.assertAlmostEqual(.1,proof['saved_s'])
        q=air([0.,.02],[0.,1.499])
        new,proof=self.run_speed(q)
        self.assertGreater(new['time_s'][-1],1.475)
        self.assertEqual(proof['intervals'],60)

    def test_valve_nozzle_and_hold(self):
        p=air([0.,.3,.3,.3],[0.,1.6,1.9,2.2],['a','a','b','b'])
        new,proof=self.run_speed(p)
        self.assertEqual(len(proof['changes']),1)
        event=new['nozzle_selection_events'][0]
        self.assertFalse(event['gun_on'])
        self.assertEqual(event['time_s'],new['time_s'][2])
        self.assertAlmostEqual(new['time_s'][3]-new['time_s'][1],.6)
        p['glue_on'][1]=True
        with self.assertRaises(ValueError):
            self.run_speed(p)

    def test_no_certificate_no_retiming(self):
        self.assertIsNone(self.run_speed(air([0.,.3],[0.,1.6]),deadline=0))
        self.assertIsNone(self.run_speed(air([0.,1.1],[0.,4.])))
        self.assertIsNone(self.run_speed(air([0.,.3],[0.,1.6]),limit=0))

    def test_coupled_returns_preserve_all_process_commands(self):
        from types import SimpleNamespace
        with patch.object(sys,'path',[str(B), *sys.path]):
            from sdk_tail_shortcuts import terminal_candidates
            from sdk_tail_order import compile_tail
            from sdk_gate_exchange import paths_of
            def make_air(r,positions,times):
                return dict(air(positions,times),robot_id=r,tool_symbol='a',
                            proposal_id=r+str(positions[0]))
            arms=['near','far','third']
            source=dict(run_id='src',profile_id='p',assignment_id='alloc',robot_chains={},final_exits=[])
            master=dict(assignment_id='alloc',robot_chains={},robot_estimated_completion_s={},
                        robot_estimated_complete_cycle_s={})
            for r in arms:
                op=dict(task_id='task'+r,robot_id=r,mode_id=r,tool_symbol='a',static_component={},
                    process=air([.2,.3],[0.,1.]),incoming_air_path=make_air(r,[0.,.2],[0.,.6]))
                source['robot_chains'][r]=[op]
                master['robot_chains'][r]=[dict(op,seam_id=op['task_id'])]
                source['final_exits'].append(dict(robot_id=r,task_id=op['task_id'],
                    path=make_air(r,[.3,.15,0.],[0.,.85,1.7])))
            original=deepcopy(source)
            spans={'near':[(5.,6.)],'far':[(4.9,5.9)],'third':[(1.,2.)]}
            ends={'near':7.7,'far':7.6,'third':3.7}
            controls=dict(start_delays_s={'near':4.4,'far':4.3,'third':.4},air_node_waits_s={})
            with patch('sdk_slack_overlap._intervals',return_value=(arms,spans,ends)):
                opts=terminal_candidates(source,controls,'near',SimpleNamespace(groups={'a':'mount'}),
                    arm_for=lambda *_:Slide(),limits=[.35]+[2.]*6,air_speed=1.,deadline_s=float('inf'),
                    progress=lambda _:None,retime=True)
            trial,choice,_=opts[0]
            self.assertEqual('far',choice['concurrent_exit']['robot_id'])
            self.assertGreater(choice['saved_s'],.1)
            self.assertEqual(choice['prefix_end_s'],5.9)
            bound,assignments,paths=compile_tail(source,master,trial,{})
            self.assertEqual(source,original)
            self.assertEqual(len(assignments),3)
            for r in arms:
                self.assertEqual(source['robot_chains'][r][0]['process'],trial['robot_chains'][r][0]['process'])
                self.assertEqual(paths_of(source,r)[-1]['q7'],paths_of(trial,r)[-1]['q7'])
            with self.assertRaises(ValueError):
                compile_tail(source,master,dict(trial,concurrent_exit={}),{})
            broken=deepcopy(trial)
            paths_of(broken,'far')[-1]['q7'][1][0]+=.01
            with self.assertRaises(ValueError):
                compile_tail(source,master,broken,{})

