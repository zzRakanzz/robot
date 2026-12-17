from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import glueplan

BACKEND = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(BACKEND), *sys.path]):
    from compose_current_execution import compose_execution
    from sdk_hold_shift import hold_shifts


def wait(owner, index, begin, duration):
    return [dict(event_code=code, air_owner_id=owner, air_source_node_index=index,
                 glue_on=False, time_s=t)
            for code,t in [('WAIT_START',begin), ('WAIT_END',begin+duration)]]


class HoldShiftTest(unittest.TestCase):
    def setUp(self):
        self.waits = {'A':{'air:A:x':{'1':.1,'4':.15},'exit:A':{'0':.2}},
                      'B':{'air:B:z':{'2':.1},'exit:B':{'0':.1}},
                      'C':{'air:C:q':{'3':1.}}}
        self.nodes = {'A':[dict(event_code='WAIT_START',time_s=0.),
                           dict(event_code='WAIT_END',time_s=.25),
                           *wait('air:A:x',1,1.,.1), *wait('air:A:x',4,2.,.15), *wait('exit:A',0,3.,.2)],
                      'B':[*wait('air:B:z',2,.5,.1),*wait('exit:B',0,2.5,.1)]}

    def options(self,time,**options):
        return hold_shifts(self.nodes,self.waits,dict(robot_a='A',robot_b='B',time_s=time),
                           step_s=.05,radius_s=.2,**options)

    def test_two_arms_grid_order_conservation_and_input_isolation(self):
        original = deepcopy((self.nodes, self.waits))
        rows = self.options(1.5)
        self.assertEqual([r['delta_s'] for r in rows if r['robot_id']=='A'],[-.05,.05,-.1,.1,.15])
        self.assertEqual([r['delta_s'] for r in rows if r['robot_id']=='B'],[-.05,.05,-.1,.1])
        steps = [abs(r['delta_s']) for r in rows]
        self.assertEqual(steps,sorted(steps))
        for row in rows:
            result = row['air_node_waits_s']
            r = row['robot_id']
            for robot in self.waits:
                if robot != r:
                    self.assertEqual(result[robot], self.waits[robot])
            total = lambda w: sum(sum(v.values()) for v in w[r].values())
            self.assertAlmostEqual(total(result), total(self.waits))
            self.assertTrue(all(s>0. for v in result[r].values() for s in v.values()))
        rows[0]['air_node_waits_s']['C'].clear()
        self.assertEqual(rows[1]['air_node_waits_s']['C'], self.waits['C'])
        self.assertEqual((self.nodes,self.waits),original)

    def test_during_middle_wait_both_neighbors_can_free_it(self):
        rows = [r for r in self.options(2.075) if r['robot_id']=='A']
        self.assertEqual([(r['begin_s'],r['end_s'],r['delta_s']) for r in rows],
                         [(1.,2.15,.1),(2.,3.2,-.1),(1.,2.15,.15),(2.,3.2,-.15)])
        for row in rows:
            w = row['air_node_waits_s']['A']['air:A:x']
            self.assertAlmostEqual(w.get('4',0.),.15-abs(row['delta_s']))

    def test_exact_wait_boundaries_and_omitted_zero(self):
        rows = [r for r in self.options(2.) if r['robot_id']=='A']
        self.assertEqual([r['delta_s'] for r in rows],[.05,.1,.15])
        self.assertNotIn('4',rows[-1]['air_node_waits_s']['A']['air:A:x'])
        rows = [r for r in self.options(2.15) if r['robot_id']=='A']
        self.assertEqual([r['delta_s'] for r in rows],[-.05,-.1,-.15])

    def test_missing_peer_or_no_surrounding_air_holds(self):
        self.assertEqual(self.options(.1),[])
        self.assertEqual(self.options(10.),[])
        self.nodes.pop('B')
        self.assertTrue(self.options(1.5))
        self.assertEqual(hold_shifts(self.nodes,self.waits,
                                    dict(robot_a='C',robot_b='D',time_s=1.5)),[])

    def test_bad_or_non_air_wait_is_not_crossed(self):
        self.nodes.pop('B')
        self.nodes['A'][4]['glue_on'] = True
        self.assertEqual(self.options(1.5),[])
        self.nodes['A'][4]['glue_on'] = False
        self.waits['A']['air:A:x']['4'] = .14
        self.assertEqual(self.options(1.5),[])

    def test_real_event_composer_preserves_release_duration_and_end(self):
        def path(*values):
            return dict(time_s=list(range(len(values))),q7=[[0.,i,*([0.]*5)] for i in values],
                        tool_symbol='T')
        profile = SimpleNamespace(profile_id='profile',initial_q7=lambda r: [0.]*7,
            to_dict=lambda:dict(robots={'A':dict(source_initial_tool_symbol='T')}))
        component = dict(run_id='run',robot_chains={'A':[dict(task_id='x',mode_id='x',tool_symbol='T',
                         incoming_air_path=path(0.,1.),process=path(1.,2.))]},
                         final_exits=[dict(robot_id='A',task_id='x',path=path(2.,0.))])
        def clock(waits):
            return compose_execution(component,[],profile,start_delays_s={'A':.5},
                                     air_node_waits_s=waits,events_only=True)
        waits = {'A':{'air:A:x':{'0':.2},'exit:A':{'0':.1}}}
        original = clock(waits)
        rows = hold_shifts({'A':original['original_events']},waits,
                           dict(robot_a='A',robot_b='B',time_s=2.))
        self.assertTrue(rows)
        def times(raw,code):
            return [e['time_s'] for e in raw['original_events'] if e['event_code']==code]
        for row in rows:
            changed = clock(row['air_node_waits_s'])
            self.assertAlmostEqual(changed['Cmax_s'],original['Cmax_s'])
            self.assertEqual(times(changed,'WAIT_END')[0],.5)
            for code in ('DISPENSE_ON','DISPENSE_OFF'):
                self.assertAlmostEqual(times(changed,code)[0]-times(original,code)[0],row['delta_s'])

    def test_invalid_step(self):
        with self.assertRaises(ValueError):
            hold_shifts(self.nodes,self.waits,{},step_s=0.)
