from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from compose_current_execution import compose_execution
    from paper_cooperative_runtime import execution_components
    from sdk_gate_exchange import paths_of
    from sdk_tail_order import compile_tail, tail_orders
    from sdk_transfer_static import _edges
    from shared_route_common_time import fingerprint


def poses(*values):
    return [[v, 0., 0., 0., 0., 0., 0.] for v in values]


def air(name, *values, tool='normal'):
    return dict(robot_id='arm', proposal_id=name, q7=poses(*values), time_s=list(range(len(values))),
                tool_symbol=tool, glue_on=[False]*len(values))


class TailTest(unittest.TestCase):
    def setUp(self):
        self.modes = [dict(task_id=t, robot_id='arm', mode_id='mode:'+t, tool_symbol='normal',
                           process=dict(q7=poses(i, i+1), time_s=[0., 1.]), static_component={})
                      for t,i in zip('ABC', [1,3,5])]
        rows = [dict(task_id=t, seam_id=t, robot_id='arm', mode_id='mode:'+t,
                     transfer=dict(path_id=t), tool_symbol='normal') for t in 'ABC']
        self.master = dict(assignment_id='parent', robot_chains={'arm':rows, 'idle':[]},
                           robot_estimated_completion_s={'idle':0.}, robot_estimated_complete_cycle_s={'idle':0.},
                           pending_final_exits=[dict(robot_id='arm', task_id='C', path_id='exit')])
        # The fixed prefix contains exact directed edges 2->5, 6->3 and 4->0.
        paths = [air('A', 0, 8, 2, 5, 6, 3, 4, 0, 1, tool='side'),
                 air('B', 2, 7, 3), air('C', 4, 7, 5), air('exit', 6, 7, 0)]
        self.result = dict(assignment_id='parent', run_id='original', planning_profile_id='profile', scenario_id='scene')
        self.c = execution_components(self.result, self.master, self.modes, paths)
        self.groups = dict(normal='mount', side='mount')
        self.e = dict(start_delays_s=dict(arm=5.), air_node_waits_s={'arm': {'air:arm:A': {'1':2.}}})

    def options(self, **kwargs):
        return tail_orders(self.c, self.e, 'arm', physical_groups=self.groups, **kwargs)

    def test_suffix_and_rebuild(self):
        old = deepcopy(self.c)
        trial, proposal = self.options(earliest_s=16.)[0]
        self.assertEqual(proposal['first_index'], 1)
        self.assertEqual(proposal['prefix_end_s'], 16.)
        self.assertEqual(proposal['order'], ['A','C','B'])
        self.assertEqual(proposal['saved_s'], 3.)
        self.assertEqual(proposal['rail_saved_m'], 12.)
        self.assertFalse(proposal['accepted'] or trial['joint_verified'])
        master, assignments, paths = compile_tail(self.c, self.master, trial, {})
        aid = fingerprint(dict(profile='profile', assignments=assignments, constraint={}))
        self.assertEqual(master['assignment_id'], aid)
        self.assertEqual(master['pending_final_exits'][0]['task_id'], 'B')
        result = dict(self.result, assignment_id=aid, run_id=master['run_id'])
        child = execution_components(result, master, self.modes, paths)
        self.assertEqual(self.c, old)
        self.assertEqual(child['robot_chains']['arm'][0], old['robot_chains']['arm'][0])
        self.assertEqual([p['q7'] for p in paths[1:]], [poses(2,5), poses(6,3), poses(4,0)])
        known = {edge for p in paths_of(self.c,'arm') for edge in _edges('arm',p,self.groups)}
        self.assertTrue(all(edge in known for p in paths for edge in _edges('arm',p,self.groups)))
        profile = SimpleNamespace(profile_id='profile', initial_q7=lambda _:poses(0)[0],
            to_dict=lambda: dict(robots={r:dict(source_initial_tool_symbol='normal') for r in ('arm','idle')}))
        run = lambda c: compose_execution(c, [], profile, events_only=True, **self.e)
        self.assertEqual(run(self.c)['Cmax_s'] - run(child)['Cmax_s'], 3.)
        self.assertEqual(run(trial)['command_chains'], run(child)['command_chains'])

    def test_fixed_releases_and_nozzle_mount(self):
        self.assertFalse(self.options(earliest_s=16.1))
        self.assertFalse(self.options(deadline_s=0.))
        self.groups['side'] = 'other'
        self.assertFalse(self.options())
        self.groups['side'] = 'mount'
        self.e['air_node_waits_s']['arm']['air:arm:B'] = {'0':.5}
        self.assertFalse(self.options())
        self.c['final_exits'][0]['path']['glue_on'][1] = True
        with self.assertRaises(ValueError):
            self.options()

    def test_refinements_require_new_evidence(self):
        trial = deepcopy(self.options()[0][0])
        raw = trial['robot_chains']['arm'][1]['incoming_air_path']
        raw.update(q7=poses(2,4,5), time_s=[0.,.3,.7], glue_on=[False]*3,
                   tool_symbols=['side']*3, body_self_verified=True, static_component={'obsolete':1})
        _,_,paths = compile_tail(self.c, self.master, trial, {})
        self.assertEqual(paths[1]['q7'], poses(2,4,5))
        self.assertFalse(paths[1]['body_self_verified'])
        self.assertNotIn('static_component', paths[1])
        raw['q7'][0][0] += .001
        with self.assertRaises(ValueError):
            compile_tail(self.c, self.master, trial, {})

    def test_reject_stale_process_and_changed_prefix(self):
        for i in (0,1):
            trial = deepcopy(self.options()[0][0])
            trial['robot_chains']['arm'][i]['mode_id'] = 'unknown'
            with self.assertRaises(ValueError):
                compile_tail(self.c, self.master, trial, {})
        with self.assertRaises(ValueError):
            compile_tail(self.c, self.master, self.options()[0][0], dict(planning_profile_id='changed'))
