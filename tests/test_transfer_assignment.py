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
    from sdk_arm_transfer import insertions, probe
    from sdk_transfer_assignment import compile_transfer
    from shared_route_common_time import fingerprint


def path(robot, name, *indices, tool='straight'):
    return dict(robot_id=robot, proposal_id=name, q7=[[i] * 7 for i in indices],
                time_s=list(range(2, len(indices) + 2)), tool_symbol=tool, glue_on=[False] * len(indices),
                body_self_verified=True, static_component=dict(current_required_sampling_complete=True))


def mode(robot, task, start, end, tool='straight'):
    return dict(robot_id=robot, task_id=task, mode_id=robot + '/' + task, tool_symbol=tool,
                process=dict(time_s=[1, 2], q7=[[start] * 7, [end] * 7]),
                body_self_verified=True, whole_process_reachable=True, target_profile_id='profile',
                static_component=dict(current_required_sampling_complete=True))


class TransferAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.modes = [mode('donor', 'A', 1, 2), mode('donor', 'B', 3, 4),
                      mode('receiver', 'C', 5, 6)]
        self.master = dict(assignment_id='parent', robot_chains={'donor': [], 'receiver': [], 'idle': []},
                           robot_estimated_completion_s={'idle': 0.}, robot_estimated_complete_cycle_s={'idle': 0.},
                           mode_component_ids={}, accepted=True, joint_verified=True,
                           pending_connections=[dict(path_id='stale')], initial_chain_score=[37],
                           directed_route_search=dict(complete_retained_chains=True),
                           pending_final_exits=[dict(robot_id=r, task_id=t, path_id=r + '-exit')
                                                for r, t in [('donor', 'B'), ('receiver', 'C')]])
        for m in self.modes:
            self.master['robot_chains'][m['robot_id']].append(dict(
                task_id=m['task_id'], robot_id=m['robot_id'], mode_id=m['mode_id'],
                tool_symbol=m['tool_symbol'], transfer=dict(path_id=m['task_id'])))
        paths = [path('donor', 'A', 0, 1), path('donor', 'B', 2, 0, 3),
                 path('donor', 'donor-exit', 4, 0), path('receiver', 'C', 0, 5),
                 path('receiver', 'receiver-exit', 6, 0)]
        self.parent = dict(assignment_id='parent', planning_profile_id='profile', scenario_id='scene', run_id='run')
        self.c = execution_components(self.parent, self.master, self.modes, paths)
        self.constraint = dict(planning_profile_id='profile', deferred_task_ids=[])
        self.groups = dict(straight='mount', side='mount')
        self.mode = mode('receiver', 'A', 7, 8, 'side')
        self.extra = [path('receiver', 'in', 0, 7, tool='side'), path('receiver', 'out', 8, 5)]
        self.trial = self.make_trial()

    def make_trial(self):
        choice, = insertions(self.c, {}, self.mode, self.extra, physical_groups=self.groups)
        return probe(self.c, self.mode, self.extra, self.groups, choice)

    def compile(self):
        return compile_transfer(self.c, self.master, self.trial, self.mode, self.constraint)

    def check_roundtrip(self):
        original = deepcopy((self.master, self.c, self.trial))
        master, rows, paths = self.compile()
        self.assertEqual(original, (self.master, self.c, self.trial))
        self.assertFalse(master['accepted'] or master['joint_verified'])
        self.assertNotIn('initial_chain_score', master)
        self.assertNotIn('directed_route_search', master)
        expected = fingerprint(dict(profile='profile', assignments=rows, constraint=self.constraint))
        self.assertEqual(master['assignment_id'], expected)
        self.assertNotEqual(expected, self.parent['assignment_id'])
        self.assertEqual(master['mode_component_ids'][self.mode['mode_id']], 'initial:receiver')
        result = dict(self.parent, assignment_id=expected, run_id=master['run_id'])
        child = execution_components(result, master, self.modes + [self.mode], paths)
        self.assertFalse(child['missing_connections'])
        self.assertEqual(len(paths), 5)
        self.assertEqual(len(set(p['proposal_id'] for p in paths)), 5)
        self.assertEqual(len(master['pending_connections']), 3)
        self.assertEqual(len([p for p in paths if p['proposal_id'].startswith('arm_transfer:')]), 3)
        profile = SimpleNamespace(profile_id='profile', initial_q7=lambda r: [0]*7, to_dict=lambda: dict(robots={
            r: dict(source_initial_tool_symbol='straight') for r in child['robot_chains']}))
        events = compose_execution(child, [], profile, events_only=True)
        raw = compose_execution(self.trial, [], profile, events_only=True)
        self.assertNotEqual(events['execution_component_run_id'], raw['execution_component_run_id'])
        self.assertEqual(events['command_chains'], raw['command_chains'])
        self.assertEqual(master['estimated_complete_cycle_makespan_s'],
                         max(r['completion_time_s'] for r in events['command_chains'].values()))
        return master, rows, paths

    def test_process_owner_and_nozzle_change(self):
        master, rows, paths = self.check_roundtrip()
        self.assertEqual([(x['robot_id'], x['seam_id'], x['order']) for x in rows],
                         [('donor', 'B', 1), ('receiver', 'A', 1), ('receiver', 'C', 2)])
        self.assertEqual(rows[1]['tool_symbol'], 'side')
        self.assertEqual(rows[1]['transfer']['rail_distance_m'], 7)
        self.assertEqual(master['robot_estimated_complete_cycle_s']['receiver'], 5)
        approach = next(p for p in paths if p.get('target_task_id') == 'A')
        self.assertEqual(approach['source_mode_id'], 'initial:receiver')
        event, = approach['nozzle_selection_events']
        self.assertEqual((event['from_tool'], event['to_tool'], event['gun_on']), ('straight', 'side', False))
        self.assertEqual({p['proposal_id'] for p in paths if not p['proposal_id'].startswith('arm_transfer:')},
                         {'donor-exit', 'receiver-exit'})

    def test_final_task_on_both_arms(self):
        self.mode = mode('receiver', 'B', 7, 8)
        self.extra = [path('receiver', 'in', 6, 7), path('receiver', 'out', 8, 0)]
        self.trial = self.make_trial()
        master, rows, paths = self.check_roundtrip()
        self.assertEqual([(x['robot_id'], x['task_id']) for x in master['pending_final_exits']],
                         [('donor', 'A'), ('receiver', 'B')])
        self.assertEqual({p['source_task_id'] for p in paths if p.get('target_task_id') == '@initial'},
                         {'A', 'B'})

    def test_invalid_owner_profile_and_connection(self):
        for change in [dict(robot_id='donor'), dict(target_profile_id='other'), dict(body_self_verified=False)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                compile_transfer(self.c, self.master, self.trial, dict(self.mode, **change), self.constraint)
        self.constraint['deferred_task_ids'] = ['A']
        with self.assertRaises(ValueError):
            self.compile()
        self.constraint['deferred_task_ids'] = []
        ops = self.trial['robot_chains']['receiver']
        ops.append(ops[0])
        with self.assertRaises(ValueError):
            self.compile()
        ops.pop()
        path_in = ops[0]['incoming_air_path']
        path_in['glue_on'][0] = True
        with self.assertRaises(ValueError):
            self.compile()
        path_in['glue_on'][0] = False
        path_in['q7'][0] = [-1]*7
        with self.assertRaises(ValueError):
            self.compile()
