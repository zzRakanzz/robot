"""The public SDK must select closed robot chains, not undirected components."""
import json
from pathlib import Path
import tempfile
import unittest

from glueplan import Planner


class DirectedAssignment(unittest.TestCase):
    def setUp(self):
        example = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic'
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root/'station.json').write_bytes((example/'station.json').read_bytes())
        self.data = json.loads((example/'problem.json').read_text(encoding='utf8'))

    def planner(self):
        (self.root/'problem.json').write_text(json.dumps(self.data), encoding='utf8')
        return Planner(self.root, results_dir=self.root/'runs')

    def test_one_way_mode_cannot_outbid_closed_alternative(self):
        edges = self.data['transfers']
        for end, gap in [('source', 'missing_return'), ('target', 'missing_ingress')]:
            with self.subTest(end=end):
                self.data['transfers'] = [e for e in edges if e[end+'_mode_id'] != 'path_1_robot_1']
                with self.planner() as sdk:
                    a = sdk.allocate(['path_1'])
                    self.assertFalse(a['robot_chains']['robot_1'])
                    self.assertEqual(a['robot_chains']['robot_2'][0]['task_id'], 'path_1')
                    report = a['directed_route_search']
                    self.assertTrue(report['complete_retained_chains'])
                    self.assertTrue(report['missing_directions'][0][gap])
                    self.assertFalse(sdk.plan(a)['missing_connections'])

    def test_null_labels_bind_by_exact_pose_and_exclude_wrong_pose(self):
        for e in self.data['transfers']:
            e['source_mode_id'] = None
            e.pop('target_mode_id')
            if e['robot_id'] == 'robot_1' and e['target_task_id'] == '@initial':
                e['q7'][0][0] -= .01
        with self.planner() as sdk:
            a = sdk.allocate(['path_1'])
            self.assertEqual(a['robot_chains']['robot_2'][0]['task_id'], 'path_1')
            self.assertFalse(sdk.plan(a)['missing_connections'])

    def test_transfer_breaks_after_rail_change_reassign_before_plan(self):
        edge = next(e for e in self.data['transfers'] if e['source_mode_id'] == 'path_1_robot_1'
                    and e['target_task_id'] == '@initial')
        edge['q7'].insert(1, [.4,.12])
        edge['time_s'] = [0.,.5,2.]
        self.data['robots']['robot_1']['axis_bounds'][0][1] = .3
        with self.planner() as sdk:
            a = sdk.allocate(['path_1'])
            self.assertEqual(a['axis_screen']['rejected'][-1]['reason'], 'axis_bounds')
            self.assertEqual(a['robot_chains']['robot_2'][0]['task_id'], 'path_1')
            self.assertFalse(sdk.plan(a)['missing_connections'])

    def test_consumed_task_cannot_double_as_an_exit(self):
        # robot_1 can exit path_4 only via path_1. Giving path_1 to robot_2
        # first would strand robot_1. Unselected path_1 cannot act as a bridge.
        routes = {'robot_1': {('@initial','path_4'),('path_4','path_1'),('path_1','@initial')},
                  'robot_2': {('@initial','path_1'),('path_1','@initial')}}
        self.data['transfers'] = [e for e in self.data['transfers']
            if (e['source_task_id'],e['target_task_id']) in routes.get(e['robot_id'],set())]
        with self.planner() as sdk:
            a = sdk.allocate(['path_1','path_4'])
            self.assertTrue(a['directed_route_search']['replaced'])
            self.assertEqual([op['task_id'] for op in a['robot_chains']['robot_1']], ['path_4','path_1'])
            self.assertFalse(a['robot_chains']['robot_2'])
            self.assertFalse(sdk.plan(a)['missing_connections'])
            single = sdk.allocate(['path_4'])
            self.assertEqual(single['assigned_task_count'], 0)
            self.assertEqual(single['unresolved_task_ids'], ['path_4'])
            self.assertTrue(sdk.plan(single)['missing_connections'])

    def test_partial_closed_chains_never_clear_whole_job(self):
        self.data['transfers'] = [e for e in self.data['transfers'] if e['source_task_id'] != 'path_1']
        with self.planner() as sdk:
            a = sdk.allocate(['path_1','path_2','path_3'])
            self.assertEqual(a['assigned_task_count'], 2)
            self.assertEqual(a['unresolved_task_ids'], ['path_1'])
            plan = sdk.plan(a)
            self.assertFalse(plan['missing_connections'])
            self.assertFalse(sdk.verify(plan, static_checker=lambda *args: True,
                                        pair_checker=lambda *args: True)['accepted'])
            for rid, rows in plan['robot_chains'].items():
                self.assertEqual(rows[-1]['q'],self.data['robots'][rid]['initial_q'])

    def test_release_rechecks_previously_visited_arm(self):
        for m in self.data['modes']:
            m['new_numeric_process_pass'] = m['mode_id'] in {'path_1_robot_1','path_2_robot_2','path_3_robot_3'}
        for e in self.data['transfers']:
            if e['source_task_id'] == '@initial':
                e['time_s'][-1] = {'robot_1':2.5,'robot_2':1.,'robot_3':1.2,'robot_4':3.}[e['robot_id']]
        def blocked(mode, start, other, prior):
            if mode['robot_id'] == 'robot_3':
                return dict(status='blocked', release_after_s=prior+1.)
        with self.planner() as sdk:
            a = sdk.allocate(['path_1','path_2','path_3'],pair_feedback=blocked)
            self.assertEqual(a['assigned_task_count'],3)
            self.assertEqual(a['robot_chains']['robot_3'][0]['process_start_s'],3.5)
            self.assertFalse(sdk.plan(a)['missing_connections'])

    def test_stale_release_cannot_turn_a_veto_into_permission(self):
        for m in self.data['modes']:
            m['new_numeric_process_pass'] = m['mode_id'] in {'path_1_robot_1','path_2_robot_2'}
        with self.planner() as sdk:
            a = sdk.allocate(['path_1','path_2'],
                pair_feedback=lambda m,t,other,prior: dict(status='blocked',release_after_s=t))
            self.assertEqual(a['assigned_task_count'],1)
            self.assertFalse(a['directed_route_search']['complete_retained_chains'])

