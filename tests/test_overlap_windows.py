"""Exercise the same event-only composer used for an accepted common schedule."""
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
    from sdk_exchange_search import _concurrency, _order_events
    from sdk_overlap_windows import overlap_windows


def fixture(moving=('alpha', 'beta')):
    fixed = ('north', 'south')
    roster = (*moving, *fixed)
    robot_data = {r: dict(source_initial_tool_symbol='tip') for r in roster}
    profile = SimpleNamespace(profile_id='test', to_dict=lambda: dict(robots=robot_data),
                              initial_q7=lambda r: [float(roster.index(r))] + [0.]*6)
    starts = {r: .25 * i for i, r in enumerate(roster)}
    waits, chains, exits = {}, {}, []
    for r in roster:
        initial = profile.initial_q7(r)
        if r in moving:
            intervals = [(4., 5.), (10., 12.), (20., 22.), (26., 27.)]
            if r == moving[0]:
                intervals[1:3] = [(10.5, 12.5), (20.25, 22.25)]
        else:
            intervals = [(10., 12.), (20., 22.)]
        chain = chains[r] = []
        last = starts[r]
        for i, (start, end) in enumerate(intervals):
            task = f'{r}_{i}'
            dt = start - last
            if r in moving and i == 0:
                waits[r] = {f'air:{r}:{task}': {'1': 1.5}}
                dt -= 1.5
            via = initial[:]
            via[2] = .1 * (i+1)
            path = dict(q7=[initial, via, initial], time_s=[0., dt/2, dt], tool_symbol='tip')
            process = dict(q7=[initial, initial], time_s=[0., end-start])
            chain.append(dict(task_id=task, tool_symbol='tip', incoming_air_path=path,
                              mode_id='mode:'+task, process=process))
            last = end
        exits.append(dict(robot_id=r, path=dict(q7=[initial, initial], time_s=[0., 33.-last],
                                                 tool_symbol='tip')))
    comp = dict(robot_chains=chains, final_exits=exits, run_id='fixture', assignment_id='given')
    controls = dict(start_delays_s=starts, air_node_waits_s=waits)
    raw = compose_execution(comp, [], profile, events_only=True, **controls)
    execution = dict(native_request=dict(shared_profile=profile.to_dict()),
                     common_clock=dict(original_events=raw['original_events'], clock_sha256='batch'),
                     **controls)
    group = dict(proposal=dict(critical=fixed[0], anchor=fixed[1], group=list(moving)),
                 final_clock_sha256='batch', controls=deepcopy(controls))
    return execution, group, comp, profile


def motion(events):
    return [(e['robot_id'], e['event_code'], e['seam_id'], e['q7'], e['tool_symbol'], e['glue_on'])
            for e in events if e['event_code'] in ('EXECUTION_START', 'EXECUTION_END', 'DISPENSE_ON',
                                                    'DISPENSE_OFF', 'PATH_SAMPLE')]


class OverlapTests(unittest.TestCase):
    def test_controls_recompose_without_changing_assignment_or_poses(self):
        execution, group, comp, profile = fixture()
        before = deepcopy((execution, group))
        results = overlap_windows(execution, group)
        self.assertEqual((execution, group), before)
        self.assertEqual(results[0]['early'], -1.)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(overlap_windows(execution, group, max_candidates=1)), 1)
        for row in results:
            self.assertFalse(row['accepted'] or row['joint_verified'])
            self.assertEqual(row['controls']['start_delays_s'], execution['start_delays_s'])
            times = row['controls']['air_node_waits_s']
            self.assertEqual(times['alpha']['air:alpha:alpha_0']['1'], 1.5+row['early'])
            self.assertNotIn('north', times)
            self.assertNotIn('south', times)
            raw = compose_execution(comp, [], profile, events_only=True, **row['controls'])
            self.assertEqual(motion(raw['original_events']), motion(execution['common_clock']['original_events']))
            spans, ends, _, _ = _order_events(raw)
            self.assertEqual(_concurrency(spans, {}), row['processing_overlap'])
            self.assertEqual(row['processing_overlap'][4], 4.)
            self.assertEqual(row['predicted_Cmax_s'], 33.)
            self.assertEqual(ends, row['finish_s'])

    def test_other_roster_sizes(self):
        for group in [('robot-x',), ('x', 'y', 'z')]:
            execution, accepted, comp, profile = fixture(group)
            row = overlap_windows(execution, accepted)[0]
            raw = compose_execution(comp, [], profile, events_only=True, **row['controls'])
            self.assertEqual(_concurrency(_order_events(raw)[0], {}), row['processing_overlap'])

    def test_wrong_clock_and_changed_waits_do_not_reuse_proposal(self):
        execution, group, _, _ = fixture()
        self.assertEqual(overlap_windows(execution, dict(group, final_clock_sha256='other')), [])
        group['controls']['air_node_waits_s']['alpha']['air:alpha:alpha_0']['1'] = .1
        self.assertEqual(overlap_windows(execution, group), [])

    def test_no_pause_or_safe_site_and_precedence(self):
        ex, group, _, _ = fixture()
        self.assertEqual(overlap_windows(ex, group, precedences=[('north_1', 'alpha_1')]), [])
        for e in ex['common_clock']['original_events']:
            if e.get('air_owner_id') == 'air:alpha:alpha_1':
                e['glue_on'] = True
        self.assertEqual(overlap_windows(ex, group), [])
        ex, group, _, _ = fixture()
        ex['common_clock']['original_events'] = [e for e in ex['common_clock']['original_events']
            if e['event_code'] != 'WAIT_START' or not e['owner_id'].startswith('air_wait:')]
        self.assertEqual(overlap_windows(ex, group), [])

    def test_no_second_shared_window(self):
        ex, group, _, _ = fixture()
        events = ex['common_clock']['original_events']
        ex['common_clock']['original_events'] = [e for e in events if e['seam_id'] != 'north_1']
        self.assertEqual(overlap_windows(ex, group), [])

    def test_negative_grid_is_invalid(self):
        ex, group, _, _ = fixture()
        with self.assertRaises(ValueError):
            overlap_windows(ex, group, step_s=-.01)


if __name__ == '__main__':
    unittest.main()
