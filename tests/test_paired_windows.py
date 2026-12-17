"""Check wait redistribution by replaying the proposed holds on real command chains."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from compose_current_execution import compose_execution
    from sdk_paired_windows import paired_windows


def station(motions, *, delays=None, waits=None):
    """Each (air, process) duration is intrinsic and excludes all holds."""
    robots = {r: dict(source_initial_tool_symbol='port0') for r in motions}
    profile = SimpleNamespace(profile_id='test', initial_q7=lambda r: [0.] * 7,
                              to_dict=lambda: dict(robots=robots))
    chains, exits = {}, []
    for r, durations in motions.items():
        chains[r] = []
        q = profile.initial_q7(r)
        for i, (air, duration) in enumerate(durations):
            a = [q[0] + .01, i * .02] + [0.] * 5
            b = [a[0], a[1] + .01] + [0.] * 5
            chains[r].append(dict(task_id=f'{r}-{i}', mode_id=f'{r}-mode-{i}',
                                  incoming_air_path=dict(q7=[q, a], time_s=[0., air], tool_symbol='port0'),
                                  process=dict(q7=[a, b], time_s=[0., duration]), tool_symbol='port45'))
            q = b
        exits.append(dict(robot_id=r, path=dict(q7=[q, profile.initial_q7(r)],
                                                time_s=[0., 1.], tool_symbol='port0')))
    components = dict(robot_chains=chains, final_exits=exits, run_id='paired')

    def replay(p):
        return compose_execution(components, [], profile, events_only=True,
                                 start_delays_s=p['start_delays_s'], air_node_waits_s=p['air_node_waits_s'])

    execution = dict(start_delays_s={r: (delays or {}).get(r, 0.) for r in robots},
                     air_node_waits_s=waits or {}, native_request=dict(shared_profile=profile.to_dict()))
    execution['common_clock'] = dict(replay(execution), clock_sha256='source')
    return execution, replay


def internal_wait(count=4):
    # All robots dispense during [1,2] and [9,10]. To gain [5,6] at the
    # same completion time, A must move a wait from transfer 3 to transfer 2.
    motions = {'A': [(1., 1.), (1., 1.), (3., 1.)]}
    motions.update({f'peer_{i}': [(1., 1.), (3., 1.), (3., 1.)] for i in range(count-1)})
    return station(motions, waits={'A': {'air:A:A-2': {'0': 2.}}})


class PairedWindowTests(unittest.TestCase):
    def check_replay(self, ex, replay, p, expected):
        raw = replay(p)
        self.assertAlmostEqual(p['predicted_Cmax_s'], raw['Cmax_s'])
        self.assertLessEqual(raw['Cmax_s'], ex['common_clock']['Cmax_s'])
        self.assertFalse(p['accepted'])
        self.assertFalse(p['joint_verified'])
        self.assertTrue(p['requires_new_all_pair_check'])
        self.assertEqual(p['source_clock_sha256'], ex['common_clock']['clock_sha256'])
        def geometry(chain):
            return [(e['owner_id'], e['tool_symbol'], e['glue_on'], e['q7'])
                    for e in chain['original_clock_nodes'] if e['event_code'] == 'PATH_SAMPLE']

        for r, chain in raw['command_chains'].items():
            self.assertEqual(geometry(chain), geometry(ex['common_clock']['command_chains'][r]))
            starts = {}
            for e in chain['original_clock_nodes']:
                if e['event_code'] == 'WAIT_START':
                    self.assertFalse(e['glue_on'])
                if e['event_code'] == 'DISPENSE_START':
                    starts[e['seam_id']] = e
            for group in ('protected_tasks', 'selected_tasks'):
                task = p[group][r]
                start = starts[task['task_id']]
                self.assertEqual(start['owner_id'], task['mode_id'])
                self.assertEqual(start['tool_symbol'], task['tool_symbol'])
                self.assertAlmostEqual(start['time_s'], p['start_delays_s'][r] + task['process_start_s'])
        # Independent event sweep using the actual gun transitions.
        active, windows = set(), []
        for e in sorted(raw['original_events'], key=lambda x: x['sequence']):
            if e['event_code'] == 'DISPENSE_ON':
                active.add(e['robot_id'])
                if len(active) == len(raw['command_chains']):
                    begin = e['time_s']
            elif e['event_code'] == 'DISPENSE_OFF':
                if len(active) == len(raw['command_chains']):
                    windows.append((begin, e['time_s']))
                active.remove(e['robot_id'])
        self.assertEqual(windows, expected)
        self.assertEqual(windows, [tuple(w) for w in p['processing_windows_s']])
        self.assertAlmostEqual(sum(b-a for a, b in windows), p['predicted_all_robot_processing_s'])

    def test_internal_hold_funds_an_extra_window_without_losing_either_incumbent(self):
        for n in (2, 3, 5):
            with self.subTest(arms=n):
                ex, replay = internal_wait(n)
                before = deepcopy(ex)
                proposals = paired_windows(ex, completion_bound_s=11., additional_s=(1.,))
                self.assertTrue(proposals)
                for p in proposals:
                    self.assertEqual(p['start_delays_s'], ex['start_delays_s'])
                    self.assertAlmostEqual(sum(p['air_node_waits_s']['A']['air:A:A-1'].values()), 2.)
                    self.assertEqual(p['predicted_Cmax_s'], 11.)
                    self.check_replay(ex, replay, p, [(1., 2.), (5., 6.), (9., 10.)])
                self.assertEqual(ex, before)

    def test_early_release_is_repaid_before_protected_operation(self):
        ex, replay = station({'A': [(1., 1.), (4., 2.)], 'B': [(1., 1.), (6., 2.)]},
                             delays={'A': 2.})
        p, = paired_windows(ex, completion_bound_s=11., additional_s=(1.,), maximum_seeds=1)
        self.assertEqual(p['start_delays_s']['A'], 0.)
        self.assertEqual(p['selected_tasks']['A']['task_id'], 'A-0')
        self.assertEqual(p['protected_tasks']['A']['task_id'], 'A-1')
        self.check_replay(ex, replay, p, [(1., 2.), (8., 10.)])

    def test_one_long_task_can_cover_both_windows_without_splitting(self):
        ex, replay = station({'A': [(1., 1.), (3., 1.)], 'B': [(1., 5.)]}, delays={'B': 1.})
        p, = paired_windows(ex, completion_bound_s=8., additional_s=(1.,), maximum_seeds=1)
        self.assertEqual(p['selected_tasks']['B'], p['protected_tasks']['B'])
        self.check_replay(ex, replay, p, [(1., 2.), (5., 6.)])

    def test_reject_stale_hold_or_missing_gun_off_gate(self):
        for task in ('A-1', 'A-2'):
            ex, _ = internal_wait()
            events = ex['common_clock']['original_events']
            events[:] = [e for e in events if not (e['event_code'] == 'PATH_SAMPLE' and
                         e.get('air_owner_id') == 'air:A:' + task)]
            self.assertEqual(paired_windows(ex, completion_bound_s=11., additional_s=(1.,)), [])

    def test_infeasible_bound_or_no_existing_common_interval(self):
        ex, _ = internal_wait()
        self.assertEqual(paired_windows(ex, completion_bound_s=10.99), [])
        solo, _ = internal_wait(1)
        self.assertEqual(paired_windows(solo, completion_bound_s=11.), [])
        disjoint, _ = station({'A': [(1., 1.)], 'B': [(2., 1.)]})
        self.assertEqual(paired_windows(disjoint, completion_bound_s=5.), [])

    def test_invalid_search_limits(self):
        ex, _ = internal_wait()
        for key, invalid in [('completion_bound_s', (0., float('nan'), float('inf'))),
                             ('additional_s', ((), (0.,), (-1.,), (1.e-16,), (1.e-8,),
                                               (float('nan'),), (float('inf'),))),
                             ('maximum_seeds', (0, -1, 1.5, True))]:
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    options = dict(completion_bound_s=11.)
                    options[key] = value
                    paired_windows(ex, **options)
