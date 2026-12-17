from pathlib import Path
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    import sdk_tail_runtime as runtime
    from sdk_tail_shortcuts import duration_candidates


def clock(finishes, windows):
    events = []
    for robot, end in finishes.items():
        for i, (start, stop) in enumerate(windows.get(robot, [])):
            for code, t in [('DISPENSE_START', start), ('DISPENSE_END', stop)]:
                events.append(dict(robot_id=robot, event_code=code, time_s=t,
                                   seam_id=str(i), sequence=len(events)))
        events.append(dict(robot_id=robot, event_code='EXECUTION_END', time_s=end, sequence=len(events)))
    return dict(native_request=dict(shared_profile=dict(robots=list(finishes))),
                common_clock=dict(original_events=events[::-1]))


class SuffixTest(unittest.TestCase):
    def test_later_return_sets_bottleneck_and_last_intersection_sets_boundary(self):
        spans = dict(A=[(1., 3.), (4., 6.)], B=[(2., 5.)], C=[(2., 6.5)])
        result = runtime.critical_suffix(clock(dict(A=11., B=8., C=10.), spans))
        self.assertEqual(result[:2], ('A', 5.))
        self.assertAlmostEqual(result[2][3], 2.)

    def test_no_critical_arm(self):
        spans = dict(A=[(1., 3.)], B=[(4., 6.)])
        self.assertIsNone(runtime.critical_suffix(clock(dict(A=7., B=7.), spans)))
        self.assertIsNone(runtime.critical_suffix(clock(dict(A=7., B=8., C=9.), spans)))
        self.assertIsNone(runtime.critical_suffix(clock(dict(A=7.), spans)))
        self.assertEqual(runtime.critical_suffix(clock(dict(A=7., B=8.), spans))[:2], ('B', 0.))

    def test_air_options_preserve_switches_and_reservations(self):
        path = dict(time_s=list(range(10)), q7=[[i*.1]+[0.]*6 for i in range(10)],
                    glue_on=[False]*10, tool_symbols=['p']*5+['q']*5)
        opts = duration_candidates(path, [1.]*7, protected=(2,))
        self.assertTrue(opts)
        for _, edge in opts:
            i, j = edge['first'], edge['last']
            self.assertFalse(i < 2 < j)
            self.assertFalse(i < 5 <= j)
        path['glue_on'][3] = True
        with self.assertRaises(ValueError):
            duration_candidates(path, [1.]*7)

    def test_screen_holds_finished_peer_and_rejects_conflict(self):
        def state(r, t):
            return dict(seam_id=r, time=t)
        def check(r, arm, peer, parked):
            self.assertEqual(parked['time'], 2.)
            return dict(status='conflict' if arm['time']>=4. else 'clear', lower_bound_m=.003)
        decoded = (dict(A=[(1., 1.5)], B=[(1., 1.5)]), dict(A=4., B=2.), state, None)
        with patch.object(runtime, 'compose_execution', return_value={}), \
             patch.object(runtime, '_order_events', return_value=decoded):
            args = ({}, None, {}, dict(changed_robot='A', prefix_end_s=3.))
            rejected = runtime.screen_suffix(*args, .6, check, perf_counter()+2.)
            self.assertEqual(rejected['status'], 'overlap_loss')
            hit = runtime.screen_suffix(*args, .5, check, perf_counter()+2., step_s=.3)
            self.assertEqual((hit['status'], hit['time_s']), ('peer_conflict', 4.))
            self.assertEqual(runtime.screen_suffix(*args, 0., check, -1.)['status'], 'pending')

