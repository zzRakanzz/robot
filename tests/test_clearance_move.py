"""Regression tests for increasing the smallest gap on a shared timeline."""
import unittest
from unittest.mock import patch
from glueplan.fleet_repair import check_peers
from glueplan.reservation_blocks import widen_clearance
from test_reservation_blocks import path


def pose(robot, q):
    return robot, q[0]


def gap(a, b):
    q = dict([a, b])
    return .008 + .1 * ((q['left'] - .5)**2 + (q['right'] - .5)**2)


def example():
    paths = dict(left=path('part', [('wait', 1.), ('glue', 1.), ('wait', 1.), ('air', 1.)]),
                 right=path('rim', [('glue', 3.), ('air', 1.)]))
    return dict(paths=paths, report=check_peers(paths, pose, gap, step=.005), pending=[])


class ClearanceMove(unittest.TestCase):
    def test_improve_without_losing_overlap(self):
        data = example()
        calls = []
        self.assertAlmostEqual(data['report']['checks'][0]['minimum_at_s'], 1.5)
        out = widen_clearance(data, pose, gap, limit=16,
                              forecast=lambda *args: calls.append(args) or .1)
        self.assertTrue(calls)
        self.assertGreater(out['clearance_move']['after_m'], .008)
        self.assertAlmostEqual(out['execution_metrics']['simultaneous_all_s'], 1.)
        self.assertEqual(data['paths']['left']['time_s'], [0., 1., 2., 3., 4.])
        for r, p in out['paths'].items():
            self.assertEqual(p['q7'], data['paths'][r]['q7'])
            self.assertEqual(p['time_s'][-1], 4.)

    def test_find_closest_time_from_existing_report(self):
        data = example()
        del data['report']['checks'][0]['minimum_at_s']
        out = widen_clearance(data, pose, gap, limit=4)
        self.assertAlmostEqual(out['clearance_move']['time_s'], 1.5)

    def test_protect_process_waits(self):
        data = example()
        data['paths']['left']['events'][0]['task'] = 'part'
        self.assertIs(widen_clearance(data, pose, gap, limit=8), data)

    def test_keep_existing_on_failure(self):
        data = example()
        with patch('glueplan.reservation_blocks.check_peers', return_value={'passed':False}) as check:
            self.assertIs(widen_clearance(data, pose, gap, limit=2), data)
            self.assertTrue(check.called)

    def test_skip_pending_disabled_and_noncritical(self):
        data = example()
        self.assertIs(widen_clearance(data, pose, gap, limit=0), data)
        data['pending'] = ['task']
        self.assertIs(widen_clearance(data, pose, gap, limit=8), data)
        data['pending'] = []
        data['report'] = check_peers(data['paths'], pose, lambda a, b: .02)
        self.assertIs(widen_clearance(data, pose, gap, limit=8), data)

    def test_no_move_when_overlap_is_tight(self):
        data = example()
        data['paths']['right'] = path('rim', [('air', 1.), ('glue', 1.), ('air', 2.)])
        def exact(a, b):
            q = dict([a, b])
            return .008 + .1*((q['left']-.5)**2 + (q['right']-1.5)**2)
        data['report'] = check_peers(data['paths'], pose, exact)
        self.assertIs(widen_clearance(data, pose, exact, limit=16), data)

    def test_adjacent_waits_share_budget_without_merging_events(self):
        data = example()
        data['paths']['left'] = path('part', [
            ('wait', .995), ('wait', .005), ('glue', 1.),
            ('wait', .005), ('wait', .995), ('air', 1.)])
        data['report'] = check_peers(data['paths'], pose, gap)
        out = widen_clearance(data, pose, gap, limit=16)
        self.assertGreater(abs(out['clearance_move']['offset']), .005)
        ev = out['paths']['left']['events']
        self.assertEqual(len(ev), 6)
        for i in [1, 3]:
            self.assertAlmostEqual(ev[i]['end']-ev[i]['start'], .005)
        self.assertEqual(ev[-1]['end'], 4.)

    def test_process_boundary_separates_free_waits(self):
        from glueplan.reservation_blocks import _wait_in_run
        waits = [(0., 2.), (2.1, 2.2), (2.2, 2.21)]
        self.assertEqual(_wait_in_run(waits, before=True), waits[1])
        self.assertEqual(_wait_in_run(waits, before=False), waits[0])
