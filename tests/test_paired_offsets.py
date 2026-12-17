import unittest
from copy import deepcopy
from itertools import product

from glueplan.paired_offsets import (
    _layers, _responses, movable, opportunities, runs, shifts,
)
from glueplan.launch_alignment import overlap


def path(*parts):
    times = [0.]
    events = []
    q = [[0.]]
    for phase, seconds, *task in parts:
        start = times[-1]
        times.append(start + seconds)
        events.append(dict(start=start, end=times[-1], phase=phase,
                           task=task[0] if task else None))
        q.append([q[-1][0] + (phase != 'wait')])
    return dict(time_s=times, events=events, q7=q)


class TestPairedOffsets(unittest.TestCase):
    def setUp(self):
        self.a = path(('glue', 1, 'bead'), ('wait', 1), ('wait', 2), ('air', 2),
                      ('glue', 1), ('wait', 1, 'fixed'), ('wait', 2), ('glue', 2))
        self.b = path(('wait', 2), ('glue', 2), ('wait', 2), ('glue', 2))
        self.paths = {'A': self.a, 'B': self.b, 'C': path(('glue', 13))}

    def test_adjacent_waits_and_fixed_prefix(self):
        self.assertEqual(movable(self.paths), ['A', 'B'])
        blocks = runs(self.a, 13.)
        self.assertEqual([s[:4] for s in blocks],
                         [(1., 4., 8., [(6., 7.)]), (8., 10., 12., [(10., 12.)])])
        before = deepcopy(self.paths)
        q = shifts(self.paths, ('A', 'B'), ((-1.5, .5), (0., 0.)))
        self.assertEqual(self.paths, before)
        self.assertIs(q['C'], self.paths['C'])
        self.assertIs(q['A']['q7'], self.a['q7'])
        self.assertEqual(q['A']['time_s'], [0., 1., 1.5, 2.5, 4.5, 5.5, 6.5, 10.5, 12.5])
        self.assertEqual(q['A']['events'][5]['task'], 'fixed')

    def test_terminal_hold_is_not_future_motion_slack(self):
        self.paths['A'] = path(('wait', 2), ('air', 3), ('wait', 6))
        self.assertEqual(runs(self.paths['A'], 13.)[0][-1], 2.)
        with self.assertRaises(ValueError):
            shifts(self.paths, ('A', 'B'), ((3.,), (0., 0.)))

    def test_invalid_offsets_and_motion_inside_wait(self):
        for xs in [(-3., 0.), (1., -1.), (0., 1.01), (float('nan'), 0.), (0.,)]:
            with self.assertRaises(ValueError):
                shifts(self.paths, ('A', 'B'), (xs, (0., 0.)))
        with self.assertRaises(ValueError):
            opportunities(self.paths, ('A', 'A'))
        with self.assertRaises(ValueError):
            opportunities(self.paths, ('A', 'B'), step=.5, res=.3)
        self.a['q7'][2][0] = 3.
        with self.assertRaises(ValueError):
            runs(self.a, 13.)

    def test_prefix_optimum_against_all_small_schedules(self):
        # Each terminal displacement should yield a single best predecessor.
        seq = runs(self.a, 13.)
        layers = list(_layers(seq, (1 << 13) - 1, 1., 1., 1))
        mask = 0b0011010001101
        rows = _responses(mask, 1, seq, layers, 1.)
        expected = {}
        for i, j in product(*layers):
            if i - j >= 2:
                continue
            score = (mask & (1 | layers[0][i] | layers[1][j])).bit_count()
            expected[j] = max(expected.get(j, (-1, 0)), (score, -abs(i)-abs(j)))
        self.assertEqual({j: (score, -cost) for j, score, cost, xs in rows}, expected)

    def test_common_score_and_horizon_for_every_proposal(self):
        moves = opportunities(self.paths, ('A', 'B'), step=1., res=1.)
        self.assertGreater(moves[0][1], overlap(self.paths)[0])
        for cuts, seconds in moves:
            p = shifts(self.paths, ('A', 'B'), cuts)
            self.assertEqual(overlap(p)[0], seconds)
            self.assertLessEqual(max(v['time_s'][-1] for v in p.values()), 13.)
            scores = [
                e['end'] - e['start'] for v in p.values() for e in v['events']
                if e['phase'] == 'glue'
            ]
            self.assertEqual(scores, [1., 1., 2., 2., 2., 13.])

    def test_long_clock_uses_bounded_projection(self):
        paths = {'A': self.a, 'B': self.b, 'C': path(('glue', 10**8))}
        candidates = opportunities(paths, ('B', 'A'), keep=2)
        self.assertLessEqual(len(candidates), 2*2*1536)
        self.assertEqual(opportunities(paths, ('A', 'C')), [])

