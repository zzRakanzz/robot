import unittest
import numpy as np
from glueplan.block_retiming import block_moves, retime_block, refine_blocks
from glueplan.reservation_alignment import active


def score(processes):
    runs = list(active(processes))
    return tuple(sum(b-a for a,b,count in runs if count >= level)
                 for level in range(len(processes),1,-1))


class BlockRetimingTests(unittest.TestCase):
    def test_changed_transfer_and_process_boundaries(self):
        t = np.array([0., 1., 4., 4.1, 5., 6., 7., 8., 10.])
        fastest = np.array([0., 1., 2., 2.1, 3., 4., 5., 6., 7.])
        intervals = [(2,4),(5,6)]
        a = retime_block(t, fastest, intervals, 8, dict(start=0,stop=2,shift_s=-1.5))
        np.testing.assert_allclose(a[2:7],t[2:7]-1.5)
        self.assertEqual(a[-1],t[-1])
        self.assertTrue(np.all(np.diff(a) >= np.diff(fastest)-1e-12))
        with self.assertRaises(ValueError):
            retime_block(t, fastest, intervals, 8, dict(start=0,stop=2,shift_s=-2.1))

    def test_variable_fleet_and_local_screen(self):
        for size in (2,3,4,7):
            actors = list(range(size))
            clock = {k:np.array([0.,2.,3.,7.]) for k in actors}
            clock[0] = np.array([0.,4.,5.,7.])
            fastest = {k:np.array([0.,2.,3.,5.]) for k in actors}
            def trial(check):
                return refine_blocks(clock,fastest,{k:[(1,2)] for k in actors},
                                     {k:3 for k in actors}, screen=check,
                                     max_shift_s=3.,max_rounds=3,reserve_s=.05)
            blocked = trial(lambda *args:False)
            self.assertEqual(blocked['applied'],[])
            self.assertGreater(len(blocked['rejected']),0)
            self.assertEqual(blocked['overlap_s'][size],0.)
            result = trial(lambda *args:True)
            self.assertGreaterEqual(result['overlap_s'][size],.949999)
            self.assertFalse(result['accepted'] or result['joint_verified'])
            self.assertTrue(all(row[-1] == 7 for row in result['clocks'].values()))
            self.assertEqual(clock[0][1],4.)
            with self.assertRaises(TypeError):
                trial(lambda *args:'unverified')

    def test_exhaustive_integer_comparison(self):
        rng = np.random.default_rng(73061)
        for n in (2,3,4,5):
            for _ in range(12):
                rows = {k:[(a,a+2) for a in (np.arange(3)*5+2+rng.integers(0,3,3)).tolist()]
                        for k in range(n)}
                slack = {k:[1,1,1,1] for k in rows}
                before = score(rows)
                possible = []
                for r, runs in rows.items():
                    for i in range(3):
                        for j in range(i+1,4):
                            for delta in (-1,1):
                                changed = list(runs)
                                changed[i:j] = [(a+delta,b+delta) for a,b in runs[i:j]]
                                gain = tuple(a-b for a,b in zip(score({**rows,r:changed}),before))
                                if gain[0] > 0:
                                    possible.append(gain)
                proposals = block_moves(rows,slack,max_shift_s=1.)
                self.assertEqual(bool(proposals),bool(possible))
                if proposals:
                    self.assertEqual(proposals[0]['gain_s'],max(possible))

    def test_idle_peer_and_invalid_input(self):
        self.assertEqual(block_moves({'A':[(2,3)],'B':[]},{'A':[1,1],'B':[0]},max_shift_s=2.),[])
        for bad in ([3.,0.],[0.],[-1.,1.],[0.,np.nan]):
            with self.assertRaises(ValueError):
                block_moves({'A':[(2,3)],'B':[(1,2)]},{'A':bad,'B':[1,1]},max_shift_s=2.)

