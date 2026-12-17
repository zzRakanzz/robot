import unittest

import numpy as np
from glueplan.corridor_recovery import repair_reserved_entry
from glueplan.corridor_recovery import rail_shortcuts


class RailShortcutTest(unittest.TestCase):
    def test_nonzero_axis_index_and_mirrored_exit(self):
        q=np.array([[i,v]for i,v in enumerate([1.,0.,1.,2.,2.,1.,0.,1.])])
        before=q.copy()
        for rev, changed in ((False,[0,1]),(True,[5,6])):
            trials=list(rail_shortcuts(q,[0,0,0,1,0,0,0,0],(0.,2.),rail_index=1,
                                       exit_leg=rev,fractions=(.25,1.)))
            self.assertEqual([t['saved_m'] for t in trials],[2.,.5])
            self.assertEqual(trials[0]['changed_edges'].tolist(),changed)
            np.testing.assert_array_equal(trials[0]['axes'][3:5],q[3:5])
            np.testing.assert_array_equal(trials[0]['axes'][:,0],q[:,0])
            self.assertFalse(trials[0]['joint_verified'] or trials[0]['accepted'])
        np.testing.assert_array_equal(q,before)

    def test_disjoint_bounds_are_not_translated(self):
        with self.assertRaises(ValueError):
            list(rail_shortcuts([[2.],[1.],[2.],[2.]],[0,0,1,0],(1.2,3.2)))

    def test_skip_monotone_and_empty_process(self):
        self.assertEqual(list(rail_shortcuts([[1.],[2.],[3.]],[0,1,0],(1.,3.))),[])
        self.assertEqual(list(rail_shortcuts([[1.],[2.],[1.]],[0,0,0],(1.,3.))),[])

    def test_no_changes_across_dispense(self):
        q=np.asarray([[0.,0.],[0.,1.],[1.,1.],[-1.,0.],[0.,0.]])
        for side in (False,True):
            self.assertEqual(list(rail_shortcuts(q,[1,0,0,1,0],(-1.,1.),exit_leg=side)),[])

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            list(rail_shortcuts([[0.],[1.],[0.]],[0,1,0],(0.,1.),fractions=[1.1]))


class ReservedEntryTest(unittest.TestCase):
    def solve(self, verify, *, edge=None, gun=None, bounds=None, window=(2.2, 2.7)):
        return repair_reserved_entry(
            [0, 1, 2, 3], [[0, 0], [1, 1], [2, 0], [3, 1]],
            [False]*4 if gun is None else gun, window,
            [[0, 3], [0, 1]] if bounds is None else bounds,
            edge or (lambda x, y: ([0, .4, .8], [x, (x+y)/2, y])),
            verify, margins=[.4, .5, 1.3])

    def test_retry_at_earlier_knot_and_check_prefix(self):
        seen = []
        def review(t, q):
            self.assertEqual(t[0], 0)
            np.testing.assert_array_equal(q[0], [0, 0])
            np.testing.assert_array_equal(q[-1], [3, 1])
            seen.append(len(q))
            return len(seen) == 2
        result = self.solve(review)
        self.assertEqual(seen, [5, 4])
        self.assertEqual(result['start_index'], 1)
        self.assertAlmostEqual(result['duration_change_s'], -1.2)
        self.assertFalse(result['accepted'])
        self.assertFalse(result['joint_verified'])

    def test_rejected_geometry_and_rail_crossing(self):
        self.assertIsNone(self.solve(lambda *_: False))
        self.assertIsNone(self.solve(lambda *_: True,
            edge=lambda x,y: ([0, .4, .8], [x, [3.1, .1], y])))

    def test_process_or_impossible_window(self):
        with self.assertRaises(ValueError):
            self.solve(lambda *_: True, gun=[False, True, False, False])
        with self.assertRaises(ValueError):
            self.solve(lambda *_: True, window=(1, 3))

    def test_broken_link(self):
        with self.assertRaises(ValueError):
            self.solve(lambda *_: True, edge=lambda x,y: ([0, 1], [x, x]))

