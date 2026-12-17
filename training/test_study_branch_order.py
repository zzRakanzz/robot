import unittest
import numpy as np
from study_branch_order import PoseOrder, query_order
from train_expansion import train
from glueplan.body_field import predict


class TestBranchOrder(unittest.TestCase):
    def test_hidden_features_cannot_change_either_side_of_the_split(self):
        rows = np.random.default_rng(5).normal(size=(80,16))
        labels = rows[:57,2] > 0
        for n in (10, 13):
            changed = rows.copy()
            changed[:, n:] *= -1000
            a = PoseOrder(rows[:57], labels, visible=n)
            b = PoseOrder(changed[:57], labels, visible=n)
            for x, y in zip(a.weights, b.weights):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(a.scores(rows[57:]), b.scores(changed[57:]))
        self.assertFalse(np.all(rows == changed))

    def test_full_order_reproduces_deployed_score(self):
        x = np.random.default_rng(9).normal(size=(36,16))
        y = x[:28,0] > 0
        a = PoseOrder(x[:28], y)
        z = tuple(train(x[:28], y).values())
        np.testing.assert_array_equal(a.scores(x[28:]), predict(x[28:], z))

    def test_branch_priority_order_and_ties(self):
        s = [[], [.3,.7], [], [.9,.3,.8], []]
        self.assertEqual(list(query_order(s)), [(3,0),(3,2),(1,1),(1,0),(3,1)])
        self.assertEqual(list(query_order(s, pool=False)), [(1,1),(1,0),(3,0),(3,2),(3,1)])
        self.assertEqual(list(query_order([[],[]])), [])
        self.assertEqual(list(query_order([])), [])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            list(query_order([[.5], [np.nan]]))
        with self.assertRaises(ValueError):
            PoseOrder([], [], visible=8)
