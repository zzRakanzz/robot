import unittest
import numpy as np
from glueplan.gap_history import features, probability_clear, rank_shifts


class GapForecast(unittest.TestCase):
    def test_separation_forecast_stops_before_conflict(self):
        samples = []
        def measure(a, qa, b, qb):
            samples.append((qa[0], qb[0]))
            return abs(qa[0]-qb[0])
        path = dict(time_s=[0., 1.], q7=[[0.], [1.]],
                    events=[dict(tool=None, phase='air', start=0., end=1.)])
        paths = {'a': path, 'b': path}
        rank = rank_shifts(np.zeros(81), measure)
        self.assertIsNone(rank(paths, ('a','b'), .64))
        self.assertEqual(rank(paths, ('a','b'), .95), .5)
        np.testing.assert_allclose(np.array(samples)[:, 0], np.arange(6,14)*.05)

    def test_last_state_and_history(self):
        h = np.array([[.02]*8, [.09]*7+[.02]])
        self.assertEqual(features(h).shape, (2,8))
        np.testing.assert_array_equal(features(h,False)[0],features(h,False)[1])
        pred = probability_clear(h,np.ones(81))
        self.assertLess(pred[1],pred[0])
        self.assertTrue(np.all((pred>0)&(pred<1)))
        with self.assertRaises(ValueError):
            features([.01]*7 + [-1.])
        with self.assertRaises(ValueError):
            probability_clear(h,np.zeros(26))
