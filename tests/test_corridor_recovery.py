import unittest
import numpy as np
from glueplan.corridor_recovery import approach_options, detours, projected_trace, splice_cycle


class CorridorTests(unittest.TestCase):
    def test_workpiece_both_sides_and_outside(self):
        from glueplan.corridor_recovery import surface_distance_proxy
        query, pitch = surface_distance_proxy([[0,-1,0],[0,1,0]], pitch_m=.01)
        np.testing.assert_allclose(query([[0,-1,0],[0,1,0]]), 0., atol=1e-8)
        self.assertAlmostEqual(float(query([.11,1,0])), .11, places=7)
        self.assertEqual(pitch, .01)

    def test_spacing_follows_envelope_and_memory_limit(self):
        from glueplan.corridor_recovery import surface_distance_proxy
        query, pitch = surface_distance_proxy([[0,0,0],[6,2,1]], pitch_m=.001,
                                              cell_budget=100000,cap_m=.25)
        self.assertGreater(pitch,.001)
        self.assertEqual(float(query([9,9,9])), .25)
        self.assertLess(float(query([0,0,0])), 1e-7)

    def test_intermediate_knot_preserves_source_order(self):
        task = [[1., 0.], [2., 1.], [3., 0.]]
        for k in range(3):
            m = splice_cycle([[0., 0.]], [[0., 0.], task[k]], task, k)
            np.testing.assert_array_equal(m["process"], task)
            np.testing.assert_array_equal(m["entry"][-1], task[0])
            np.testing.assert_array_equal(m["exit"][0], task[-1])
            np.testing.assert_array_equal(m["entry"][0], m["exit"][-1])
            self.assertEqual(len(m["entry"])+len(m["exit"]), 6)
            self.assertFalse(m["joint_verified"])
            self.assertFalse(m["accepted"])

    def test_no_implicit_axis_jump(self):
        with self.assertRaises(ValueError):
            splice_cycle([[0.]], [[1e-8], [1.]], [[1.], [2.]], 0)
        with self.assertRaises(ValueError):
            splice_cycle([[0.]], [[0.], [1.]], [[1.], [2.]], 1)

    def test_reversed_rail_and_limited_stroke(self):
        def fk(q):
            return q * [-1,1,1], np.broadcast_to(np.diag([-1,1,1]), (len(q),3,3))
        q, err = projected_trace(np.zeros((2,3)), [[-.4,1,.3],[-.9,0,0]],
                                 [[0,.6],[-1,1],[0,1]], fk, [1,.5,.1])
        np.testing.assert_allclose(q[0], [.4,1,.3])
        np.testing.assert_allclose(err, [0.,.3], atol=1e-10)

    def test_bend_is_reproducible_and_avoids_central_disk(self):
        def score(paths):
            t = np.linspace(0,1,31)[:,None]
            points = (1-t)*paths[:, :-1, None] + t*paths[:, 1:, None]
            gap = np.linalg.norm(points,axis=-1).min((1,2))
            return np.maximum(.25-gap,0)*15 + np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(1)
        args = ([[[-1.,0.],[1.,0.]]], [[-1.,1.]]*2, score, [.25,.5])
        for seed in [8,12]:
            def call():
                return detours(*args, rounds=26, size=32, seed=seed)
            links = call()
            np.testing.assert_array_equal(links,call())
            self.assertLess(score(links)[0], 2.2)
            self.assertTrue((np.abs(links)<=1).all())

    def test_second_endpoint_and_midpoint_survive(self):
        anchors = [[0.,0.],[.25,0.]]
        trace = [[.2,1.],[.3,.8],[.6,.9]]
        links = list(approach_options(anchors, trace, [[0,1]]*2,
            lambda paths: np.linalg.norm(paths[:,0]-paths[:,-1],axis=1),
            scale=[.1,.1], separation=[.1,.1], size=16, rounds=3))
        self.assertEqual({k for _,k,_ in links}, {0,1,2})
        for idx,k,p in links:
            np.testing.assert_array_equal(p[0],anchors[idx])
            np.testing.assert_array_equal(p[-1],trace[k])

    def test_empty_or_invalid_candidates(self):
        with self.assertRaises(ValueError):
            detours([[[0],[2]]], [[0,1]], lambda _: None, [.1], rounds=1,size=8,seed=1)
        with self.assertRaises(ValueError):
            detours([[[0],[1]]], [[0,1]], lambda x: np.full(len(x),np.nan), [.1],rounds=1,size=8,seed=1)

