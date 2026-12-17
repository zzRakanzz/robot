import json
import unittest

import numpy as np
from glueplan.connection_rank import _fit, descriptors, observe, rank


class RankTests(unittest.TestCase):
    def setUp(self):
        _fit.cache_clear()
        self.samples = [[i/30, i%4, i%5, i%2] for i in range(71)]
        self.inputs = {'a':[.5,1.,2.], 'b':[.1,2.,4.]}

    def test_invariant_to_ids_and_reflection(self):
        p = {'a':[[0,0,0],[1,0,0]],'b':[[2,1,0],[3,1,0]]}
        q = {'x':[[5,2,1],[4,2,1]],'y':[[2,3,1],[3,3,1]]}
        np.testing.assert_allclose(descriptors(p,{'a'},['b'])['b'],
                                   descriptors(q,{'x'},['y'])['y'])

    def test_refit_and_restart(self):
        value = rank(self.samples[:40], self.inputs)
        self.assertEqual(value,rank(self.samples[:70],self.inputs))
        self.assertNotEqual(value,rank(self.samples[:70],dict(self.inputs,a=[1,1,1])))
        self.assertEqual(_fit.cache_info().misses,1)
        final = rank(self.samples,self.inputs)
        self.assertEqual(_fit.cache_info().misses,2)
        _fit.cache_clear()
        self.assertEqual(final,rank(json.loads(json.dumps(self.samples)),self.inputs))
        self.samples[0][-1] = 1
        self.assertNotEqual(final,rank(self.samples,self.inputs))

    def test_near_ends_do_not_conceal_a_remote_bend(self):
        p={'known':[[0,0,0],[1,0,0]],
           'arch':[[0,0,0],[.5,.8,0],[1,0,0]]}
        v=descriptors(p,{'known'},['arch'])['arch']
        np.testing.assert_allclose(np.expm1(v[1:])*.05,[0.,.8],atol=1e-12)

    def test_midspan_crossing_uses_both_curves_and_only_connected_points(self):
        p={'a':[[0,-.4,0],[0,.4,0]],
           'b':[[-.6,0,0],[.6,0,0]],
           'future':[[-.6,0,0],[.6,0,0]]}
        v=descriptors(p,{'a'},['b'])['b']
        np.testing.assert_allclose(np.expm1(v)*.05,[1.2,0.,.6],atol=1e-12)
        self.assertEqual(v,descriptors(dict(p,future=[[0,0,0]]),{'a'},['b'])['b'])

    def test_repeated_point_and_initial_state(self):
        p={'a':[[0,0,0],[0,0,0]],'b':[[.1,0,0]]}
        for connected,gap in [(set(),5.),({'a'},.1)]:
            v=descriptors(p,connected,['b'])['b']
            np.testing.assert_allclose(np.expm1(v)*.05,[0.,gap,gap])

    def test_warmup_and_observation(self):
        self.assertEqual(rank(self.samples[:39],self.inputs),{})
        self.assertEqual(rank(self.samples[:1]*40,self.inputs),{})
        prev = dict(first_attempt_features=[1.,2.,3.],selected_task_id='b')
        self.assertEqual(observe(prev,{'a'}),[[1.,2.,3.,0]])
        self.assertEqual(observe(prev,{'b'}),[[1.,2.,3.,1]])
        self.assertEqual(observe(dict(first_attempt_samples=self.samples),set()),self.samples)
