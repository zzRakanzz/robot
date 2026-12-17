import unittest
from types import SimpleNamespace
import numpy as np
import torch
from train_wait_sites import partitions,Model,metrics
from wait_site import Envelope,observe,score


class SiteRanker(unittest.TestCase):
    def test_task_split_excludes_overlapping_motion(self):
        tasks=['a','b','a','c','d','e','f','c','g']
        a,b=partitions(tasks,['a','f'])
        self.assertFalse((a & b).any())
        self.assertEqual(set(np.array(tasks)[a|b]),set('bcdeg'))
        self.assertFalse(set(np.array(tasks)[a]) & set(np.array(tasks)[b]))
        with self.assertRaises(ValueError):
            partitions(['a','b'],['b'])

    def test_group_with_no_clear_does_not_count_as_success(self):
        s=np.array([[2.,1.],[2.,3.]])
        labels=np.array([[True,True],[False,False]])
        self.assertIsNone(metrics(s,labels)['mean_trials'])
        labels[0,1]=False
        self.assertEqual(metrics(s,labels)['first_clear'],1)

    def test_shape_features_rigid_motion_and_order(self):
        rng=np.random.default_rng(311)
        parts=[SimpleNamespace(mesh=(rng.normal(size=(96,3))*.02,))]
        e=Envelope(parts)
        def state(point,frame):
            p=np.eye(4)
            p[:3,3]=point
            return e.place(SimpleNamespace(parts=[SimpleNamespace(transform=frame@p)]))
        def values(t):
            a,b=state([0.,0.,0.],t),state([.1,.02,-.03],t)
            direct=observe(e,e,a,b)
            np.testing.assert_allclose(direct,observe(e,e,b,a),atol=1.e-6)
            return direct
        x=np.eye(4)
        y=x.copy()
        y[:2,:2]=[[0.,-1.],[1.,0.]]
        y[:3,3]=[1.,-2.,.7]
        np.testing.assert_allclose(values(x),values(y),atol=1.e-6)

    def test_numpy_inference_matches_convolution(self):
        model=Model()
        w={k:v.detach().numpy() for k,v in model.state_dict().items()}
        w.update(mu=np.zeros(12,np.float32),sd=np.ones(12,np.float32))
        x=np.random.default_rng(4).normal(size=(3,5,7,12)).astype('f')
        out=score(w,x)
        expected=model(torch.from_numpy(x).flatten(0,1)).amax(1).reshape(3,5)
        np.testing.assert_allclose(out,expected.detach().numpy(),atol=1.e-6)

