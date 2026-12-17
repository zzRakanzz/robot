import unittest
import numpy as np
from train_expansion import train
from study_blocked_pose import probabilities
from glueplan.body_field import predict

class TestTraining(unittest.TestCase):
    def test_batch_matches_a_mean_of_independent_training_runs(self):
        X=np.random.default_rng(55).normal(size=(40,16)); y=X[:,2]>0
        model=train(X[:32],y[:32])
        pred=predict(X[32:],tuple(model.values()))
        expected=np.mean([probabilities(X[:32],y[:32],X[32:],seed=i)for i in range(1614,1619)],0)
        np.testing.assert_allclose(pred,expected,rtol=1.e-10)

    def test_missing_negative_or_invalid_pose(self):
        x=np.zeros((5,16))
        with self.assertRaises(ValueError):train(x,np.ones(5))
        x[3,2]=np.nan
        with self.assertRaises(ValueError):train(x,np.arange(5)%2)
        with self.assertRaises(ValueError):train(x[:,:10],np.arange(5)%2)
