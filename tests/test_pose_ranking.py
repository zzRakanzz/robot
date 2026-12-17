import unittest
import numpy as np
import io
from glueplan.pose_ranking import rank_air_poses

class LocalOrder(unittest.TestCase):
    def test_fallback(self):
        self.assertEqual(rank_air_poses([],[[0]*7,[1]*7],weights=None),[0,1])
        self.assertEqual(rank_air_poses([([1]*7,True)]*20,[[0]*7],weights=None),[0])
    def test_unknown_is_not_negative(self):
        with self.assertRaises(ValueError):rank_air_poses([([0]*7,None)],[[1]*7],weights=None)
    def test_geometry_before_learning(self):
        q=[[0]*7,[1]*7,[2]*7]
        self.assertEqual(rank_air_poses([],q,weights=None,target_gaps=[.5,.1,.1]),[1,2,0])
        for gaps in ([0],[.1,-1,2],[.1,2,float('nan')]):
            with self.assertRaises(ValueError):rank_air_poses([],q,weights=None,target_gaps=gaps)
    def test_near_valid_first(self):
        W=np.zeros((40,1));W[-1]=1
        stream=io.BytesIO()
        np.savez(stream,mu=np.zeros(40),sd=np.ones(40),W=W,B=np.zeros(1),U=np.ones(1),C=np.zeros(1))
        stream.seek(0)
        hist=[([i/20]*7,i>=10)for i in range(20)]
        self.assertEqual(rank_air_poses(hist,[[0]*7,[1]*7,[1]*7],weights=stream),[1,2,0])
        stream.seek(0)
        # Gap ranks [1,2,0] plus learned ranks [2,0,1] give [3,2,1].
        self.assertEqual(rank_air_poses(hist,[[0]*7,[1]*7,[1]*7],weights=stream,target_gaps=[.3,.7,.1]),[2,1,0])
