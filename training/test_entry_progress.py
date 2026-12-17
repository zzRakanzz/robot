import unittest
import numpy as np
import torch
from train_entry_progress import encode,loss,scores

class Entry(unittest.TestCase):
    def test_interrupted_progress_is_lower_bound(self):
        v=torch.tensor([.9,.1,.9],requires_grad=True)
        loss(v,torch.tensor([.4,.4,.4]),torch.tensor([True,True,False])).backward()
        self.assertEqual(v.grad[0],0.)
        self.assertLess(v.grad[1],0.)
        self.assertGreater(v.grad[2],0.)

    def test_labels_and_task_names_are_not_features(self):
        f=dict(joints=[0.]*6,rail_fraction=.5,displacement=[.3,.1,.2],
               tangent_cos=.2,log_ratio=0.,tool_logit=-1.,style_score=-2.)
        np.testing.assert_equal(encode(f),encode(dict(f,task='unseen',event='entry_complete',fraction=1.)))

    def test_skip_unfinished_and_separate_arms(self):
        rows=[dict(task='a',robot=r,event=e) for r,e in [
            ('B','geometry_guided_failure'),('A','entry_complete'),
            ('A','search_pending'),('A','geometry_guided_failure')]]
        result=scores(rows,np.array([.9,.6,1.,.3]))
        self.assertEqual(result['auc'],.5)
        self.assertEqual(result['paired_groups'],1)
        self.assertEqual(result['within_arm_task'],1.)
