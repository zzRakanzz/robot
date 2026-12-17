import unittest
import numpy as np
from evaluate_entry_residual import groups,rank,scores


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.a=dict(task='A',group='north',split='evaluation',event='entry_complete',robot='r')
        self.b=dict(self.a,task='B',group='south',event='geometry_guided_failure')

    def test_exclude_old_tasks_and_neighbors(self):
        sub=groups([self.a],[self.a,self.b,dict(self.a,task='C'),dict(self.a,group='other')])
        self.assertEqual(sub['unseen'],[self.b])
        self.assertEqual(len(sub['expanded']),4)

    def test_no_split_changes_or_unknown_labels(self):
        for row in (dict(self.a,split='train'),dict(self.a,task='D',split='validation'),
                    dict(self.a,event='cancelled')):
            with self.assertRaises(ValueError):
                groups([self.a],[row])

    def test_distance_order_and_pending_exclusion(self):
        features=dict(joints=[0.]*6,rail_fraction=.4,tool_logit=.2,style_score=-.5,
                      log_ratio=.5,tangent_cos=.5)
        rows=[dict(r,features=dict(features,displacement=[d,0.,0.])) for r,d in
              [(self.a,.1),(self.b,.2),(dict(self.b,event='search_pending'),.01)]]
        weights={'0.weight':np.zeros((8,20)),'0.bias':np.zeros(8),'2.weight':np.zeros((2,8)),
                 '2.bias':np.zeros(2),'mean':np.zeros(20),'scale':np.ones(20),'center':.1}
        dist,net=rank(rows,weights)
        self.assertEqual(scores(rows,net)['auc'],1.)
        np.testing.assert_array_equal(np.argsort(dist),np.argsort(net))
