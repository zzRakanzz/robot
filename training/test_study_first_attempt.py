import unittest
import numpy as np
from study_first_attempt import folds,metrics,predict

class FirstAttempt(unittest.TestCase):
    def test_no_mirror_or_neighbor_crosses_the_split(self):
        rows=[dict(family=str(i%11),xmin=i*.1,xmax=i*.1+.075)for i in range(20)]
        seen=[]
        for train,test in folds(rows):
            seen.extend(test)
            for i in train:
                for j in test:
                    self.assertNotEqual(rows[i]['family'],rows[j]['family'])
                    self.assertGreater(abs(i-j),1)
        self.assertEqual(sorted(seen),list(range(20)))

    def test_tied_ranking_has_chance_auc_and_fractional_credit(self):
        v=metrics([1,0,1,0],[.5]*4)
        self.assertEqual((v['auc'],v['brier'],v['hits']),(.5,.25,.5))
        self.assertIsNone(metrics([0,0],[.5,.5])['auc'])

    def test_unseen_labels_cannot_change_fit_and_geometry_ignores_auxiliary_labels(self):
        rows=[dict(x=[i,2-i],nozzle=str(i%3),turn=i%2,y=int(i>2),ys=i%2)for i in range(6)]
        def run(r,t):
            return predict(r,[[1,0],[2,1]],nozzle=t,turn=t,seed=2)
        np.testing.assert_allclose(run(rows,True),run([dict(r,ys=1-r['ys']) for r in rows],True))
        np.testing.assert_allclose(run(rows,False),run([dict(r,turn=1-r['turn'],nozzle='a')for r in rows],False))
