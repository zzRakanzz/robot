import unittest
from copy import deepcopy
from test_passage import excursion
from offsets import releases


def pose(r,x):
    return x[0]


class Releases(unittest.TestCase):
    def setUp(self):
        self.paths={r:excursion(r,2) for r in ('left','right')}

    def test_same_order_same_points_and_no_overlap(self):
        old=deepcopy(self.paths)
        def gap(x,y):return 0. if min(x,y)>0 else .02
        res=releases(self.paths,pose,gap,step_s=2.5,subdivisions=8)
        self.assertTrue(res['report']['passed'])
        self.assertEqual(sorted(res['starts'].values()),[0,5])
        self.assertEqual(self.paths,old)
        for r,path in res['paths'].items():
            i=int(res['starts'][r]>0)
            self.assertEqual(path['q7'][i:],old[r]['q7'])
            self.assertEqual(path['time_s'][i:],[s+res['starts'][r]for s in old[r]['time_s']])

    def test_fine_check_rejects_one_missed_conflict(self):
        def h(x,y):return 0. if abs(x-5.5)<.001 and abs(y-5.5)<.001 else .02
        res=releases(self.paths,pose,h,step_s=1,subdivisions=1)
        self.assertEqual(res['rounds'],2)
        self.assertEqual(res['excluded'][0]['ticks'],0)
        self.assertEqual(res['report']['makespan_s'],6.)
        self.assertEqual(res['report']['passed'],True)
        self.assertIsNone(releases(self.paths,pose,h,step_s=1,subdivisions=1,attempts=1))

    def test_bad_park_and_overlapping_idle_arms(self):
        self.assertIsNone(releases(self.paths,pose,lambda x,y:0.))
        self.paths['left']['q7'][-1][0]=1.
        with self.assertRaises(ValueError):
            releases(self.paths,pose,lambda x,y:.2)

    def test_stagger_more_than_two_arms(self):
        paths={k:excursion(k,2)for k in ('a','b','c','d')}
        res=releases(paths,pose,lambda x,y:0. if x>0 and y>0 else .02,step_s=5)
        self.assertEqual(sorted(res['starts'].values()),[0,5,10,15])
        self.assertEqual(len(res['report']['checks']),6)
        self.assertEqual(res['report']['makespan_s'],20.)
