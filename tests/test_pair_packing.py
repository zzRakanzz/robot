import unittest
from glueplan.pack_pair import pack_pair
from glueplan.align_blocks import defer_prefix


class PairPacking(unittest.TestCase):
    def setUp(self):
        self.p=dict(q7=[[0],[0],[1],[1],[2],[3],[0]],time_s=[0,2,3,6,9,10,13])
        self.p['events']=[dict(start=a,end=b,phase=k,task=k,tool='tip') for a,b,k in
            zip(self.p['time_s'],self.p['time_s'][1:],['wait','glue','wait','air','glue','exit'])]

    def test_pair_restores_suffix(self):
        p=pack_pair(self.p,1,4,1,lambda *a:1.)
        self.assertEqual(p['time_s'],[0,1,2,3,4,10,13])
        self.assertEqual([x['phase'] for x in p['events']],['wait','glue','air','glue','wait','exit'])
        self.assertEqual(p['q7'],[[0],[0],[1],[2],[3],[3],[0]])
        self.assertIsNone(pack_pair(self.p,1,4,3,lambda *a:1.))
        self.p['q7'][3]=[10]
        with self.assertRaises(ValueError):pack_pair(self.p,1,4,1,lambda *a:1.)

    def test_later_launch(self):
        duration=lambda *a:1.
        self.assertEqual(defer_prefix(self.p,2,duration)['time_s'],[0,4,5,8,11,12,13])
        self.assertIsNone(defer_prefix(self.p,3,duration))
