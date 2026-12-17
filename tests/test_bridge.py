import unittest
import numpy as np
from glueplan.bridge import staged_bridges


class Bridge(unittest.TestCase):
    def test_separate_motion(self):
        bounds=np.tile([0.,1.],(7,1))
        rows=list(staged_bridges(np.zeros(7),np.ones(7),bounds))
        self.assertTrue(any(np.array_equal(x,[1,0,0,0,0,0,0])for x in rows))
        self.assertEqual(len(rows),len(set(map(tuple,rows))))
        self.assertTrue(np.all((np.asarray(rows)>=0)&(np.asarray(rows)<=1)))

    def test_custom_groups(self):
        rows=list(staged_bridges([0,0],[1,1],[[0,1],[0,1]],group_ends=(1,2)))
        self.assertTrue(any(np.array_equal(x,[0,1])for x in rows))

    def test_fixed(self):
        self.assertFalse(list(staged_bridges([0]*7,[0]*7,[[0,1]]*7)))

    def test_invalid_endpoint(self):
        with self.assertRaises(ValueError):
            list(staged_bridges([0]*7,[2]*7,[[0,1]]*7))
