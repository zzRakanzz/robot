from glueplan.shared_entry import plan_detours
import unittest


class Detours(unittest.TestCase):
    def test_asymmetric(self):
        order, edges, time = plan_detours({'a':(1,2),'b':(4,1),'c':(5,1)},
            {('a','b'):1, ('b','c'):2, ('a','c'):1, ('c','b'):9})
        self.assertEqual((order,edges,time),(('a','b','c'),{('a','b'),('b','c')},5))

    def test_return_if_cheaper(self):
        order, edges, time = plan_detours({'a':(2,1),'b':(3,2)}, {('a','b'):7})
        self.assertEqual((order,edges,time),(('a','b'),set(),8))

    def test_single(self):
        self.assertEqual(plan_detours({'x':(3,2)},{}),(('x',),set(),5))

    def test_empty(self):
        self.assertEqual(plan_detours({},{}),((),set(),0))

    def test_bad_transfer(self):
        with self.assertRaises(ValueError):
            plan_detours({'a':(2,1),'b':(3,2)}, {('a','b'):float('nan')})
