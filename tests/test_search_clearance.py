from dataclasses import dataclass
from types import SimpleNamespace
import unittest
import numpy as np
from glueplan.search_clearance import search_clearance


@dataclass
class Arm:
    base_zero: np.ndarray


@dataclass
class Pose:
    parts: tuple


class TestSearchClearance(unittest.TestCase):
    def setUp(self):
        self.base = Arm(np.eye(4))
        self.calls = []
        self.own = .0012
        self.answers = []
        def pose(arm,q):
            return Pose(tuple(SimpleNamespace(name=n) for n in ('base','wrist')))
        def check(p):
            self.calls.append([x.name for x in p.parts])
            return self.answers.pop(0), ('wrist','door'), 'separated'
        self.geometry = SimpleNamespace(pose=pose,self_clearance=lambda p,cap_m: SimpleNamespace(distance_m=self.own))
        geo = SimpleNamespace(ensure_body=lambda:None,arm=lambda r,t:self.base,
            geometry=self.geometry,full_geometry=self.geometry,body=SimpleNamespace(clearance=check))
        self.query = search_clearance(geo)

    def test_first_hit_reorders_without_excluding(self):
        self.answers=[0.,.0022]
        self.assertEqual(self.query('a','0',[]),-1.)
        self.assertAlmostEqual(self.query('a','0',[]),.0012)
        self.assertEqual(self.calls,[['base','wrist'],['wrist','base']])

    def test_check_both_offsets_near_threshold(self):
        self.answers=[.0018,.0011,.0009,.0012,.0011,.00105]
        self.assertEqual(self.query('a','0',[]),-1.)
        self.assertEqual(self.query('a','0',[]),.00105)
        self.assertEqual(len(self.calls),6)
        np.testing.assert_array_equal(self.base.base_zero,np.eye(4))

    def test_only_dense_runs_use_part_displacement_bounds(self):
        geo=SimpleNamespace(ensure_body=lambda:None,arm=lambda r,t:self.base,
            geometry=self.geometry,full_geometry=self.geometry,
            body=SimpleNamespace(clearance=lambda pose:(.0022,None,'separated')))
        selected=[]
        def dense(pose):
            selected.append(1)
            return .0022,None,'separated'
        check=search_clearance(geo,body=SimpleNamespace(clearance=dense))
        q=np.zeros(7)
        for i in range(5):
            q[0]+=.001
            check('a','0',q)
        self.assertEqual(len(selected),2)
        q[1]+=.02
        check('a','0',q)
        check('b','0',q)
        check('a','0',q)
        self.assertEqual(len(selected),2)

    def test_self_rejection(self):
        self.own=.0009
        self.assertEqual(self.query('a','0',[]),-1.)
        self.assertFalse(self.calls)
