import copy
from types import SimpleNamespace
import unittest

import numpy as np
from glueplan.opening_sweep import sweep_entry, sweep_segments, body_sweep_entry


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.arm=SimpleNamespace(
            rail_sign=1.,axis_bounds=[[-.8,.9]]+[[-3.,3.]]*6,
            base_zero=np.eye(4), pivots=[np.zeros(3) for _ in range(5)])
        def transforms(q):
            frames=[np.eye(4) for _ in range(5)]
            for i in (3,4):
                frames[i][:3,3]=[self.arm.rail_sign*q[0],2*i-7,0.]
            return frames
        self.arm.transforms=transforms
        seq=[[0.,1.6,.1,0.,0.,0.,0.]]+[[v,1.5-4*v,0.,0.,0.,0.,0.] for v in np.linspace(0,.25,7)]
        self.path=dict(q7=seq,time_s=list(range(8)),events=[dict(phase='air',start=0,end=7)])
        self.modes=[dict(tool='tool',task='example',process=dict(
            q7=[[.49,.4,0.,0.,0.,0.,0.],[.55,.3,0.,0.,0.,0.,0.]],source_u=[0.,1.]))]

    def test_direction_and_limits(self):
        old=copy.deepcopy(self.path)
        for sign in (-1.,1.):
            self.arm.rail_sign=sign
            self.arm.base_zero[1,3]=sign*2
            body=SimpleNamespace(vertices=np.array([[0.,-.9,0.],[0.,.9,0.]]))
            geo=SimpleNamespace(ensure_body=lambda:None,full_geometry=SimpleNamespace(vehicle=[body]))
            hit,calls=body_sweep_entry(self.path,self.modes,self.arm,lambda q:.005,geo,500,.001)
            self.assertAlmostEqual(hit['rail_offset_m'],.3)
            self.assertEqual(hit['bridge']['index'],0)
            self.assertEqual(hit['calls'],calls)
            self.assertTrue(all(-.8<=q[0]<=.9 for q in hit['bridge']['via']))
        self.assertEqual(old,self.path)

    def test_budget_is_shared(self):
        seen=[]
        hit,calls=sweep_entry(self.path,self.modes,self.arm,lambda q:seen.append(q) or .003,
                              plane_y=.2,budget=3)
        self.assertIsNone(hit)
        self.assertEqual(calls,len(seen))
        self.assertEqual(calls,3)

    def test_blocked_or_outside(self):
        for plane in (0.,1.1):
            hit,n=sweep_entry(self.path,self.modes,self.arm,lambda q:.0001,plane_y=plane,budget=100)
            self.assertIsNone(hit)
            self.assertEqual(n>0,plane==0.)

    def test_ignore_glue_and_stationary_carriage(self):
        self.path['events'][0]['phase']='glue'
        self.assertFalse(list(sweep_segments(self.path)))
        self.path['events'][0]['phase']='exit'
        for q in self.path['q7']:
            q[0]=.1
        self.assertFalse(list(sweep_segments(self.path)))

