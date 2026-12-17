"""A planar workpiece makes the minimum over a rotated box analytic."""
import unittest
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
import numpy as np
from glueplan.motion_bounds import MotionBounds


@dataclass
class Pose:
    parts:tuple


class Plane:
    def __init__(self,geometry,cap):
        self.geometry=geometry
        self.cap=cap
        self.calls=0

    def clearance(self,pose):
        self.calls+=1
        d=self.cap
        for p in pose.parts:
            vertices=np.array(list(product(*zip(p.part.lo,p.part.hi))))
            d=min(d,float((vertices@p.transform[0,:3]+p.transform[0,3]).min()))
        if d<=0:return 0.,None,'surface_contact'
        return d,None,'separated'


class TestMotionBounds(unittest.TestCase):
    def setUp(self):
        self.narrow=Plane(object(),.0022)
        self.wide=Plane(self.narrow.geometry,.014)
        self.query=MotionBounds(self.narrow,self.wide,2.e-6)
        self.shape=SimpleNamespace(lo=[0.,-.12,-.01],hi=[.02,.12,.01])

    def placed(self,x,angle=0.,name='wrist',shape=None):
        T=np.eye(4)
        c,s=np.cos(angle),np.sin(angle)
        T[:2,:2]=[[c,-s],[s,c]]
        T[0,3]=x
        return SimpleNamespace(part=shape or self.shape,transform=T,name=name)

    def test_accumulation_relative_to_actual_measurement(self):
        for x in (.015,.010,.006,.003,.0019,.001,.0001,-.001):
            p=Pose((self.placed(x),))
            self.assertEqual(self.query.clearance(p),Plane(None,.0022).clearance(p))
        self.assertEqual(self.query.skipped,2)
        self.assertGreater(self.narrow.calls,1)

    def test_rotation_changes_clearance_even_if_origin_does_not_move(self):
        self.query.clearance(Pose((self.placed(.015),)))
        self.assertEqual(self.query.clearance(Pose((self.placed(.015,.18),)))[0],0.)

    def test_part_identity_and_station(self):
        self.query.clearance(Pose((self.placed(.015),)))
        larger=SimpleNamespace(lo=[-.02,-.12,-.01],hi=[.02,.12,.01])
        p=Pose((self.placed(.015,shape=larger),self.placed(.10,name='base')))
        self.assertEqual(self.query.clearance(p)[0],0.)
        with self.assertRaises(ValueError):MotionBounds(self.narrow,Plane(object(),.014),2.e-6)

    def test_random_small_steps_and_door_offsets(self):
        rng=np.random.default_rng(82)
        baseline=Plane(None,.0022)
        for i in range(180):
            x=.028+.02*np.cos(i/13)
            angle=rng.normal(.065,.02)
            for dx in (0.,-.001,.001):
                p=Pose((self.placed(x+dx,angle),self.placed(.09+dx,-angle,'arm')))
                self.assertEqual(self.query.clearance(p),baseline.clearance(p))
        self.assertGreater(self.query.skipped,540)
