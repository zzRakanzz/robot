import unittest
from types import SimpleNamespace
import numpy as np
from glueplan.wrist_directions import wrist_directions, screen_stroke


class TestDirections(unittest.TestCase):
    def setUp(self):
        self.arm=SimpleNamespace(physical_tip=np.array([.02,0.,.03]),virtual_extension_m=.05,
            spray_axis=np.array([0.,0.,1.]),mount=np.eye(4),pivots=[[0.,0.,-.5]])

    def test_candidate_geometry_and_opening(self):
        rows=list(wrist_directions(self.arm,[0,1,0],[0,0,1],power=6))
        self.assertTrue(rows)
        for _,R,d in rows:
            np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-10)
            self.assertGreater(d[1],0)
            self.assertGreater(d[2],.04)
            np.testing.assert_allclose(d,R@[-.02,0,-.58])

    def test_whole_gun_rejection_and_target_location(self):
        pts=np.array([[.1,0.,0.],[.11,0.,0.]])
        def free(T):
            point=T[:3,3]+T[:3,:3]@[.02,0.,.08]
            return np.linalg.norm(point-pts[0])<1e-10
        args=(self.arm,pts,[0,1,0],[0,0,1],lambda T:True)
        self.assertEqual(list(screen_stroke(*args,free,power=6)),[])
        self.assertEqual(len(list(screen_stroke(*args,lambda T:True,power=6,retained=2))),2)

    def test_late_blockage_does_not_consume_valid_orientation_quota(self):
        pts=np.array([[.1,0.,0.],[.11,0.,0.],[.12,0.,0.]])
        visits=[]
        def free(T):
            x=(T[:3,3]+T[:3,:3]@[.02,0.,.08])[0]
            visits.append(int(round(x*100)))
            return visits[-1]!=12 or visits.count(10)>2
        found=list(screen_stroke(self.arm,pts,[0,1,0],[0,0,1],lambda T:True,free,power=7,retained=1))
        self.assertEqual(len(found),1)
        self.assertEqual(visits,[10,11,12,10,12,10,12,11])

    def test_no_full_stroke_stops_after_bounded_screen(self):
        calls=[]
        pts=np.array([[.1,0.,0.],[.11,0.,0.]])
        def free(T):
            calls.append(1)
            return len(calls)%2==1
        found=list(screen_stroke(self.arm,pts,[0,1,0],[0,0,1],lambda T:True,free,power=8,retained=2))
        self.assertEqual((found,len(calls)),([],20))

    def test_zero_axis(self):
        with self.assertRaises(ValueError):
            list(wrist_directions(self.arm,[0,0,0],[0,0,1],power=6))

    def test_tip_obstacle_between_clear_endpoints(self):
        def local(T):
            x=(T[:3,3]+T[:3,:3]@[.02,0.,.08])[0]
            return not .014<x<.018
        hits=list(screen_stroke(self.arm,[[0,0,0],[.032,0,0]],[0,1,0],[0,0,1],
                                local,lambda T:True,power=6,retained=1))
        self.assertFalse(hits)

    def test_mid_stroke_tip_contact_does_not_exhaust_full_gun_budget(self):
        calls=[]
        rejected=[]
        def local(T):
            point=T[:3,3]+T[:3,:3]@[.02,0.,.08]
            if abs(point[0]-.5)<1.e-10 and len(rejected)<6:
                rejected.append(1)
                return False
            return True
        pts=[[0,0,0],[.5,0,0],[1.,0,0]]
        rows=list(screen_stroke(self.arm,pts,[0,1,0],[0,0,1],local,
                  lambda T:not calls.append(1),power=8,retained=1))
        self.assertEqual((len(rows),len(rejected),len(calls)),(1,6,3))
