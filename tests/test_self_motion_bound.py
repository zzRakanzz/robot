"""A prior distance can skip a rigid self pair only outside the current cap."""
import os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from dataclasses import replace
from scipy.spatial.transform import Rotation
import glueplan

W=Path(glueplan.__file__).parent/'_engine/workspace'
with patch.dict(os.environ,ABB_READONLY_WORKSPACE=str(W)),patch.object(sys,'path',[str(W/'abb_planner_release/backend'),*sys.path]):
    from glueplan._engine.workspace.realistic_station_20261104.geometry import StationGeometry,Clearance
    from glueplan._engine.workspace.realistic_station_20261104.geometry import Pose,_placed,fcl


class PeerBoxes(unittest.TestCase):
    def box(self, x):
        part = SimpleNamespace(name='test', geometry=fcl.Box(1.,1.,1.),
                               lo=np.full(3,-.5), hi=np.full(3,.5))
        transform = np.eye(4)
        transform[0,3] = x
        item = _placed(part, transform)
        transform[0,3] = 100.
        return item

    def test_changed_members_rebuild_bounds_and_only_near_parts_create_shapes(self):
        g = StationGeometry([],[])
        far, near = self.box(-10.), self.box(2.)
        both = Pose((far,near))
        peer = Pose((self.box(2.5),))
        self.assertTrue(g.pair_clearance(both,peer).intersecting)
        self.assertNotIn('obj',vars(far))
        self.assertIn('obj',vars(near))
        self.assertTrue(g.pair_clearance(replace(both,parts=(far,)),peer).capped)
        self.assertTrue(g.pair_clearance(replace(both,parts=(near,far)),peer).intersecting)
        self.assertTrue(g.pair_clearance(Pose(()),peer).capped)

    def test_guarded_near_threshold(self):
        g = StationGeometry([],[])
        for gap in (.00699,.00701,.04999,.05001):
            result = g.pair_clearance(Pose((self.box(0.),)),Pose((self.box(1.+gap),)))
            self.assertAlmostEqual(result.distance_m, min(.05,gap-.000002),places=9)

def member(name):
    part=SimpleNamespace(lo=np.array([-1.,-.01,-.01]),hi=np.array([1.,.01,.01]))
    return SimpleNamespace(name=name,part=part,transform=np.eye(4),obj='hull',surface_obj=lambda:'surface')

class MotionBound(unittest.TestCase):
    def setUp(self):
        self.g=StationGeometry([],[])
        self.a,self.b=member('a'),member('b')
        self.g._narrow_distance=lambda a,b:.008 if a=='surface' else 0.
        self.assertEqual(self.query().query_count,2)

    def query(self,cap=.002,own=True):
        return self.g._query([(0.,self.a,self.b)],Clearance(cap,None,0,True),refine_self=own)

    def test_common_rigid_change_and_relative_increment(self):
        transform=np.eye(4)
        transform[:3,:3]=Rotation.from_rotvec([.6,-.3,1.]).as_matrix()
        transform[:3,3]=[3.,.4,-.5]
        self.a.transform=transform.copy()
        self.b.transform=transform.copy()
        self.b.transform[0,3]+=.005
        self.assertEqual(self.query().query_count,0)
        self.b.transform[0,3]+=.001
        self.assertEqual(self.query().query_count,2)

    def test_rotation_can_bring_tip_into_contact(self):
        self.b.transform[:3,:3]=Rotation.from_rotvec([0.,0.,.01]).as_matrix()
        self.g._narrow_distance=lambda a,b:0.
        self.assertTrue(self.query().intersecting)

    def test_cap_model_and_inter_robot_isolation(self):
        self.assertFalse(self.query(.01).capped)
        self.assertTrue(self.query(own=False).intersecting)
        self.b=member('b')
        self.assertEqual(self.query().query_count,2)
