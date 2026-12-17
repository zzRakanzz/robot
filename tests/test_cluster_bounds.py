"""Bounds on complete CAD triangles under tool and body transforms."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import glueplan
sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
from exact_subset_body_adapter import triangle_enclosures,placed_enclosures,separated_enclosures
from exact_subset_body_adapter import triangle_hierarchy,nearby_leaves


class ClusterBoundsTests(unittest.TestCase):
    def test_last_leaf_survives_at_clearance_limit(self):
        for n in (1,7,9,31,33,253,257,514):
            one=np.array([[0.,0.,0.],[.02,0.,0.],[.01,.02,0.]])
            v=np.vstack([one+[float(i),0.,0.] for i in range(n)])
            robot=triangle_hierarchy(v,np.arange(3*n).reshape(-1,3))
            placed=tuple(placed_enclosures(box,np.eye(4))for box in robot)
            for z,expected in [(0.,False),(.0022,False),(.00221,True)]:
                body=triangle_hierarchy(v[-3:]+[0.,0.,z],np.array([[0,1,2]]))
                self.assertEqual(not nearby_leaves(placed,body,.0022).any(),expected)

    def test_rotated_face_crossing_and_uneven_groups(self):
        rng=np.random.default_rng(904)
        for n in (5,41,256,537):
            centers=rng.uniform(-3,3,(n,1,3))
            v=(centers+rng.uniform(-.004,.004,(n,3,3))).reshape(-1,3)
            faces=np.arange(3*n).reshape(-1,3)
            tree=triangle_hierarchy(v,faces)
            for _ in range(12):
                T=np.eye(4)
                T[:3,:3]=Rotation.random(random_state=rng).as_matrix()
                T[:3,3]=rng.uniform(-8,8,3)
                pt=v[faces[rng.integers(n)]].mean(0)@T[:3,:3].T+T[:3,3]
                body=triangle_hierarchy(pt+np.array([[-2.,0.,0.],[2.,0.,0.],[0.,1.,0.]]),
                                        np.array([[0,1,2]]))
                placed=tuple(placed_enclosures(box,T)for box in tree)
                keep=nearby_leaves(placed,body,.001)
                self.assertTrue(keep is None or keep.any())

    def test_dense_pairs_defer_to_surface_query(self):
        v=np.tile(np.eye(3),(256,1))
        boxes=triangle_hierarchy(v,np.arange(len(v)).reshape(-1,3))
        self.assertIsNone(nearby_leaves(boxes,boxes,.0022))
 
    def test_all_touched_triangles_are_selected(self):
        rng=np.random.default_rng(967)
        for n in (1,7,25,64,191,256,403,2105):
            v=rng.uniform(-2,2,(n,1,3))+rng.normal(size=(n,3,3))*.003
            tree,ids=triangle_hierarchy(v.reshape(-1,3),np.arange(n*3).reshape(-1,3),with_groups=True)
            chosen=rng.choice(n,min(n,16),replace=False)
            robot=triangle_hierarchy(v[chosen].reshape(-1,3),np.arange(len(chosen)*3).reshape(-1,3))
            keep=nearby_leaves(robot,tree,.0022)
            if keep is not None:self.assertTrue(np.all(keep[ids[chosen]]))

    def test_every_complete_face_enclosed_after_rotation(self):
        rng=np.random.default_rng(745)
        for count in (1,7,32,87,415):
            v=rng.normal(size=(count*3,3))
            f=np.arange(len(v)).reshape(-1,3)
            v[0]*=150
            boxes=triangle_enclosures(v,f,32)
            for _ in range(12):
                T=np.eye(4)
                T[:3,:3]=Rotation.random(random_state=rng).as_matrix()
                T[:3,3]=rng.uniform(-5,5,3)
                x=v@T[:3,:3].T+T[:3,3]
                c,h=placed_enclosures(boxes,T)
                self.assertTrue(np.all(np.any(np.all(
                    np.abs(x[f][:,None,:,:]-c[None,:,None,:])<=h[None,:,None,:],axis=(2,3)),axis=1)))

    def test_long_triangle_and_margin_contact_survive(self):
        f=np.array([[0,1,2]])
        robot=np.array([[-10.,0,0],[10.,0,0],[0,2.,0]])
        boxes=placed_enclosures(triangle_enclosures(robot,f,32),np.eye(4))
        for d,expected in [(0.,False),(.0022,False),(.00220001,True)]:
            body=np.array([[-9.8,.001,d],[-9.79,0.,d],[-9.82,.002,d]])
            self.assertEqual(separated_enclosures(boxes,triangle_enclosures(body,f,32),.0022),expected)

    def test_empty_gap_between_components_is_detected(self):
        part=np.array([[-1.,0.,0.],[-1.,1.,0.],[-1.,0.,1.]])
        v=np.vstack([part,part+[2.,0.,0.]])
        boxes=placed_enclosures(triangle_enclosures(v,np.arange(6).reshape(2,3),32),np.eye(4))
        body=triangle_enclosures(part+[1.,0.,0.],np.array([[0,1,2]]),32)
        self.assertTrue(separated_enclosures(boxes,body,.0022))

