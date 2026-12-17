"""Projection exclusion versus independent convex box-distance calculations."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(B))
from oriented_body_bounds import projected_box_lower_bounds
from exact_subset_body_adapter import ExpandedSubsetBodySurfaces, ExpandedSubsetBVHCache, FaceCoverageError


class SupersetModelTests(unittest.TestCase):
    def setUp(self):
        module=SimpleNamespace(NUMERICAL_GUARD_M=1e-8,_bvh=lambda v,f:f,
                               fcl=SimpleNamespace(CollisionObject=lambda f:f))
        bucket=SimpleNamespace(name='body',vertices=np.arange(108).reshape(36,3),
                               faces=np.arange(36).reshape(12,3),face_ids=np.arange(12))
        self.cache=ExpandedSubsetBVHCache(module,SimpleNamespace(vehicle=[bucket,bucket]),'car')

    def get(self,leaves,index=0,groups=None):
        mask=np.zeros(12,bool)
        mask[leaves]=True
        return self.cache.acquire(index,np.zeros(3),np.ones(3),.0022,
                                  face_groups=(np.arange(12) if groups is None else groups,mask))

    def test_reuse_only_complete_same_bucket_geometry(self):
        with self.get([1,9,10]) as lease:
            self.assertFalse(lease.cache_hit)
        with self.get([1,10]) as lease:
            self.assertTrue(lease.cache_hit)
            self.assertEqual(lease.original_relevant_faces,2)
            self.assertEqual(lease.triangle_count,3)
        with self.get([1,10],index=1) as lease:
            self.assertFalse(lease.cache_hit)
        with self.get([1,8]) as lease:
            self.assertFalse(lease.cache_hit)
        self.assertEqual(self.cache.superset_hits,1)

    def test_dense_leaf_selection_keeps_whole_model_but_counts_actual_faces(self):
        bucket=self.cache.geometry.vehicle[0]
        bucket.face_ids=np.tile(np.arange(12),1000)
        groups=np.tile(np.arange(12),1000)
        with self.get([1,2,3],groups=groups) as lease:
            self.assertEqual(lease.original_relevant_faces,3000)
            self.assertEqual(lease.triangle_count,12000)
        with self.get([2,3,4,5],groups=groups) as lease:
            self.assertTrue(lease.cache_hit)
            self.assertEqual(lease.original_relevant_faces,4000)
        self.assertEqual(self.cache.missing_faces,0)

    def test_face_membership_checked_even_for_matching_leaf_bits(self):
        with self.get([1,9,10]):
            pass
        with self.assertRaises(FaceCoverageError):
            self.get([1,9],groups=np.arange(12)[::-1])


def exact_box_distance(a,b):
    # Convex bounded linear least squares over the two complete boxes.
    ca,ha,ra=a;cb,hb,rb=b
    fit=lsq_linear(np.c_[ra@np.diag(ha),-rb@np.diag(hb)],cb-ca,
        bounds=(-np.ones(6),np.ones(6)),tol=1e-12,lsmr_tol=1e-12,max_iter=300)
    if fit.optimality>1e-7:raise AssertionError('Independent convex distance did not converge')
    return float(np.linalg.norm(fit.fun))


class OrientedBodyBoundsTests(unittest.TestCase):
    def test_thin_rotated_part_rejects_a_false_world_box_overlap(self):
        T=np.eye(4);T[:3,:3]=Rotation.from_euler('z',45,degrees=True).as_matrix()
        lo=np.array([-1.,-.02,-.02]);hi=-lo
        center=np.array([.6,-.6,0.]);half=np.full(3,.01)
        lower=projected_box_lower_bounds(lo,hi,T,(center-half)[None],(center+half)[None])[0]
        expected=.6*np.sqrt(2)-.02-.01*np.sqrt(2)
        self.assertGreater(lower,.8);self.assertLessEqual(lower,expected)
        self.assertAlmostEqual(lower,expected,places=11)

    def test_random_bounds_never_exceed_independent_global_box_distance(self):
        rng=np.random.default_rng(20261212)
        for _ in range(80):
            R=Rotation.random(random_state=rng).as_matrix();c=rng.uniform(-3,3,3);h=rng.uniform(.001,1,3)
            T=np.eye(4);T[:3,:3]=R;T[:3,3]=c
            bc=rng.uniform(-3,3,3);bh=rng.uniform(.001,1,3)
            lower=projected_box_lower_bounds(-h,h,T,(bc-bh)[None],(bc+bh)[None])[0]
            distance=exact_box_distance((c,h,R),(bc,bh,np.eye(3)))
            self.assertGreaterEqual(lower,0.);self.assertLessEqual(lower,distance+1e-10)

    def test_overlapping_boxes_and_large_coordinate_cancellation_stay_conservative(self):
        rng=np.random.default_rng(1911)
        for _ in range(40):
            R=Rotation.random(random_state=rng).as_matrix();h=rng.uniform(.01,1,3)
            local_center=np.full(3,1e6);T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@local_center
            point=R@(rng.uniform(-.8,.8,3)*h);bh=np.full(3,.001)
            lower=projected_box_lower_bounds(local_center-h,local_center+h,T,(point-bh)[None],(point+bh)[None])[0]
            self.assertEqual(lower,0.)

    def run_adapter(self,local_half,R,body_center,body_half,metadata):
        robot=(np.zeros(3),local_half,R);body=(body_center,body_half,np.eye(3));calls=[]
        F=SimpleNamespace(CollisionRequest=lambda **_:None,DistanceRequest=lambda **_:None,
            CollisionResult=lambda:None,DistanceResult=lambda:None,
            collide=lambda a,b,*_:int(exact_box_distance(a,b)<1e-10),
            distance=lambda a,b,*_:exact_box_distance(a,b))
        module=SimpleNamespace(NUMERICAL_GUARD_M=2e-6,fcl=F)
        geometry=SimpleNamespace(_lo=(body_center-body_half)[None],_hi=(body_center+body_half)[None],
            vehicle=[SimpleNamespace(name='actual_box')],_narrow_distance=exact_box_distance)
        @contextmanager
        def acquire(index,*_,face_groups=None):
            self.assertIsNone(face_groups)
            calls.append(index);yield SimpleNamespace(object=body)
        cache=SimpleNamespace(module=module,geometry=geometry,acquire=acquire)
        T=np.eye(4);T[:3,:3]=R;radius=np.abs(R)@local_half
        placed=SimpleNamespace(name='part',lo=-radius,hi=radius,obj=robot,
            part=SimpleNamespace(lo=-local_half,hi=local_half)if metadata else None,
            transform=T if metadata else None,surface_obj=lambda:robot)
        adapter=ExpandedSubsetBodySurfaces(module,geometry,.0022,cache)
        answer=adapter.clearance(SimpleNamespace(parts=[placed]))
        return answer,calls,adapter

    def test_adapter_preserves_near_gap_and_contact_and_avoids_far_model_lookup(self):
        R=Rotation.from_euler('z',45,degrees=True).as_matrix()
        cases=[(np.array([1.,.02,.02]),R,np.array([.6,-.6,0.]),np.full(3,.01)),
            (np.full(3,.05),np.eye(3),np.array([.0525,0.,0.]),np.full(3,.001)),
            (np.full(3,.05),np.eye(3),np.array([.0505,0.,0.]),np.full(3,.001))]
        for i,args in enumerate(cases):
            with self.subTest(case=i):
                original,old_calls,_=self.run_adapter(*args,False)
                projected,new_calls,adapter=self.run_adapter(*args,True)
                self.assertEqual(original,projected)
                self.assertLessEqual(len(new_calls),len(old_calls))
                if i==0:
                    self.assertEqual(new_calls,[]);self.assertEqual(old_calls,[0])
                    self.assertEqual(adapter.projected_exclusions,1)
                elif i==1:self.assertAlmostEqual(projected[0],.001498,places=10)
                else:self.assertEqual(projected[2],'surface_contact')

    def test_empty_queries_and_invalid_boxes(self):
        self.assertEqual(projected_box_lower_bounds([-1]*3,[1]*3,np.eye(4),np.empty((0,3)),np.empty((0,3))).shape,(0,))
        with self.assertRaises(ValueError):projected_box_lower_bounds([1]*3,[-1]*3,np.eye(4),np.zeros((1,3)),np.ones((1,3)))


if __name__=='__main__':unittest.main()
