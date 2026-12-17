from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
import numpy as np
from glueplan.body_field import BodyField,BlockedPoseOrder,_weights,predict,forward
from glueplan.branch_trace import branch_trace
from glueplan.fleet_export import recovery_rows


class Cartesian:
    axis_bounds=np.tile([-2.,2.],(7,1))
    def point_and_jacobian(self,q):
        return q[:3],None,np.eye(3,7),None


def scene():
    rng=np.random.default_rng(90)
    points=rng.normal(0.,.15,(450,3))
    pieces=[SimpleNamespace(name=n,mesh=(rng.normal(0.,.03,(128,3)),None))for n in ('L2','L3','L4','L5','L6','tool')]
    vehicle=[SimpleNamespace(vertices=points)for _ in range(3)]
    geometry=SimpleNamespace(vehicle=vehicle,parts=pieces)
    spec=SimpleNamespace(TOOL='tool',PRIMARY=('B','L1','L2','L3','L4','L5','L6'))
    return SimpleNamespace(full_geometry=geometry,geometry_module=spec)


def model(rail):
    return SimpleNamespace(base_zero=np.eye(4),rail_sign=-1.,axis_bounds=np.array([rail,*([[-3.,3.]]*6)]),
        axes=np.vstack((np.eye(3),np.eye(3))),pivots=np.arange(18).reshape(6,3)*.03,
        mount=np.eye(4),physical_tip=np.array([.01,.02,.1]),virtual_extension_m=.05,
        spray_axis=np.array([0.,0.,1.]))


class TestBodyField(TestCase):
    def test_field_is_lazily_built_and_local_to_one_scene(self):
        arm=model([-.4,.5])
        order=BlockedPoseOrder(scene())
        self.assertIsNone(order.field)
        q=np.zeros(7)
        dirs=np.random.default_rng(14).normal(size=(66,7))
        rank=order(arm,q,np.array([.01,.02,.15]),dirs,.4)
        np.testing.assert_array_equal(np.sort(rank),np.arange(66))
        ref=order.field
        self.assertIsNotNone(ref)
        order(arm,q,np.array([.02,.01,.15]),dirs,.1)
        self.assertIs(order.field,ref)
        self.assertIsNone(BlockedPoseOrder(scene()).field)

    def test_shifted_workcell_does_not_supply_absolute_coordinates(self):
        a=model([-.4,.4])
        st=scene()
        q=np.random.default_rng(11).normal(0.,.25,(8,7))
        y=BodyField.from_station(st).features(a,q)
        shift=np.array([4.,-2.,1.75])
        st.full_geometry.vehicle[0].vertices+=shift
        a.base_zero[:3,3]+=shift
        np.testing.assert_allclose(y,BodyField.from_station(st).features(a,q),atol=1e-10)

    def test_axis_derivatives_and_stationary_slide(self):
        a=model([0.,0.])
        q=np.random.default_rng(25).normal(0.,.2,(3,7))
        q[:,0]=0
        tcp,J=forward(a,q,True)
        for i in range(7):
            dx=np.zeros_like(q)
            dx[:,i]=1.e-7
            np.testing.assert_allclose((forward(a,q+dx,True)[0]-tcp)/1.e-7,J[:,:,i],atol=3.e-7)
        X=BodyField.from_station(scene()).inputs(a,q[0],tcp[0],np.eye(7),.73)
        self.assertTrue(np.isfinite(X).all())
        np.testing.assert_allclose(X[:,12],0)
        np.testing.assert_allclose(X[:,13:],X[:,10:13]*.73)

    def test_weights_are_numeric_only_and_output_is_a_rank_score(self):
        arrays=_weights()
        self.assertEqual([v.shape for v in arrays],[(16,),(16,),(5,16,12),(5,12),(5,12),(5,)])
        p=predict(np.eye(16),arrays)
        self.assertEqual(p.shape,(16,))
        self.assertTrue(((0<=p)&(p<=1)).all())

    def test_expansion_does_not_change_small_probes_or_skip_a_single_one(self):
        args=(Cartesian(),[[0.,0.,0.],[.01,0.,0.]],dict(goal=0,q=[0.]*7))
        samples=[];ranked=[]
        self.assertIsNone(branch_trace(*args,lambda q:samples.append(tuple(q)) or 0.,expand_blocked=True))
        def reverse(model,centre,point,directions,p):
            self.assertEqual(len(ranked),25)
            self.assertEqual(p,.71)
            return np.arange(len(directions))[::-1]
        stats={}
        self.assertIsNone(branch_trace(*args,lambda q:ranked.append(tuple(q)) or 0.,expand_blocked=True,
                                       rank_expansion=reverse,turn_score=.71,stats=stats))
        self.assertEqual(samples[:25],ranked[:25])
        self.assertEqual(samples[25:][::-1],ranked[25:])
        self.assertTrue(stats['field_ranked'] and stats['order_changed'])
        self.assertIsNone(stats['first_hit'])

    def test_no_ranker_on_free_path(self):
        func=Mock(side_effect=AssertionError('unexpected expansion'))
        branch_trace(Cartesian(),[[0.,0.,0.],[.01,0.,0.]],dict(goal=0,q=[0.]*7),lambda q:1.,
                     expand_blocked=True,rank_expansion=func)
        func.assert_not_called()

    def test_no_truncated_or_duplicate_order(self):
        with self.assertRaisesRegex(ValueError,'permutation'):
            branch_trace(Cartesian(),[[0.,0.,0.],[.01,0.,0.]],dict(goal=0,q=[0.]*7),lambda q:0.,
                         expand_blocked=True,rank_expansion=lambda *args:np.zeros(66,dtype=int))

    def test_export_does_not_turn_a_ranking_into_a_recovery(self):
        row=dict(expanded=True,field_ranked=True,seed_queries=91,order_changed=True,first_hit=None)
        f=dict(launch_owners={},pending=['sample'],attempts=[dict(task='sample',stage='follow',branch_stats=row)])
        item,=recovery_rows(f,[],'hash')
        self.assertEqual((item['status'],item['field_ranked_searches'],item['expanded_seed_hits']),('pending',1,0))
