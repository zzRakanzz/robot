import unittest
from types import SimpleNamespace
import numpy as np
from glueplan.connector_cost import connector_cost


class ConnectorTests(unittest.TestCase):
    def test_rail_rotation_and_tool_mount(self):
        arm=SimpleNamespace(rail_sign=-1.,base_zero=np.eye(4),mount=np.eye(4),
            axes=np.array([[0.,0.,1.]]),pivots=np.array([[1.,0.,0.]]))
        arm.mount[0,3]=2.
        seen=[]
        def distance(points):
            seen.append(points)
            return np.ones(points.shape[:-1])
        cost=connector_cost(arm,{-1:np.zeros((1,3))},distance,fractions=(1.,))
        cost([[[0.,0.],[.3,np.pi/2]]])
        np.testing.assert_allclose(seen[0][0,0],[.7,1.,0.])

    def test_longer_clear_route_preferred(self):
        arm=SimpleNamespace(rail_sign=1.,base_zero=np.eye(4),mount=np.eye(4),
            axes=np.array([[0.,0.,1.]]),pivots=np.zeros((1,3)))
        def distance(points):
            return np.linalg.norm(points-[1.,0.,0.],axis=-1)
        cost=connector_cost(arm,{1:np.array([[1.,0.,0.]])},distance)
        straight=[[-.2,0.],[0.,0.],[.2,0.]]
        detour=[[-.2,0.],[0.,.15],[.2,0.]]
        a,b=cost([straight,detour])
        self.assertLess(b,a)
