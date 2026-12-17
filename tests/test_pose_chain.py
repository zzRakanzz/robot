"""Compare serial products on nonparallel axes and both rail directions."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import glueplan

W=Path(glueplan.__file__).parent/'_engine/workspace'
with patch.dict(os.environ,ABB_READONLY_WORKSPACE=str(W)),patch.object(sys,'path',[str(W/'abb_planner_release/backend'),*sys.path]):
    from glueplan._engine.workspace.realistic_station_20261104.kinematics import Arm


class PoseChainTests(unittest.TestCase):
    def test_chain_and_virtual_outlet(self):
        rng=np.random.default_rng(122)
        for sign,n in ((-1,3),(1,6),(-1,7)):
            axes=rng.normal(size=(n,3))
            axes/=np.linalg.norm(axes,axis=1)[:,None]
            base=np.eye(4);base[:3,3]=[.1,.3,-.7]
            mount=np.eye(4);mount[:3,3]=[.3,-.4,.2]
            arm=Arm(base,sign,(-1.,2.),rng.random((n,3)),axes,np.tile([-3.,3.],(n,1)),
                    mount,np.array([.2,.1,.3]),np.array([0.,1.,0.]),.05,tuple(map(str,range(n))),np.ones(n))
            q=rng.uniform(-1.,1.,n+1)
            expected=base.copy();expected[0,3]+=sign*q[0]
            chain=arm.transforms(q)
            for i,(a,p) in enumerate(zip(axes,arm.pivots),1):
                rot=Rotation.from_rotvec(a*q[i]).as_matrix()
                block=np.eye(4);block[:3,:3]=rot;block[:3,3]=p-rot@p
                expected=expected@block
                np.testing.assert_allclose(chain[i],expected,atol=1e-13,rtol=0.)
            point,direction,outlet=arm.process_point_from_chain(chain)
            tool=expected@mount
            np.testing.assert_allclose(outlet,(tool@np.r_[arm.physical_tip,1.])[:3])
            np.testing.assert_allclose(direction,tool[:3,1])
            np.testing.assert_allclose(point,outlet+.05*direction)
            np.testing.assert_allclose(arm.point_and_jacobian(q)[0],point)
