import unittest
from types import SimpleNamespace

import numpy as np

from glueplan.transfer_corridor import _guide_pairs, _refine_bridge, corridor_trials


class TransferTests(unittest.TestCase):
    def test_reinstate_corner(self):
        p=np.zeros((3,7))
        p[:,0]=[0,.10,.20]
        p[1,1]=.10
        def clear(q):return abs(q[0]-.1)>.03 or q[1]>.04
        self.assertEqual(_refine_bridge(p,clear,0,2),[1,2])
        self.assertEqual(_refine_bridge(p,lambda q:True,0,2),[2])
        self.assertIsNone(_refine_bridge(p,lambda q:abs(q[0]-.1)>.03,0,2))

    def test_moved_plane_and_owner_filter(self):
        def arm(y):
            m=np.eye(4)
            m[1,3]=y
            return SimpleNamespace(joint_count=6,base_zero=m,axes=np.tile(np.eye(3),(2,1)),
                                   rail_sign=1,axis_bounds=np.tile([-.5,.5],(7,1)))
        arms={('one','port'):arm(2.),('two','port'):arm(4.)}
        paths={'one':dict(events=[dict(phase='glue',task='leaf',tool='port',start=0.,end=1.)],
                          q7=np.zeros((2,7)),time_s=[0.,1.]),'two':dict(events=[])}
        curves={'leaf':[[.1,3.5,0],[0,3.5,0]],'twig':[[0,2.5,0],[.1,2.5,0]]}
        def pairs(y,owner):return _guide_pairs(paths,curves,['twig'],arms,y,{'twig':[owner]})
        self.assertFalse(pairs(0.,'two'))
        self.assertFalse(pairs(3.,'one'))
        self.assertEqual(pairs(3.,'two'),[(('one','two'),[(0.,'twig','leaf',0,1,'port')])])
        arms['two','port'].base_zero[0,3]=2.
        self.assertFalse(pairs(3.,'two'))

    def test_disabled_without_plane_or_budget(self):
        for y,b in [(None,4),(0.,0)]:
            self.assertEqual(list(corridor_trials({}, {}, ['x'], {}, None, None,
                                                 plane=y,allowed=None,limit=b)),[])
