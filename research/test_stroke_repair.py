import unittest
import numpy as np
from stroke_repair import repair_process, problem_edges, blocks


class Linear:
    axis_bounds = np.tile([-1.,1.], (7,1))

    def process_point(self,q):
        return q[:3],None,None

    def point_and_jacobian(self,q):
        return q[:3],None,np.eye(3,7),None


class Repair(unittest.TestCase):
    def setUp(self):
        self.m = Linear()
        self.u = np.linspace(0.,1.,11)
        self.q = np.zeros((len(self.u),7))
        self.q[:,0] = self.u
        self.source = dict(source_u=self.u.tolist(), q7=self.q.tolist())
        self.curve = self.q[[0,-1],:3].tolist()

    def test_safe_skip(self):
        self.assertIsNone(repair_process(self.source,self.curve,self.m,lambda q:True))

    def test_merge(self):
        self.assertEqual(blocks([1,2,5,6,7]),[[1,3],[5,8]])

    def test_hidden_obstacle(self):
        def safe(q):
            return abs(q[0]-.45)>.024 or abs(q[4])>.02
        self.assertTrue(all(safe(q) for q in self.q))
        repaired=repair_process(self.source,self.curve,self.m,safe)
        self.assertIsNotNone(repaired)
        self.assertEqual(self.source['q7'],self.q.tolist())
        q=np.asarray(repaired['q7'])
        np.testing.assert_allclose(q[:,:3],self.q[:,:3],atol=.00005)
        np.testing.assert_array_equal(q[[0,-1]],self.q[[0,-1]])
        self.assertEqual(problem_edges(q,self.u,self.m,
                         lambda x:np.array([x,0.,0.]),safe,.004),[])

    def test_short_skip(self):
        self.assertIsNone(repair_process(dict(q7=self.q[:2].tolist(),source_u=[0,1]),
                                         self.curve,self.m,lambda q:False))
