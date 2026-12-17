import unittest
import numpy as np
from glueplan.bridge_repair import repair_bridge


class LocalRepair(unittest.TestCase):
    bounds=[[-1.,1.],[-1.,1.]]
    line=[[0.,0.],[.08,0.],[.24,0.],[.27,0.]]

    def run_case(self,clearance,**kwargs):
        return repair_bridge(self.line,self.bounds,clearance,lambda x,y:.1,**kwargs)

    def test_only_interrupted_edge_changes(self):
        def gap(x):
            return .01 if np.linalg.norm(x-[.16,0.])>.012 else 0.
        log=[]
        result=self.run_case(gap,on_failure=lambda i,n,bad:log.append(i))
        self.assertEqual(log,[1])
        self.assertEqual(result[:2],self.line[:2])
        self.assertEqual(result[-2:],self.line[-2:])
        for a,b in zip(result,result[1:]):
            self.assertTrue(all(gap(x)>=.001 for x in np.linspace(a,b,201)))

    def test_closed_cut_and_budget(self):
        self.assertIsNone(self.run_case(lambda x:0. if .14<x[0]<.19 else .01))
        self.assertIsNone(self.run_case(lambda x:.01,budget=2))
        self.assertEqual(self.run_case(lambda x:.01),self.line)
