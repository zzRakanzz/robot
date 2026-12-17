import unittest
import numpy as np
from glueplan.folded_turns import folded_entry,folded_turns,join_turns
from glueplan.insertions import insert_trip


class FoldTests(unittest.TestCase):
    def test_rail_and_budget(self):
        class Arm:
            axis_bounds=np.array([[-1,2]]+[[-2,2]]*6)
        q=[-1.,1.84,-.05,.23,0.,.05,0.]
        a=[.5,-1.,0.,.1,0.,0.,0.]
        p=dict(time_s=[0.,1.],q7=[a,a],events=[dict(phase='air',start=0.,end=1.)])
        m=[dict(process=dict(q7=[q],source_u=[0.]))]
        hit,calls=folded_entry(p,m,Arm(),lambda y:True,600)
        self.assertLessEqual(calls,600)
        self.assertEqual(hit['bridge']['index'],0)
        self.assertTrue(all(v[0]==-1. for v in hit['bridge']['via']))
        hit,calls=folded_entry(p,m,Arm(),lambda y:False,4)
        self.assertIsNone(hit)
        self.assertEqual(calls,4)

    def test_outlet_events(self):
        def stroke(k,w):
            return dict(robot='A',anchor=0,stage='static_pass',trip=dict(
                time_s=list(range(5)),q7=[[0,0],[1,w],[2,w],[1,w],[0,0]],
                events=[dict(phase=p,task=k,start=a,end=b,tool=k)
                   for p,a,b in [('air',0,1),('glue',1,2),('exit',2,4)]]))
        a,b=stroke('a',0),stroke('b',1)
        self.assertIsNone(join_turns(a,b,lambda *args:None))
        m=join_turns(a,b,lambda *args:.5)
        self.assertEqual(m['trip']['time_s'][-1],6.5)
        self.assertEqual([e['tool'] for e in m['trip']['events']],list('aaabb'))
        base=dict(time_s=[0.,1.],q7=[[0,0],[0,1]],events=[dict(phase='air',start=0.,end=1.)])
        self.assertEqual(insert_trip(base,m['trip'],0)['time_s'][-1],7.5)
