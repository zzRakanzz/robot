import unittest
from glueplan.nearby_strokes import attach_cycle
from glueplan.insertions import insert_trip

def leg(p,k,a,b):
    return dict(phase=p,task=k,tool='z',start=a,end=b)

class GroupTest(unittest.TestCase):
    def setUp(self):
        path=dict(q7=[[0],[1],[2],[0]],time_s=[0,1,2,3],events=[
            leg('air','a',0,1),leg('glue','a',1,2),leg('exit','a',2,3)])
        self.rec=dict(robot='r',stage='static_pass',anchor=0,trip=path)
        self.loop=dict(robot='r',q7=[[3],[4],[1],[2],[3]],time_s=[0,1,2,3,4],events=[
            leg('glue','b',0,1),leg('air','a',1,2),leg('glue','a',2,3),leg('air','b',3,4)])
        self.base=dict(q7=[[0],[5],[6]],time_s=[0,1,2],events=[
            leg('air','c',0,1),leg('glue','c',1,2)])

    def test_shared_approach(self):
        trip=attach_cycle(self.rec,self.loop)['trip']
        self.assertEqual(trip['q7'],[[0],[1],[2],[3],[4],[1],[0]])
        result=insert_trip(self.base,trip,0)
        self.assertEqual([e['task'] for e in result['events'] if e['phase']=='glue'],['a','b','c'])
        self.base['events'][1]['task']='b'
        with self.assertRaises(ValueError):insert_trip(self.base,trip,0)

    def test_disconnect(self):
        self.loop['q7'][-1]=[10]
        with self.assertRaises(ValueError):attach_cycle(self.rec,self.loop)
