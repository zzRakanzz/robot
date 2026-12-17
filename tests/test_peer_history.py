"""Geometry reuse must never collapse distinct rail, joint or station states."""
from types import SimpleNamespace
import unittest
import numpy as np
from glueplan.station_fleet import pair_history
from glueplan.fleet_repair import check_peers

class Geometry:
    def pose(self,robot,q):
        return robot+q[0]+q[6]
    def pair_clearance(self,a,b):
        return SimpleNamespace(distance_m=abs(a-b))

class TestHistory(unittest.TestCase):
    def test_rail_joint_and_station(self):
        key,gap=pair_history(Geometry(),{'a':0.,'b':1.})
        x=np.zeros(7);a=key('a',x)
        self.assertEqual(gap(a,key('b',x)),1.)
        self.assertEqual(gap(a,key('b',x.copy())),1.)
        x[0]=np.nextafter(0.,1.)
        gap(a,key('b',x))
        self.assertEqual((gap.cache_info().hits,gap.cache_info().misses),(1,2))
        x[0]=-.5
        self.assertEqual(gap(a,key('b',x)),.5)
        x[6]=-.5
        self.assertEqual(gap(a,key('b',x)),0.)
        newkey,newgap=pair_history(Geometry(),{'a':0.,'b':3.})
        self.assertEqual(newgap(newkey('a',np.zeros(7)),newkey('b',x)),2.)
        with self.assertRaises(ValueError):key('a',[np.nan]*7)

    def test_timing_change_can_introduce_conflict(self):
        key,gap=pair_history(Geometry(),{'a':0.,'b':1.})
        def path(start,end):
            return dict(time_s=[0.,.1],q7=[[v]+[0.]*6 for v in (start,end)],
                        events=[dict(start=0.,end=.1,phase='air')])
        paths=dict(a=path(0.,1.),b=path(0.,1.))
        expected=check_peers(paths,key,gap)
        self.assertTrue(expected['passed'])
        self.assertEqual(check_peers(paths,key,gap),expected)
        self.assertEqual(gap.cache_info().hits,3)
        test=check_peers(dict(paths,b=path(0.,-1.)),key,gap)
        self.assertFalse(test['passed'])
        self.assertEqual(test['time_s'],.05)
