import unittest
from copy import deepcopy
import numpy as np
from test_passage import excursion
from glueplan.window_schedule import _join
from glueplan.fleet_export import transitions
from transfers import route_transfers, checked_air, shorten_transfers


def clear(t,q):
    return .002


def duration(t,q,v):
    return .30


class Transfers(unittest.TestCase):
    def setUp(self):
        self.src=[excursion('b',1,'a'),excursion('c',2,'d')]
        self.speed=np.ones(7)*4

    def test_fixed_comparison_order(self):
        for items in [self.src,self.src[::-1]]:
            path,info=route_transfers(items,self.speed,None,None,rounds=0,keep_order=True)
            tasks=[p['events'][1]['task'] for p in items]
            self.assertEqual(info['order'],tasks)
            self.assertEqual([e['task']for e in path['events']if e['phase']=='glue'],tasks)
            self.assertEqual(info['direct'],[])

    def test_interior(self):
        self.assertFalse(checked_air(np.zeros(7),np.ones(7),1.,
                                    lambda q:0 if abs(q[0]-.752)<.0001 else .01))

    def test_midpoints(self):
        self.assertFalse(checked_air(np.zeros(7),np.ones(7)*.001,.01,
                                    lambda q:.0009 if q[0]==.00025 else .00105))

    def test_two(self):
        saved=deepcopy(self.src)
        p,info=route_transfers(self.src,self.speed,clear,duration)
        self.assertEqual(self.src,saved)
        self.assertEqual(len(info['direct']),1)
        self.assertAlmostEqual(p['time_s'][-1],6.3)
        self.assertEqual(p['q7'][0],p['q7'][-1])
        self.assertCountEqual([(e['task'],e['tool']) for e in p['events'] if e['phase']=='glue'],
                              [('b','a'),('c','d')])
        records=transitions('r',p,'a')
        for code in ['DISPENSE_ON','DISPENSE_OFF','TASK_COMPLETE']:
            self.assertCountEqual([e['seam_id']for e in records if e['event_code']==code],['b','c'])

    def test_disallowed(self):
        for check,when in [(lambda t,q:-1.,duration),(clear,lambda *args:None)]:
            p,info=route_transfers(self.src,self.speed,check,when)
            self.assertEqual(info['direct'],[])
            self.assertEqual(p['time_s'][-1],10.)

    def test_hold_barrier(self):
        combined=_join(self.src)
        out,info=shorten_transfers(combined,clear,duration)
        self.assertEqual(len(info),1)
        self.assertAlmostEqual(out['time_s'][-1],6.3)
        combined['events'][2]['phase']='hold'
        self.assertEqual(shorten_transfers(combined,clear,duration)[1],[])

    def test_single(self):
        p,info=route_transfers(self.src[:1],self.speed,clear,duration)
        self.assertEqual(info['direct'],[])
        self.assertEqual(p,self.src[0])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            route_transfers([self.src[0]]*2,self.speed,clear,duration)
