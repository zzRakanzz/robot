"""Small clocks use synthetic positions and the production continuous-stroke format."""
import unittest
from copy import deepcopy
import numpy as np
from glueplan.fleet_launch import delayed
from glueplan.fleet_repair import check_peers
from glueplan.fleet_export import execution_summary
from glueplan.progress_retiming import _frontier, _stops, _place, redistribute_waits


def path(letter):
    return dict(time_s=[0., 1., 1.5, 2., 3.],
                q7=[[x]+[0.]*6 for x in (0., 1., 1.5, 2., 0.)],
                events=[dict(phase=phase, task=letter, start=start, end=end, tool='tip')
                        for phase, start, end in [('air',0.,1.), ('glue',1.,2.), ('exit',2.,3.)]])


def position(r,q):
    return q[0]


def safe(a,b):
    return .05


def fleet():
    paths={'A':path('a'), 'B':delayed(path('b'), 4.)}
    return dict(paths=paths, report=check_peers(paths,position,safe,step=.025),
                pending=['c'])


class TestProgressTiming(unittest.TestCase):
    def test_dominated_pairs(self):
        u=np.array([.1,.2,.3,.3,.5]); v=np.array([.2,.3,.1,.4,.5])
        self.assertEqual(list(_frontier(u,v)),[(.5,.5),(.3,.1)])

    def test_no_pause_inside_bead(self):
        p=path('a')
        ids=_stops(p,.1)
        self.assertEqual(ids,[0,1,3])
        new=_place(p,ids,[0.,.25,.5])
        self.assertEqual(new['time_s'][-1],3.5)
        e,=[e for e in new['events'] if e['phase']=='glue']
        self.assertEqual((e['start'],e['end']),(1.25,2.25))

    def test_open_space(self):
        old=fleet()
        copy=deepcopy(old)
        new=redistribute_waits(old,position,safe,rounds=4)
        self.assertEqual(old,copy)
        self.assertEqual(new['pending'],['c'])
        self.assertEqual(new['report']['makespan_s'],3.)
        self.assertEqual(execution_summary(new['paths'])['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(new['paths']['B']['q7'],path('b')['q7'])

    def test_conflicting_occupancy(self):
        def distance(a,b):
            return .0 if a>=1. and b>=1. else .05
        new=redistribute_waits(fleet(),position,distance,rounds=10)
        self.assertTrue(new['report']['passed'])
        self.assertLess(new['report']['makespan_s'],7.)
        self.assertGreater(new['report']['makespan_s'],4.)
        self.assertTrue(check_peers(new['paths'],position,distance,step=.025)['passed'])

    def test_between_coarse_probes(self):
        def distance(a,b):
            return .0 if .08<a<.16 and .08<b<.16 else .05
        old=fleet()
        self.assertIs(redistribute_waits(old,position,distance,rounds=1),old)
        new=redistribute_waits(old,position,distance,rounds=8)
        self.assertGreater(new['progress_retiming']['feedback'],0)
        self.assertTrue(check_peers(new['paths'],position,distance,step=.025)['passed'])

    def test_protect_overlap_and_process_hold(self):
        old=fleet()
        old['paths']['B']=delayed(path('b'),.5)
        self.assertIs(redistribute_waits(old,position,safe,rounds=8),old)
        old=fleet()
        old['paths']['B']['events'][0]['task']='b'
        self.assertIs(redistribute_waits(old,position,safe,rounds=8),old)

    def test_reject_unreviewed(self):
        f=fleet();f['report']['passed']=False
        with self.assertRaises(ValueError):
            redistribute_waits(f,position,safe,rounds=1)
