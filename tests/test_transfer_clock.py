import unittest
import numpy as np
from glueplan.air_profile import _dry_options,shorten_transfers
from glueplan.launch_alignment import overlap


class Linear:
    def point_and_jacobian(self,q):
        return None,None,np.eye(3,7)


def path(name, delay):
    ts=[0.,delay/2,delay,delay+1.,delay+2.]
    return dict(time_s=ts,q7=[[x]+[0.]*6 for x in [0.,2.,.1,.2,0.]],
                events=[dict(phase=phase,tool='port',task=name,start=ts[a],end=ts[b])
                        for phase,a,b in [('enter',0,2),('glue',2,3),('exit',3,4)]])


def solve(paths):
    return shorten_transfers(dict(paths=paths,report=dict(passed=True,makespan_s=max(
        p['time_s'][-1] for p in paths.values()))),{(r,'port'):Linear() for r in paths},
        1.,np.ones(6),1.,lambda *a:True,lambda *a:.01,lambda r,q:q[0],
        lambda x,y:.05,limit=8)


class CrossClock(unittest.TestCase):
    def test_protect_existing_overlap(self):
        p={'a':path('1',4.),'b':path('2',4.)}
        self.assertEqual(overlap(solve(p)['paths'])[0],1.)

    def test_noncritical_candidate_can_create_new_overlap(self):
        p={'a':path('1',5.),'b':path('2',3.)}
        self.assertEqual(overlap(p)[0],0.)
        res=solve(p)
        self.assertAlmostEqual(overlap(res['paths'])[0],1.)
        self.assertEqual(len(res['dry_transfers']),2)
        self.assertLess(res['report']['makespan_s'],3.)
        self.assertEqual(p['a']['time_s'][-1],7.)

    def test_separate_process_and_dry_events(self):
        p=path('A',5.)
        p['events'][0]['phase']='glue'
        self.assertFalse(_dry_options(p,np.ones(7)))
        p['events'][0]['phase']='air'
        self.assertEqual([x[3:5] for x in _dry_options(p,np.ones(7))],[(0,2)])

