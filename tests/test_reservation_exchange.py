import unittest
import numpy as np

from glueplan.reservation_exchange import (holds, relocate, retime_holds,
                                           release_waits, rank_exchanges)


def motion(q, labels, duration=1.):
    n = len(q)
    return (np.arange(n)*duration, np.array(q, float)[:, None],
            np.zeros(n, int), np.array(labels, object))


class ExchangeTest(unittest.TestCase):
    def setUp(self):
        self.tape = motion([0,0,0,1,2,2,2,1,0,0],
                           ["","","","A","","","","B","",""])
        self.approach = motion([2,1],["",""],.15)
        self.leave = motion([0,2],["",""],.2)

    def test_after_conserves_time_and_dispense(self):
        t,q,z,o = relocate(self.tape,"A","B",self.approach,self.leave,before=False)
        self.assertEqual(t[-1],9.)
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertEqual(t[o=="B"][0],4.15)
        self.assertEqual(q[o=="B"][0,0],1)
        for task in ("A","B"):
            self.assertAlmostEqual(np.diff(t)[o[:-1]==task].sum(),1.)
        self.assertEqual(self.tape[3][7],"B")

    def test_before_uses_leading_wait(self):
        t,q,_,labels = relocate(self.tape,"A","B",
            motion([1,1],["",""],.2),motion([0,1],["",""],.1),before=True)
        self.assertAlmostEqual(t[labels=="A"][0],3.)
        self.assertLess(t[labels=="B"][0],3.)
        self.assertEqual(q[-1,0],0.)

    def test_short_budget(self):
        self.assertIsNone(relocate(self.tape,"A","B",
            motion([2,1],["",""],4.),self.leave,before=False))

    def test_discontinuous_or_wet_link(self):
        for edge in (motion([2,0],["",""]),motion([2,1],["B",""])):
            with self.assertRaises(ValueError):
                relocate(self.tape,"A","B",edge,self.leave,before=False)

    def test_no_wait_during_process(self):
        cycle=motion([1,1,1,1],["A","","",""])
        self.assertEqual(holds(cycle),[(1,3)])
        with self.assertRaises(ValueError):
            retime_holds(cycle,{(0,1):0})

    def test_different_fleet_sizes_and_axis_counts(self):
        for size in (3,4,5):
            fleet={}
            for i in range(size):
                t,q,z,o=motion([0,0,1,1,2,3,3,2],["","","","","A","","",""])
                fleet[i]=(t,np.repeat(q,i+1,axis=1),z,o)
            reduced, info=release_waits(fleet,4.,[0,2],keep_s=.01)
            self.assertAlmostEqual(info["early_s"],.99)
            self.assertAlmostEqual(info["late_s"],.99)
            for t,q,z,o in reduced.values():
                self.assertAlmostEqual(t[-1],5.02)
                self.assertAlmostEqual(np.diff(t)[o[:-1]=="A"].sum(),1.)
            self.assertFalse(info["joint_verified"])

    def test_temporal_ranking_and_unique_tasks(self):
        opts=[dict(tags=["a"],gain=.4,risk=.95),dict(tags=["b"],gain=.37,risk=.1)]
        second=[dict(tags=["c"],gain=.2,risk=.2),dict(tags=["a"],gain=0,risk=.2)]
        neutral=rank_exchanges(opts,second,str,risk_weight_s=0.)
        guided=rank_exchanges(opts,second,str,risk_weight_s=.25)
        self.assertEqual(len(guided),3)
        self.assertEqual(neutral[0]["tags"],["a","c"])
        self.assertEqual(guided[0]["tags"],["b","c"])
