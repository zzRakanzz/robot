"""Run with python -m unittest test_passage from this folder."""
import unittest
from copy import deepcopy
from itertools import permutations

import numpy as np

from passage import _moving, roll_bridge, shared_passage, retime_passage


def excursion(task, gate, nozzle="A"):
    seq = [0, gate, 5, 6, gate, 0]
    return dict(time_s=[0., 1., 2., 3., 4., 5.],
                q7=[[i] + [0.]*6 for i in seq],
                events=[dict(phase=phase, start=a, end=b, task=task, tool=nozzle)
                        for phase, a, b in (("air", 0., 2.), ("glue", 2., 3.), ("exit", 3., 5.))])


def hold(p):
    from glueplan.window_schedule import hold_at_node
    return hold_at_node(p, 1, 2.)


class Passage(unittest.TestCase):
    def test_splicing(self):
        src = [excursion(str(i), g, str(i%2)) for i, g in enumerate([1, 2, 3, 1, 3])]
        original = deepcopy(src)
        p, stat = shared_passage(src)
        self.assertEqual(src, original)
        gates = [s["q7"][1] for s in src]
        best = min(sum(5 for _ in order)-2*sum(gates[a]==gates[b] for a,b in zip(order,order[1:]))
                   for order in permutations(range(len(src))))
        self.assertEqual(p["time_s"][-1], best)
        self.assertEqual(len(stat["order"]), len(src))
        self.assertCountEqual([(e["task"],e["tool"],e["end"]-e["start"]) for e in p["events"] if e["phase"]=="glue"],
                              [(str(i),str(i%2),1.) for i in range(len(src))])

    def test_arm_change(self):
        a, b = excursion("a",1), excursion("b",1)
        b["q7"][0][1] = .01
        with self.assertRaises(ValueError):
            shared_passage([a,b])

    def test_unique(self):
        with self.assertRaises(ValueError):
            shared_passage([excursion("a",1)]*2)

    def test_nearby_states_are_not_equal(self):
        self.assertEqual(shared_passage([excursion("a",1),excursion("b",1.00000001)])[1]["saved"],0.)

    def test_large(self):
        p, stat = shared_passage([excursion(str(i),i%3+1) for i in range(16)])
        self.assertCountEqual(stat["order"],map(str,range(16)))
        self.assertEqual(len(p["events"]),48)

    def test_roll(self):
        bounds = [(-1,1)]*7
        a, b = [0.]*7, [1.]+[0.]*6
        def clear(x,y):
            return x[0]==y[0] or x[6]>.6
        mid = roll_bridge(a,b,[1.1,.1,.7],bounds,clear)
        self.assertEqual([x[-1]for x in mid],[.7,.7])
        self.assertIsNone(roll_bridge(a,b,[.7],bounds,lambda x,y:x[0]!=y[0]))

    def test_protected(self):
        p = hold(excursion("x",1))
        index = next(i for i,e in enumerate(p["events"]) if e["phase"]=="wait")
        p["events"][index]["task"]="x"
        with self.assertRaises(ValueError):
            _moving(p,[index])

    def test_release(self):
        a,b = hold(excursion("x",1)), excursion("y",2)
        i = next(i for i,e in enumerate(a["events"]) if e["phase"]=="wait")
        fleet = dict(paths=dict(A=a,B=b),report=dict(passed=True))
        pose = lambda r,q: (r,q)
        updated = retime_passage(fleet,{"A":[i]},pose,lambda x,y:1.)
        self.assertAlmostEqual(updated["report"]["makespan_s"],5.)
        self.assertTrue(updated["report"]["passed"])
        self.assertIs(retime_passage(fleet,{"A":[i]},pose,lambda x,y:0.,rounds=2),fleet)
        self.assertIs(retime_passage(fleet,{},pose,lambda x,y:1.),fleet)


if __name__ == "__main__":
    unittest.main()
