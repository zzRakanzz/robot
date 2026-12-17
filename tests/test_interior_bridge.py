import unittest
from glueplan.interior_bridge import interior_bridges


class InteriorBridgeTest(unittest.TestCase):
    def setUp(self):
        self.path = dict(time_s=list(range(7)), q7=[[i]*7 for i in range(7)],
                         events=[dict(phase='air', start=0, end=1),
                                 dict(phase='glue', start=1, end=5),
                                 dict(phase='exit', start=5, end=6)])
        self.trace = dict(q7=[[3.01]*7, [3.02]*7], source_u=[0., 1.])

    def test_both_directions_splice_only_at_valve_closed_boundaries(self):
        rows = list(interior_bridges(self.path, self.trace))
        self.assertEqual({r['index'] for r in rows}, {1,5})
        for r in rows:
            self.assertEqual(r['via'], [[2 if r['index']==1 else 4]*7, [3]*7])
        self.assertEqual(len(list(interior_bridges(self.path, self.trace, limit=1))), 1)

    def test_no_air_no_splice(self):
        self.path['events'] = self.path['events'][1:2]
        self.assertEqual(list(interior_bridges(self.path, self.trace)), [])
