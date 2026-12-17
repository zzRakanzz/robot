import unittest
from glueplan.wait_moves import propose_wait_moves


def timeline(*rows):
    out = []
    t = 0.
    for phase, end in rows:
        out.append(dict(start=t,end=end,phase=phase))
        t = end
    return out


class TestMoves(unittest.TestCase):
    def setUp(self):
        self.events = dict(a=timeline(('glue',1),('air',2),('hold',4),('glue',5),('wait',10)),
                           b=timeline(('air',4),('glue',9)))

    def test_join_window(self):
        p = propose_wait_moves(self.events,movable={'a':[2,4]})[0]
        self.assertEqual((p['first'],p['pause'],p['delay_s'],p['tail_s'],p['overlap_s']),
                         (0,2,4,3,2))
        self.assertEqual(self.events['a'][0]['start'],0)

    def test_mandatory_stop(self):
        self.assertFalse(propose_wait_moves(self.events,movable={'a':[4]}))

    def test_other_window_lost(self):
        self.events['b'][0:1] = timeline(('glue',1),('air',4))
        self.assertFalse(propose_wait_moves(self.events,movable={'a':[2,4]}))

    def test_broken_time(self):
        self.events['b'][0]['end'] = 3
        with self.assertRaises(ValueError):
            propose_wait_moves(self.events,movable={})
