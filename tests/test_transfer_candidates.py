import unittest
from glueplan.shared_entry import transfer_candidates


class TransferCandidates(unittest.TestCase):
    events = [dict(phase=p, start=i, end=i+1) for i,p in
              enumerate("glue air glue exit enter glue wait glue".split())]

    def test_rank(self):
        self.assertEqual(transfer_candidates(self.events,lambda a,b:.5),
                         [(1.5,2,5),(.5,0,2)])

    def test_excluded(self):
        self.assertEqual(transfer_candidates(self.events,lambda a,b:None if a else 2),[])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            transfer_candidates(self.events,lambda a,b:-.5)
