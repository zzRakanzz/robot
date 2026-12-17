import unittest
from collections import Counter
from study_rail_exposure import eligible_regions, guarded, imbalance, interleave


class RegionalQueue(unittest.TestCase):
    def test_first_probe_proportional_to_workload(self):
        for sizes in ((58,24,58,24),(2,10,20),(9,),(1,1,1,1,1),(3,7)):
            owner = {(r,i):r for r,n in enumerate(sizes) for i in range(n)}
            seq = list(owner)
            strict = list(guarded(seq,owner,0))
            self.assertEqual(strict,list(interleave(seq,owner,proportional=True)))
            self.assertEqual(list(imbalance(strict,owner))[-1],0.)
            self.assertEqual(len(set(owner[k]for k in strict[:len(sizes)])),len(sizes))
            loose = list(guarded(seq,owner))
            self.assertEqual(Counter(loose),Counter(seq))
            for r in range(len(sizes)):
                self.assertEqual([k for k in loose if owner[k]==r],[k for k in seq if owner[k]==r])

    def test_exhaustion_and_reserved_slots(self):
        self.assertEqual(eligible_regions({'a':4},{'a':4,'b':1,'c':0}),{'b'})
        self.assertEqual(eligible_regions({'a':4},{'a':4}),set())
        seq = list(range(10))
        owner = {i:i//5 for i in seq}
        self.assertEqual(list(interleave(seq,owner,proportional=True,reserved=set())),seq)
        self.assertEqual(list(interleave(seq,owner,proportional=True,reserved={1}))[:3],[0,5,1])
