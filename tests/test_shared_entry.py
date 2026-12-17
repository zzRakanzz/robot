import unittest
from glueplan.shared_entry import shared_entry_cycle


class SharedEntry(unittest.TestCase):
    def test_asymmetric(self):
        self.assertIsNone(shared_entry_cycle("a",{("a","b"):1.}))

    def test_coverage_first(self):
        self.assertEqual(shared_entry_cycle("a",{("a","b"):1,("b","a"):1,
            ("b","c"):2,("c","a"):2,("a","c"):7,("c","b"):3,("c","d"):0}),
            (("a","b","c"),5.))

    def test_unrelated(self):
        self.assertIsNone(shared_entry_cycle("a",{("b","c"):0.,("c","b"):0.}))

    def test_unknown_cost(self):
        with self.assertRaises(ValueError):
            shared_entry_cycle("x",{("x","y"):float("nan")})
