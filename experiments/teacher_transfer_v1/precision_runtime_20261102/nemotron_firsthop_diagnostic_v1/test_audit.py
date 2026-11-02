"""Synthetic contract tests for static first-hop missing-reachability classes."""
import unittest
import audit

class StaticFirsthopTests(unittest.TestCase):
    def test_no_native_piece_long_enough_requires_continuation(self):
        student={b"he":2,b"hello":3,b"x":4}
        native=[b"he",b"llo",b"x"]
        zeros,shadowed,multi,exact=audit.classify(student,native,{2,4})
        self.assertEqual(zeros,{3})
        self.assertEqual(shadowed,set())
        self.assertEqual(multi,{3})
        self.assertEqual(exact,set())

    def test_prefix_can_be_shadowed_by_longest_match(self):
        student={b"he":2,b"hell":3,b"x":4}
        native=[b"hello",b"x"]
        zeros,shadowed,multi,exact=audit.classify(student,native,{3,4})
        self.assertEqual(zeros,{2})
        self.assertEqual(shadowed,{2})
        self.assertEqual(multi,set())
        self.assertEqual(exact,set())

    def test_exact_native_piece_always_has_firsthop(self):
        student={b"he":2,b"hell":3,b"x":4}
        native=[b"he",b"hello",b"x"]
        zeros,shadowed,multi,exact=audit.classify(student,native,{2,3,4})
        self.assertFalse(zeros)
        self.assertFalse(exact)

if __name__=="__main__":
    unittest.main()
