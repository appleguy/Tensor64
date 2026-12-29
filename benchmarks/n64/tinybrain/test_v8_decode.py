import unittest
from v8_decode import build, validate, render


class DecodeRouting(unittest.TestCase):
    def test_scope(self):
        src = build()
        self.assertEqual(src.count("r < live_ranks;"), 3)
        self.assertIn("softmax(s->ffn.prob, live_ranks)", src)
        self.assertLess(src.index("int first=tb_prompt_step"), src.index("for (live_ranks=3;"))
        self.assertIn("expert_calls!=12*live_ranks", src)

    def test_shared_prompt_and_limits(self):
        p = [8] * 126
        r = [0, 1, 2, 3] * (12*len(p))
        validate(p, (r, 5), [r, [5, 7], [5, 9]])
        for other in ([3, 7], [5], [], [5, 8, 1], [5, 32000]):
            with self.assertRaises(ValueError):
                validate(p, (r, 5), [r, [5, 7], other])
        with self.assertRaises(ValueError):
            validate(p, (r, 5), [r[:-1], [5, 7], [5, 7]])

    def test_columns(self):
        def tape(k):
            return render({"x": [2]}, {"x": [[], [4, 1], [4, 5, 7]]}, k,
                          {1: b"", 4: b"a", 5: b"b", 7: b""})
        self.assertIn("OUT\tx\t4,1\t61\n", tape(3))
        self.assertIn("OUT\tx\t4,5,7\t6162\n", tape(2))
