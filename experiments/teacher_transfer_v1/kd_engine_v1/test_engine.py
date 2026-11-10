import unittest
from engine import Request, score


class Backend:
    def __init__(self): self.states = {0: ()}; self.decodes = 0
    def fork(self, src, dst): self.states[dst] = self.states[src]
    def clear(self, seq): del self.states[seq]
    def decode(self, seq, start, tokens, rows):
        assert len(self.states[seq]) == start
        self.states[seq] += tuple(tokens)
        self.decodes += 1
        return [(i, self.states[seq]) for i in rows]


class TestEngine(unittest.TestCase):
    def test_forks_and_shared_rows(self):
        b = Backend(); out = []
        score(b, [Request((1, 2, 3), (0, 2)), Request((1, 2, 4), (1, 2)), Request((1, 5), (0,))], lambda *v: out.append(v))
        self.assertEqual(sorted(out), [(0, 0, (1,)), (0, 2, (1, 2, 3)), (1, 1, (1, 2)), (1, 2, (1, 2, 4)), (2, 0, (1,))])
        self.assertEqual(b.decodes, 5)
        self.assertEqual(b.states, {})

    def test_shared_runs_are_batched_and_rows_delivered(self):
        b = Backend(); out = []
        score(b, [Request((1, 2, 3, 4), (0, 2, 3)),
                  Request((1, 2, 3, 5, 6), (1, 2, 4))], lambda *v: out.append(v))
        self.assertEqual(b.decodes, 3)
        self.assertEqual([(i, row) for i, row, _ in out],
                         [(0, 0), (1, 1), (0, 2), (1, 2), (0, 3), (1, 4)])
        self.assertEqual(b.states, {})

    def test_invalid_and_cleanup(self):
        b = Backend()
        with self.assertRaises(ValueError): score(b, [Request((1,), (0, 0))], lambda *x: None)
        with self.assertRaises(ZeroDivisionError): score(b, [Request((1,), (0,))], lambda *x: 1/0)
        self.assertEqual(b.states, {})

if __name__ == '__main__': unittest.main()
