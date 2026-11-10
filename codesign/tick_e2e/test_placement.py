import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.placement import Buffer, solve, verify


def graph():
    return Graph(tuple(Event(str(i), 'fence', (str(i-1),) if i else (), (), 'test') for i in range(4)))


class PlacementTests(unittest.TestCase):
    def test_lifetime_and_independent_checker(self):
        g = graph(); order = ['0', '1', '2', '3']
        b = [Buffer('a', 8, 8, '0', '1'), Buffer('b', 8, 8, '2', '3')]
        p = solve(g, order, b, 8)
        self.assertEqual(p, {'a': 0, 'b': 0})
        with self.assertRaises(ValueError):
            verify(g, order, [b[0], Buffer('b', 8, 8, '1', '3')], 8, p)
        with self.assertRaises(ValueError):
            solve(g, order, [Buffer('code', 8, 8, '0', '3', code=True)], 8)

    def test_highs_static_optimum(self):
        import highspy
        g = graph(); order = ['0', '1', '2', '3']
        # All objects live together; capacity is exactly a knapsack constraint.
        b = [Buffer('a', 6, 1, '0', '3', True), Buffer('b', 4, 1, '0', '3', True), Buffer('c', 3, 1, '0', '3', True)]
        p = solve(g, order, b, 8)
        h = highspy.Highs(); h.setOptionValue('output_flag', False)
        x = [h.addBinary() for _ in b]
        h.addConstr(sum(o.size * v for o, v in zip(b, x)) <= 8)
        h.maximize(sum(o.size * v for o, v in zip(b, x)))
        self.assertEqual(sum(o.size for o in b) - verify(g, order, b, 8, p), round(h.getObjectiveValue()))


if __name__ == '__main__': unittest.main()
