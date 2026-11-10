import unittest
from dataclasses import replace

from .event_ir import Graph
from .sp_gemv_overlap import expand


def precedes(events, before, after):
    todo = [after]; seen = set()
    while todo:
        node = todo.pop()
        if node == before:
            return True
        if node not in seen:
            seen.add(node); todo.extend(events[node].prerequisites)
    return False


class OverlapTest(unittest.TestCase):
    def test_prefetch_can_overlap_compute_and_banks_are_safe(self):
        graph = expand('g', 64, 512)
        events = {e.id: e for e in graph.events}
        self.assertTrue(precedes(events, 'g.chunk0.prefetch_issue1', 'g.chunk0.compute0'))
        self.assertTrue(precedes(events, 'g.chunk0.prefetch_issue1', 'g.chunk0.weight1'))
        self.assertFalse(precedes(events, 'g.chunk0.weight1', 'g.chunk0.compute0'))
        self.assertFalse(precedes(events, 'g.chunk0.compute0', 'g.chunk0.weight1'))
        self.assertTrue(precedes(events, 'g.chunk0.compute0', 'g.chunk0.weight2'))
        self.assertEqual(16, len(graph.leases))
        self.assertFalse(graph.complete)
        # Delaying an earlier reader past the next reuse must fail closed.
        leases = list(graph.leases)
        leases[0] = replace(leases[0], release='g.chunk0.compute2')
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(graph.events, tuple(leases))

    def test_wide_geometry_and_input_validation(self):
        graph = expand('wide', 32, 576)
        by = {e.operation: [] for e in graph.events}
        for e in graph.events:
            by[e.operation].append(e)
        self.assertEqual(9, len(by['sp_input_dma_activation']))
        self.assertEqual(9, len(by['sp_input_dma_weight']))
        self.assertEqual(72, by['sp_input_dma_scales_2d'][0].size.value)
        for rows, cols in ((0, 64), (33, 64), (32, 65), (16416, 64)):
            with self.assertRaises(ValueError):
                expand('bad', rows, cols)


if __name__ == '__main__':
    unittest.main()
