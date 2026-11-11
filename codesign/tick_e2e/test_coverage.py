import unittest
from .coverage import summarize
from .g3_recipe import compile_g3_reference


class CoverageTest(unittest.TestCase):
    def test_complete_count_and_opaque_omissions(self):
        graph = compile_g3_reference()
        report = summarize(graph)
        self.assertEqual(sum(report['operations'].values()), len(graph.events))
        self.assertEqual(report['operations']['pi_weight'], 20)
        self.assertEqual(report['opaque_events'], sum('opaque' in e.operation for e in graph.events))
        self.assertGreater(report['opaque_events'], 0)
        self.assertFalse(report['complete'])
        self.assertTrue(report['omissions'])


if __name__ == '__main__':
    unittest.main()
