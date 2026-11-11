import unittest

from .analyze_tick_bound import dependency_critical_path
from .event_ir import Event, Graph
from .inventory import Quantity


class BoundCriticalPathTest(unittest.TestCase):
    def test_parallel_resources_and_join(self):
        graph = Graph((
            Event('start', 'fence', (), (), 'src'),
            Event('pi', 'dma', ('start',), ('pi',), 'src', 'pi'),
            Event('rsp', 'compute', ('start',), ('rsp',), 'src', 'rsp'),
            Event('join', 'work', ('pi', 'rsp'), ('cpu',), 'src', 'cpu'),
        ), ())
        prices = {name: Quantity(ticks, 'cp0_tick', 'test', 'test')
                  for name, ticks in [('pi', 10), ('rsp', 7), ('join', 2)]}
        self.assertEqual(12, dependency_critical_path(graph, prices))
        del prices['pi']
        self.assertEqual(9, dependency_critical_path(graph, prices))


if __name__ == '__main__':
    unittest.main()
