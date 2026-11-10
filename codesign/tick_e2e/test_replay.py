import json
import unittest

from .event_ir import Event, Graph
from .inventory import Quantity
from .replay import replay, perfetto_json
from .spec import UnpricedService


class ReplayTest(unittest.TestCase):
    def test_arbitration_and_dependencies(self):
        def e(key, deps=(), resources=('cpu',)):
            return Event(key, 'work', deps, resources, 'test', 'work')
        graph = Graph((e('b'), e('a'), e('c', ('a',), ('rsp',))), complete=True)
        price = {'work': Quantity(3, 'cp0_tick', 'test', 'fixture')}
        spans = replay(graph, price)
        self.assertEqual([(s.event_id, s.start, s.end) for s in spans],
                         [('a', 0, 3), ('b', 3, 6), ('c', 3, 6)])
        self.assertEqual(spans[1].wait_reason, 'resource')
        self.assertEqual(len(json.loads(perfetto_json(spans, 1))['traceEvents']), 3)
        with self.assertRaises(UnpricedService):
            replay(graph, {})
