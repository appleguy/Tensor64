import json
import unittest

from codesign.tick_e2e.codec import dumps, loads
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.g3_recipe import compile_g3_reference


class CodecTest(unittest.TestCase):
    def test_full_graph_roundtrip(self):
        graph = compile_g3_reference()
        serialized = dumps(graph)
        self.assertEqual(loads(serialized), graph)
        self.assertEqual(dumps(loads(serialized)), serialized)

    def test_interrupt_alternatives_roundtrip_and_old_documents(self):
        trigger = Event('timer', 'timer', (), (), 'source')
        work = Event('work', 'compute', (), ('cpu',), 'source', 'svc',
                     interruptible_at=(2, 5), alt_group='path', alt_choice='a')
        irq = Event('irq', 'handler', ('timer',), ('cpu',), 'source', 'irqsvc',
                    kind='isr', triggered_by='timer', priority=1)
        graph = Graph((trigger, work, irq))
        self.assertEqual(loads(dumps(graph)), graph)
        doc = json.loads(dumps(graph))
        doc['events'][1]['interruptible_at'] = [5, 2]
        with self.assertRaises(ValueError):
            loads(json.dumps(doc))
        old = json.loads(dumps(Graph((trigger,))))
        for key in ('kind', 'triggered_by', 'interruptible_at', 'priority', 'alt_group', 'alt_choice'):
            del old['events'][0][key]
        self.assertEqual(loads(json.dumps(old)), Graph((trigger,)))

    def test_refuses_malformed_graph(self):
        for text in ('{}', '{"schema":"x","schema":"y"}', '[]'):
            with self.assertRaises(ValueError):
                loads(text)
        graph = Graph((Event('x', 'op', (), (), 'source'),))
        doc = json.loads(dumps(graph)); doc['events'][0]['prerequisites'] = ['missing']
        with self.assertRaises(ValueError):
            loads(json.dumps(doc))
        doc = json.loads(dumps(graph)); doc['events'][0]['extra'] = 'bad'
        with self.assertRaises(ValueError):
            loads(json.dumps(doc))


if __name__ == '__main__':
    unittest.main()
