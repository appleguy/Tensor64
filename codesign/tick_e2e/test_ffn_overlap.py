import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.g3_recipe import compile_g3_reference


class ExpertOverlapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_g3_reference()
        cls.events = {e.id: e for e in cls.graph.events}

    def test_queued_commands_and_shared_overlap(self):
        e = self.events
        self.assertIn('p00.expert_syncpoint', e['p00.swiglu_shared'].prerequisites)
        self.assertNotIn('p00.eu.execute', e['p00.swiglu_shared'].prerequisites)
        self.assertIn('p00.eu.execute', e['p00.expert_sync_done'].prerequisites)
        self.assertIn('p00.swiglu_shared', e['p00.expert_sync_done'].prerequisites)
        self.assertIn('p00.expert_sync_done', e['p00.shared_down_quant'].prerequisites)
        self.assertIn('p00.eg.raw@0', e['p00.eg.execute'].writes)
        self.assertIn('p00.eg.raw@0', e['p00.eg.unpack'].reads)
        self.assertIn('ring0.expert@0', e['p00.eg.execute'].reads)

    def test_expert_buffer_lifetime(self):
        events = list(self.graph.events)
        index = next(i for i, e in enumerate(events) if e.id == 'p01.eg.unpack')
        events[index] = replace(events[index], reads=('p00.eg.raw@0',))
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(tuple(events), self.graph.leases)


if __name__ == '__main__':
    unittest.main()
