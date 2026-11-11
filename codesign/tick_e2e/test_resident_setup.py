import unittest
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .resident_assets import attach
from .resident_setup import stage_head


class ResidentSetupTest(unittest.TestCase):
    def test_source_head_load_and_slices(self):
        graph = stage_head(attach(compile_g3_reference()), rom_base=0x1000fff0)
        events = {e.id: e for e in graph.events}
        chunks = [e for e in graph.events if e.operation == 'head_setup_pi_chunk']
        self.assertEqual(16, chunks[0].size.value)
        self.assertEqual(33024 + 1056768, sum(e.size.value for e in chunks))
        self.assertTrue(all(e.size.value <= 65536 for e in chunks))
        self.assertTrue(any(len(e.writes) == 2 for e in chunks))
        self.assertEqual((chunks[-1].id,), events['head_setup.invalidate'].prerequisites)
        self.assertIn('head_setup.invalidate', events['token.begin'].prerequisites)
        for name in ('head_a', 'head_b'):
            self.assertEqual(('head_setup.invalidate',), events['token.asset_ready.' + name].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertFalse(graph.complete)
        with self.assertRaises(ValueError):
            stage_head(graph, rom_base=0x10000000)

    def test_invalid_addresses_and_missing_residency(self):
        graph = attach(compile_g3_reference())
        for base in (0x10000001, 0x137f0000, 0x13fd0000, True):
            with self.assertRaises(ValueError):
                stage_head(graph, rom_base=base)
        with self.assertRaises(ValueError):
            stage_head(compile_g3_reference(), rom_base=0x10000000)
