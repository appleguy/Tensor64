"""Check the linked heap, high readout guards and phase fences."""
import unittest
from . import v6_runtime_memory as m
from .v6_prefill_schedule import workspace


class Memory(unittest.TestCase):
    def test_physical_arena_and_guards(self):
        for n in (32,43):
            r=m.ownership(workspace(n),offline=True)
            self.assertEqual(r["head_bytes"],161536)
            self.assertEqual(r["head_dma_bytes"],20160000)
            self.assertEqual(r["head_guards"],256)
            self.assertEqual(r["heap_cap"],0x600000)
            self.assertTrue(r["unusable_absolute_malloc"])
            self.assertGreater(r["heap_budget"],614400)
            self.assertEqual(m.ownership(workspace(n),upper_heap=True)["heap_floor"],0x633b80)
        with self.assertRaises(ValueError):
            m.ownership(workspace(43),heap_break=0x600001)
        with self.assertRaises(ValueError):
            m.ownership(workspace(43),display=[(0x61ffff,2)])
        with self.assertRaises(ValueError):
            m.frame_plan(m.HEAD,[m.PAYLOAD+8])

    def test_no_bank_cutover_with_live_work(self):
        for field in ("sp_halted","dma_idle","outputs_retired"):
            flags=dict(sp_halted=True,dma_idle=True,outputs_retired=True)
            flags[field]=False
            with self.assertRaises(ValueError):
                m.dmem("dual_q6",**flags)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.43
