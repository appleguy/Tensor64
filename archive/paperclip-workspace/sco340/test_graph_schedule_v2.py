"""Checkpoint schedule tests; not numerical or target parity."""
import hashlib
import json
from pathlib import Path
import unittest
from graph_schedule_v2 import schedule
from graph_trace_v2 import trace

ARCH = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json')
HASH = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'

class Schedule(unittest.TestCase):
    def test_checkpoint_schedule(self):
        data = ARCH.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), HASH)
        steps = schedule(json.loads(data))
        self.assertEqual([s.step for s in steps], list(range(20)))
        self.assertEqual([s.block for s in steps], [0,1,0,1,2,3,2,3,4,5,4,5,6,7,6,7,8,9,8,9])
        self.assertEqual([s.router for s in steps], [s.block for s in steps])
        self.assertEqual([s.step for s in steps if s.route_compute], [0,1,4,5,8,9,12,13,16,17])
        self.assertEqual([s.step for s in steps if s.kv_reuse], [2,3,6,7,10,11,14,15,18,19])
        self.assertEqual([s.step for s in steps if s.engram], [0])
        self.assertEqual(hashlib.sha256(ARCH.read_bytes()).hexdigest(), HASH)

    def test_nonuniform_and_per_step(self):
        cfg = dict(n_groups=2, n_physical_layers=2, loops_per_group=[3,1], loops=2,
                   route_mode='per_step', kv_share_loops=False, engram_after_step=4)
        steps = schedule(cfg)
        self.assertEqual([s.step for s in steps], [0,1,2,3,6,7])
        self.assertEqual([s.router for s in steps], [0,1,2,3,6,7])
        self.assertTrue(all(s.route_compute and not s.kv_reuse for s in steps))
        self.assertEqual([s.step for s in steps if s.engram], [6])
        cfg['loops_per_group'] = [1]
        with self.assertRaises(ValueError): schedule(cfg)

    def test_memory_enablement_and_v2_replacement(self):
        cfg = json.loads(ARCH.read_bytes())
        self.assertFalse(cfg['use_engram'])
        self.assertIsNotNone(cfg['engram_v2'])
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 1)
        cfg['engram_v2'] = None
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 0)
        cfg['use_engram'] = True
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 1)

    def test_runtime_memory_mute_preserves_other_schedule_events(self):
        cfg = json.loads(ARCH.read_bytes())
        active, muted = schedule(cfg), schedule(cfg, engram_muted=True)
        self.assertEqual(sum(s.engram for s in active), 1)
        self.assertFalse(any(s.engram for s in muted))
        self.assertEqual([s.__dict__ | {'engram': False} for s in active],
                         [s.__dict__ for s in muted])
        events = trace(cfg, 'none')
        self.assertEqual([e for e in events if e[0] != 'engram'],
                         trace(cfg, 'none', engram_muted=True))
        with self.assertRaises(ValueError):
            schedule(cfg, engram_muted=1)

if __name__ == '__main__': unittest.main()
