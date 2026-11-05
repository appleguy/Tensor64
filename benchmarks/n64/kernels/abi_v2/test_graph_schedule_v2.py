import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic schedule tests; not numerical or target parity."""
import hashlib
import json
from pathlib import Path
import unittest
from benchmarks.n64.kernels.abi_v2.graph_schedule_v2 import schedule
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import trace

from copy import deepcopy
from benchmarks.n64.kernels.abi_v2._test_reference import SYNTHETIC_CONFIG

class Schedule(unittest.TestCase):
    def test_synthetic_schedule(self):
        steps = schedule(deepcopy(SYNTHETIC_CONFIG))
        self.assertEqual([s.step for s in steps], list(range(20)))
        self.assertEqual([s.block for s in steps], [0,1,0,1,2,3,2,3,4,5,4,5,6,7,6,7,8,9,8,9])
        self.assertEqual([s.router for s in steps], [s.block for s in steps])
        self.assertEqual([s.step for s in steps if s.route_compute], [0,1,4,5,8,9,12,13,16,17])
        self.assertEqual([s.step for s in steps if s.kv_reuse], [2,3,6,7,10,11,14,15,18,19])
        self.assertEqual([s.step for s in steps if s.engram], [0])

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
        cfg = deepcopy(SYNTHETIC_CONFIG)
        self.assertFalse(cfg['use_engram'])
        self.assertIsNotNone(cfg['engram_v2'])
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 1)
        cfg['engram_v2'] = None
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 0)
        cfg['use_engram'] = True
        self.assertEqual(sum(s.engram for s in schedule(cfg)), 1)

    def test_runtime_memory_mute_preserves_other_schedule_events(self):
        cfg = deepcopy(SYNTHETIC_CONFIG)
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
