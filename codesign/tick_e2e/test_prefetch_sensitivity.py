"""Regression tests for token-boundary PI weight prefetch."""
import unittest
from dataclasses import replace

from .event_ir import Graph
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence

class CrossTokenPrefetchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = Spec.from_dict(supported())
        cls.serial = compile_sequence(spec, 2)
        cls.overlap = compile_sequence(spec, 2, cross_token_prefetch=True)

    def test_retimed_edges_and_fifo_change_only_expected_events(self):
        old = {e.id: e for e in self.serial.events}
        new = {e.id: e for e in self.overlap.events}
        changed = {k for k in old if old[k] != new[k]}
        expected = {f't{token}.load{k:02d}.shared' for token in range(2)
                    for k in range(10) if token or k}
        expected |= {f't1.load0{k}.expert_allowed' for k in range(3)}
        self.assertEqual(expected, changed)
        self.assertEqual(self.serial.leases, self.overlap.leases)
        self.assertEqual(old['t1.token.begin'], new['t1.token.begin'])
        self.assertEqual(len(self.serial.events), len(self.overlap.events))

    def test_ring_generation_reuse_and_releases(self):
        rows={e.id: e for e in self.overlap.events}
        for k,prev in [(0,15),(1,18),(2,19)]:
            shared=rows[f't1.load0{k}.shared']
            expert=rows[f't1.load0{k}.expert_allowed']
            self.assertNotIn('t1.token.input_decode', shared.prerequisites)
            self.assertNotIn('t1.token.input_decode', expert.prerequisites)
            self.assertIn(f't0.p{prev:02d}.shared_retired', shared.prerequisites)
            self.assertIn(f't0.p{prev:02d}.retired', expert.prerequisites)
            self.assertIn('t1.token.prior_routes_published', shared.prerequisites)

    def test_lease_validation_rejects_missing_shared_or_expert_guard(self):
        events={e.id:e for e in self.overlap.events}
        for key,release in [
            ('t1.load00.shared','t0.p15.shared_retired'),
            ('t1.load00.expert_allowed','t0.p15.retired')]:
            victim=events[key]
            forged=tuple(replace(e, prerequisites=tuple(x for x in e.prerequisites if x != release))
                         if e.id == key else e for e in self.overlap.events)
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError,'region reused before prior release'):
                    Graph(forged, self.overlap.leases, omissions=self.overlap.omissions)

    def test_prefetch_respects_logical_pi_chain_order(self):
        rows = {e.id: e for e in self.overlap.events}
        self.assertIn('t0.load09.expert', rows['t1.load00.shared'].prerequisites)
        for k in range(1, 10):
            self.assertIn(f't1.load{k-1:02d}.expert', rows[f't1.load{k:02d}.shared'].prerequisites)

    def test_boolean_flags(self):
        spec=Spec.from_dict(supported())
        for kw in ('cross_token_prefetch', 'expanded_g3'):
            with self.subTest(flag=kw), self.assertRaises(TypeError):
                compile_sequence(spec, 2, **{kw: 1})
        with self.assertRaisesRegex(ValueError, 'input/SD handoff'):
            compile_sequence(spec, 2, cross_token_prefetch=True, sd_job=True)
        with self.assertRaisesRegex(ValueError, 'cannot both expand'):
            compile_sequence(spec, 2, expanded_g3=True, full_dma=True)

if __name__ == '__main__':
    unittest.main()
