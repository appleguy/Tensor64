"""Regression coverage for slot reuse in the G3 two-token diagnostic graph."""
import unittest
from unittest.mock import patch

from . import g3_recipe
from .analyze_ring_prefetch import ring_policy, serialized_baseline
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence


class RingRecipeTest(unittest.TestCase):
    def test_slot_reuse_and_serialized_baseline(self):
        for slots in (2, 3, 4):
            with self.subTest(slots=slots), patch.object(g3_recipe, 'RING_SLOTS', slots):
                graph = compile_sequence(Spec.from_dict(supported()), 2,
                                         first_token=False, cross_token_prefetch=True)
                baseline = serialized_baseline(graph)
                events = {e.id: e for e in baseline.events}
                # Startup slots may wait for input; the first recycled slot
                # must retain the prior owner's last shared consumer fence.
                self.assertIn('t1.token.input_decode',
                              events[f't1.load{slots-1:02d}.shared'].prerequisites)
                self.assertIn('t1.p02.shared_retired',
                              events[f't1.load{slots:02d}.shared'].prerequisites)
                self.assertIn('t1.p02.retired',
                              events[f't1.load{slots:02d}.expert_allowed'].prerequisites)
                self.assertEqual((f'ring{10 % slots}.shared@{10 // slots}',),
                                 events['t1.load00.shared'].writes)
                self.assertEqual(graph.leases, baseline.leases)
                self.assertEqual(graph.omissions, baseline.omissions)
                self.assertFalse(baseline.complete)
                # FIFO belongs to the prefetch policy, not this reference.
                self.assertNotIn('t1.load00.expert', events['t1.load01.shared'].prerequisites)
                prefetch = {e.id: e for e in graph.events}
                self.assertIn('t1.load00.expert', prefetch['t1.load01.shared'].prerequisites)

    def test_whole_slot_release_survives_baseline_transform(self):
        with patch.object(g3_recipe, 'RING_SLOTS', 2):
            graph = compile_sequence(Spec.from_dict(supported()), 2,
                                     first_token=False, cross_token_prefetch=True)
            whole = ring_policy(graph, whole_slot_release=True)
            for candidate in (whole, serialized_baseline(whole)):
                events = {e.id: e for e in candidate.events}
                self.assertIn('t0.p02.retired', events['t0.load02.shared'].prerequisites)
                self.assertNotIn('t0.p02.shared_retired', events['t0.load02.shared'].prerequisites)
                self.assertFalse(candidate.complete)
            events = {e.id: e for e in whole.events}
            self.assertIn('t0.p18.retired', events['t1.load00.shared'].prerequisites)

    def test_split_expert_ring_preserves_same_token_reuse_fence(self):
        with patch.object(g3_recipe, 'RING_SLOTS', 3):
            graph = compile_sequence(Spec.from_dict(supported()), 2,
                                     first_token=False, cross_token_prefetch=True)
            split = ring_policy(graph, expert_slots=2)
            for candidate in (split, serialized_baseline(split, expert_slots=2)):
                events = {e.id: e for e in candidate.events}
                self.assertIn('t1.p02.retired', events['t1.load02.expert_allowed'].prerequisites)
                self.assertEqual(('ring0.expert@5',), events['t1.load00.expert'].writes)
                self.assertEqual(('ring1.shared@3',), events['t1.load00.shared'].writes)
                self.assertIn('ring0.expert@5', events['t1.p00.eg.execute'].reads)
                self.assertFalse(candidate.complete)
            self.assertEqual({'ring0.expert', 'ring1.expert'},
                             {l.region for l in split.leases if l.region.endswith('.expert')})
            for invalid in (1, 4, True):
                with self.assertRaises(ValueError):
                    ring_policy(graph, expert_slots=invalid)
            with self.assertRaises(ValueError):
                ring_policy(graph, expert_slots=2, whole_slot_release=True)
            with self.assertRaises(TypeError):
                ring_policy(graph, whole_slot_release=1)


if __name__ == '__main__':
    unittest.main()
