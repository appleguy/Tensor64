import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence


class TokenSequenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_sequence(Spec.from_dict(supported()), 2)
        cls.events = {event.id: event for event in cls.graph.events}

    def test_cross_token_dependencies(self):
        for current, prior in [('token.begin', 'token.bookkeeping_and_sync'),
                               ('token.input_id', 'token.sample_t75'),
                               ('token.input_history', 'token.history_observe'),
                               ('token.prior_routes_published', 'token.next_routes_published')]:
            self.assertIn('t0.' + prior, self.events['t1.' + current].prerequisites)
        self.assertEqual(len([e for e in self.graph.events if e.operation == 'pi_weight']), 40)
        self.assertEqual(len([lease for lease in self.graph.leases if lease.region.startswith('ring')]), 40)
        self.assertFalse(self.graph.complete)

    def test_ring_rotation_and_safety(self):
        self.assertEqual(self.events['t0.load09.shared'].writes, ('ring0.shared@3',))
        self.assertEqual(self.events['t1.load00.shared'].writes, ('ring1.shared@3',))
        self.assertEqual(self.events['t1.p00.q.rsp0'].reads, ('ring1.shared@3',))
        # Cross-token overwrite with a forged lifetime is rejected.
        leases = list(self.graph.leases)
        i = next(i for i, lease in enumerate(leases) if lease.acquire == 't1.load00.shared')
        leases[i] = replace(leases[i], generation=2)
        with self.assertRaises(ValueError):
            Graph(self.graph.events, tuple(leases))

    def test_invalid(self):
        spec = Spec.from_dict(supported())
        for count in (0, -1, True):
            with self.assertRaises(ValueError):
                compile_sequence(spec, count)


if __name__ == '__main__':
    unittest.main()
