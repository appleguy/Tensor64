"""Source-level PI poll gates must be optional, acyclic and cost-free."""
import unittest
from codesign.event_sim.g3_pi_poll import pi_poll_fences
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence


class G3PiPollTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_sequence(
            Spec.from_dict(supported()), 2, first_token=False,
            expanded_g3=True, cross_token_prefetch=True)

    def test_physical_poll_edges_and_opt_in(self):
        original = {e.id: e for e in self.graph.events}
        modified = pi_poll_fences(self.graph)
        by_id = {e.id: e for e in modified.events}
        self.assertEqual(original['t1.load02.shared'].prerequisites,
                         {e.id: e for e in self.graph.events}['t1.load02.shared'].prerequisites)
        self.assertNotIn('t1.token.input_decode', original['t1.load02.shared'].prerequisites)
        self.assertIn('t1.token.input_decode', by_id['t1.load02.shared'].prerequisites)
        self.assertIn('t1.pass03.ready', by_id['t1.load03.shared'].prerequisites)
        self.assertIn('t1.pass04.ready', by_id['t1.load04.shared'].prerequisites)
        self.assertIn('t1.pass15.ready', by_id['t1.load09.shared'].prerequisites)
        self.assertEqual(modified, pi_poll_fences(modified))
        self.assertEqual(self.graph, pi_poll_fences(self.graph,
                                                    input_before_load2=False,
                                                    next_pass_poll=False))
        self.assertEqual(len(modified.events), len(self.graph.events))
        self.assertEqual(modified.omissions, self.graph.omissions)

    def test_independent_mechanisms(self):
        only_input = pi_poll_fences(self.graph, next_pass_poll=False)
        only_poll = pi_poll_fences(self.graph, input_before_load2=False)
        by_input = {e.id: e for e in only_input.events}
        by_poll = {e.id: e for e in only_poll.events}
        self.assertNotIn('t1.pass03.ready', by_input['t1.load03.shared'].prerequisites)
        self.assertNotIn('t1.token.input_decode', by_poll['t1.load02.shared'].prerequisites)
        with self.assertRaises(TypeError):
            pi_poll_fences(self.graph, input_before_load2='yes')


if __name__ == '__main__':
    unittest.main()
