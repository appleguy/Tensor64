import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import causality as c
import lease_model as lm
import run


class GatesTest(unittest.TestCase):
    def test_unpublished_route_and_commit_fail_closed(self):
        g = c.Gate(9, 469, 1)
        g.first_expert()
        with self.assertRaisesRegex(c.Unavailable, 'not published'): g.second_expert()
        with self.assertRaisesRegex(c.Unavailable, 'source unavailable'): g.publish_route1(6)
        with self.assertRaisesRegex(c.Unavailable, 'not accepted'): g.authorize_second_target()
        with self.assertRaisesRegex(c.Unavailable, 'cannot certify'): g.certify_full_schedule()
        g.first_kv(); g.first_shared(); g.publish_route1(6); g.second_expert()
        with self.assertRaisesRegex(c.Unavailable, 'prefix and causal KV'): g.evaluate_second()
        self.assertTrue(g.report()['symbolic_transfer_before_first_winner'])
        g.complete_first(); g.resolve_first(468)
        self.assertTrue(g.report()['discarded_second_transfer'])
        self.assertEqual(g.report()['model_expert_bytes'], 2 * lm.EXPERT)
        with self.assertRaisesRegex(c.Unavailable, 'not accepted'): g.authorize_second_target()
        with self.assertRaises(c.Unavailable): g.evaluate_second()

    def test_same_expert_and_acceptance(self):
        g = c.Gate(2, 468, 1)
        g.first_expert(); g.first_kv(); g.first_shared(); g.publish_route1(2)
        g.second_expert(); g.complete_first(); g.resolve_first(468)
        with self.assertRaisesRegex(c.Unavailable, 'not demonstrated'): g.authorize_second_target()
        self.assertEqual(g.report()['model_expert_bytes'], lm.EXPERT)
        self.assertFalse(g.report()['discarded_second_transfer'])
        self.assertEqual(g.report()['model_second_expert_transfer_bytes'], 0)

    def test_eos_and_unknown_draft(self):
        for draft in (None, 1):
            g = c.Gate(2, draft, 1)
            g.first_expert(); g.first_kv(); g.first_shared(); g.publish_route1(2)
            with self.assertRaisesRegex(c.Unavailable, 'draft unavailable'): g.second_expert()
        g = c.Gate(2, 468, 1)
        g.first_expert(); g.first_kv(); g.first_shared(); g.publish_route1(3)
        g.second_expert(); g.complete_first(); g.resolve_first(1)
        self.assertTrue(g.report()['discarded_second_transfer'])
        self.assertTrue(g.report()['stopped'])
        with self.assertRaises(c.Unavailable): g.authorize_second_target()
        with self.assertRaises(c.Unavailable): g.evaluate_second()
        h = c.Gate(2, 468, 1)
        h.first_expert(); h.first_kv(); h.first_shared(); h.complete_first(); h.resolve_first(1)
        with self.assertRaises(c.Unavailable): h.publish_route1(2)

    def test_host_evidence_and_pins(self):
        c.pin_sources()
        here = Path(__file__).parent
        selection = lm.parse_log(here/'lease-routes-20261113.log')
        cases = c.causal_cases(here/'causality-host-20261113.log')
        accepted = c.replay_gate(cases['accept_both'], selection['accept_both'], run.bound_eos())
        rejected = c.replay_gate(cases['reject_first'], selection['reject_first'], run.bound_eos())
        self.assertEqual((accepted['route0'], accepted['published_route1']), (9, 6))
        self.assertEqual((accepted['draft'], accepted['target_winner']), (468, 468))
        self.assertEqual((rejected['draft'], rejected['target_winner']), (469, 468))
        self.assertTrue(rejected['observed_serial_candidate1_discarded'])
        self.assertEqual(rejected['observed_serial_candidate1_select_calls'], 20)
        bad = dict(cases['accept_both'], publish_after_selects='0')
        with self.assertRaisesRegex(ValueError, 'route/order'):
            c.replay_gate(bad, selection['accept_both'], run.bound_eos())
        bad = dict(cases['accept_both'], second_current='0,0,0,0,0,0,0,0,0,0')
        with self.assertRaisesRegex(ValueError, 'next-route'):
            c.replay_gate(bad, selection['accept_both'], run.bound_eos())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'changed'; path.write_text('changed')
            with patch.object(c, 'PINS', {path: '0'*64}):
                with self.assertRaisesRegex(ValueError, 'source drift'): c.pin_sources()


if __name__ == '__main__':
    unittest.main()
