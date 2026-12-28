"""A small synthetic checkpoint where the first retry differs from steady polling."""
import unittest

from .v6_split_reconcile import reconcile


class Reconciliation(unittest.TestCase):
    def setUp(self):
        self.base = dict(consumer=[[100, 150]], high=[99, 110], low=[170, 190], probe=[],
                         high_ack=[150, 157], low_issue=[], low_ack=[], reads417=[[160, 162], [194, 196]],
                         issue108=[202, 204], consumer109=[300, 330], reads110=[[332, 334]], retry={},
                         sd418=[180, 314], b110=[341, 370], ack777216=[396, 400], readout=500, ticks=700)
        self.row = dict(consumer=[[100, 120], [132, 162]], high=[99, 110], low=[131, 151],
                        probe=[[120, 123]], high_ack=[123, 130], low_issue=[[130, 132]], low_ack=[[162, 164]],
                        reads417=[[167, 169], [173, 175]], issue108=[181, 183], consumer109=[279, 309],
                        reads110=[[311, 313], [325, 327]], retry=dict(sd=1, controller=6, cpu=5),
                        sd418=[180, 314], b110=[331, 360], ack777216=[386, 390], readout=490, ticks=690)
        local = dict(hit=True, sample=120, high_join=130, low_len=131, low_wire_end=151,
                     consumer_end=162, low_join=164, saved=13)
        prior = dict(retry_count=1, retry_debit=11, raw_end=314, visible_sample_threshold=320,
                     net_saved=2, b110_join=368, final_ack_time=398)
        self.fixed = dict(local_clocks=dict(nominal=local), variants=dict(nominal=prior),
                          original_b110_join=370, original_final_ack=400, high_wire=[99, 110],
                          low_sync=[170, 190], consumer=[100, 150], nominal_read=[332, 334])
        self.host = {k: dict(count=v) for k, v in {
            "read_join->sync": 8, "sync->read_pi": 4, "read_join->read_pi": 4,
            "read_consume->idle": 12, "idle->idle": 9, "read_consume->sync": 7, "idle->sync": 4}.items()}

    def test_first_retry_and_entry(self):
        result = reconcile(self.base, self.row, self.fixed, self.host)
        self.assertEqual(result["actual"], 13+8-14+3)
        self.assertEqual(result["difference"], 8+(11-14)+3)
        self.assertEqual(result["retry_margin"], 6)
        self.assertEqual(result["work"], 50)

    def test_rejects_duplicate_cost_and_changed_endpoint(self):
        for change in (dict(low_ack=[[162, 164], [164, 166]]), dict(consumer=[[100, 120], [131, 162]]),
                       dict(retry=dict(sd=1, controller=6, cpu=11)), dict(ack777216=[386, 391]),
                       dict(ticks=689), dict(reads417=[[167, 169]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconcile(self.base, self.row | change, self.fixed, self.host)

    def test_fixed_cadence_does_not_price_first_idle(self):
        self.host["read_consume->idle"]["count"] = 9
        with self.assertRaisesRegex(ValueError, "host clock"):
            reconcile(self.base, self.row, self.fixed, self.host)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.162
