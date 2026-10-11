"""Analytical reconciliation and non-conflation of Q1/hybrid memory."""
import unittest

from experiments.t64_quality.hybrid_rdram_ledger_256 import (
    RUNTIME_PROXIES, candidates, ledger, report,
)
from experiments.t64_quality.tiered_memory_policy import (
    HOT_CONTEXT_TOKENS, PROVISIONAL_SAFETY_BYTES, RDRAM_BYTES,
)


class HybridLedgerTests(unittest.TestCase):
    def test_itemized_budget_reconciles(self):
        rows = report()["candidates"]
        self.assertEqual(len(rows), 4)
        for row in rows.values():
            self.assertEqual(sum(row["items_bytes"].values()), row["accounted_bytes"])
            self.assertEqual(row["accounted_bytes"] + row["remaining_after_proxies_bytes"], RDRAM_BYTES)
            self.assertEqual(row["items_bytes"]["hot_kv_int8_256_tokens"],
                             HOT_CONTEXT_TOKENS * row["kv_bytes_per_token"])
            self.assertGreater(row["pi_stream_bytes_per_token_estimated"], 0)

    def test_shared_2kv_reduces_kv_without_changing_model_buffer(self):
        base = ledger(candidates()["baseline_unshared_2kv_top2"])
        shared = ledger(candidates()["shared_2kv_top2"])
        self.assertEqual(base["items_bytes"]["hot_kv_int8_256_tokens"], 786432)
        self.assertEqual(shared["items_bytes"]["hot_kv_int8_256_tokens"], 262144)
        self.assertEqual(base["items_bytes"]["resident_weights_4bit_hypothesis"],
                         shared["items_bytes"]["resident_weights_4bit_hypothesis"])
        self.assertEqual(shared["remaining_after_proxies_bytes"] -
                         base["remaining_after_proxies_bytes"], 512 * 1024)

    def test_mqa_and_top1_tradeoffs(self):
        shared = ledger(candidates()["shared_2kv_top2"])
        mqa = ledger(candidates()["shared_mqa_top2"])
        top1 = ledger(candidates()["shared_2kv_top1"])
        self.assertLess(mqa["items_bytes"]["hot_kv_int8_256_tokens"],
                        shared["items_bytes"]["hot_kv_int8_256_tokens"])
        self.assertLess(top1["items_bytes"]["expert_double_buffer"],
                        shared["items_bytes"]["expert_double_buffer"])
        self.assertEqual(RUNTIME_PROXIES["unallocated_safety_headroom"],
                         PROVISIONAL_SAFETY_BYTES)

    def test_q1_reference_not_automatically_assumed(self):
        self.assertNotIn("comparison_only_q1_linker_map", report())
        self.assertEqual(report()["classification"],
                         "ANALYTICAL_ONLY_NOT_HYBRID_BUILD_OR_PHYSICAL_MEASUREMENT")


if __name__ == "__main__":
    unittest.main()
