"""HOST instrumentation tests; all tokens and route IDs are synthetic."""
from copy import deepcopy
from dataclasses import replace
import unittest

from fixtures import CASES, make_trace
from joint_trace import (Geometry, MODES, POLICIES, Policy, SERIAL, acceptance,
                         analyze, build_graph, reference_row, schedule, validate_trace)


class AcceptanceTests(unittest.TestCase):
    def test_reject_each_position_full_accept_bonus_and_budget(self):
        for width in (1, 2, 4, 8):
            proposals = list(range(10, 10 + width))
            for a in range(width + 1):
                predictions = proposals + [99]
                if a < width:
                    predictions[a] = 77
                r = acceptance(proposals, predictions, 100)
                self.assertEqual(r["accepted_prefix"], a)
                self.assertEqual(r["committed_outputs"], a + 1)
                self.assertEqual(r["correction_tokens"], int(a < width))
                self.assertEqual(r["bonus_tokens"], int(a == width))
                self.assertEqual(sum(r["reached"]), min(a + 1, width))
            tail = acceptance(proposals, proposals + [99], 1)
            self.assertEqual(tail["committed_outputs"], 1)
            self.assertEqual(tail["bonus_tokens"], 0)
            self.assertEqual(tail["retained_input_rows"], 1)

    def test_eos_and_no_draft(self):
        r = acceptance([1, 0, 2], [1, 0, 2, 3], 100, eos_token=0)
        self.assertEqual(r["emitted_tokens"], [1, 0])
        self.assertEqual(r["bonus_tokens"], 0)
        self.assertEqual(acceptance([], [3], 100)["target_only_tokens"], 1)
        self.assertEqual(acceptance([7], [0, 4], 100, 0)["emitted_tokens"], [0])

    def test_bonus_requires_real_row(self):
        with self.assertRaisesRegex(ValueError, "K\\+1"):
            acceptance([1, 2], [1, 2], 10)


class ScheduleTests(unittest.TestCase):
    def test_all_widths_fixtures_policies_match_scalar(self):
        for fixture in CASES:
            for width in (1, 2, 4, 8):
                trace = make_trace(fixture, width, total_outputs=11)
                for policy in POLICIES:
                    with self.subTest(fixture=fixture, width=width, policy=policy.name):
                        r = analyze(trace, policy)
                        self.assertEqual(r["output_digest"], trace["expected_output_digest"])
                        self.assertEqual(r["counts"]["committed_outputs"], 11)
                        self.assertEqual(r["counts"]["total_bytes"], sum(r["counts"][k] for k in
                                         ["pi_input", "pi_shared", "pi_head", "pi_expert", "sd_engram"]))

    def test_route_modes_and_no_oracle_prefetch(self):
        for mode in MODES:
            trace = make_trace("high_accept_high_reuse", 4, mode, total_outputs=5)
            for policy in POLICIES:
                r = analyze(trace, policy)
                for step in r["steps"]:
                    for route in step["schedule"]["route_records"]:
                        self.assertLess(route["ready_ordinal"], route["load_or_hit_ordinal"])
            graph = trace["steps"][0]["events"]
            with self.assertRaisesRegex(ValueError, "not yet available"):
                schedule(graph, Geometry(), POLICIES[2], ["expert:1:0"])

    def test_forged_early_route_rejected(self):
        trace = make_trace("high_accept_high_reuse", 2, "prev_token")
        route = next(e for e in trace["steps"][0]["events"] if e["id"] == "route:1:0")
        route["deps"] = []; route["source"] = None
        with self.assertRaisesRegex(ValueError, "causal source"):
            analyze(trace, POLICIES[1])

    def test_finite_reload_exceeds_union(self):
        g = Geometry()
        trace = make_trace("alternating_cache_thrash", 8, "prev_token", total_outputs=9)
        finite = analyze(trace, POLICIES[2])
        ideal = analyze(trace, POLICIES[1])
        self.assertGreater(finite["counts"]["expert_loads"], finite["counts"]["expert_union_count"])
        self.assertGreater(finite["counts"]["pi_expert"], ideal["counts"]["pi_expert"])
        self.assertLessEqual(finite["live_peak_bytes"]["expert_staging"], g.expert_bytes)

    def test_live_capacity_exhaustion_rejected(self):
        trace = make_trace("high_accept_high_reuse", 8)
        with self.assertRaisesRegex(ValueError, "capacity exceeded"):
            analyze(trace, replace(POLICIES[2], live_limit_bytes=1000))

    def test_finite_one_row_equals_serial_when_no_tail(self):
        trace = make_trace("high_accept_low_reuse", 2, total_outputs=9)
        r = analyze(trace, SERIAL)
        self.assertEqual(r["traffic_ratio_to_serial"], 1.0)
        self.assertEqual(r["byte_policy_verdict"], "REJECT")

    def test_low_accept_high_reuse_is_not_amortization(self):
        r = analyze(make_trace("low_accept_high_reuse", 8), POLICIES[1])
        self.assertEqual(r["counts"]["accepted_tokens"], 0)
        self.assertEqual(r["byte_policy_verdict"], "REJECT")
        self.assertGreater(r["traffic_ratio_to_serial"], 1)

    def test_high_accept_low_reuse_has_no_expert_savings(self):
        r = analyze(make_trace("high_accept_low_reuse", 8, total_outputs=9), POLICIES[1])
        self.assertEqual(r["counts"]["pi_expert"], r["counts"]["serial_pi_expert"])
        self.assertEqual(r["counts"]["expert_reloads"], 0)

    def test_wrong_serial_commit_is_a_kill(self):
        trace = make_trace("mixed_prefixes", 4)
        trace["steps"][0]["serial_emitted_tokens"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "serial.*mismatch|disagrees with serial"):
            analyze(trace, POLICIES[2])

    def test_wrong_serial_state_is_a_kill(self):
        trace = make_trace("mixed_prefixes", 4)
        trace["steps"][0]["serial_state_signatures"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "serial committed state"):
            analyze(trace, POLICIES[2])

    def test_train_lockbox_unknown_role_fail_closed(self):
        for role in ("train", "lockbox", "locked", "selection", None):
            trace = make_trace("no_draft", 1)
            trace["role"] = role
            with self.assertRaisesRegex(ValueError, "public synthetic"):
                validate_trace(trace)

    def test_zero_denominator_duplicate_and_missing_dependency_rejected(self):
        trace = make_trace("no_draft", 1)
        trace["steps"] = []
        from joint_trace import digest
        trace["expected_output_digest"] = digest([])
        with self.assertRaisesRegex(ValueError, "zero output denominator"):
            analyze(trace, POLICIES[2])
        trace = make_trace("no_draft", 1)
        graph = trace["steps"][0]["events"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            schedule(graph + [graph[0]], Geometry(), POLICIES[2])
        graph[0]["deps"] = ["nonexistent"]
        with self.assertRaisesRegex(ValueError, "missing dependency"):
            schedule(graph, Geometry(), POLICIES[2])

    def test_trace_roundtrip_and_deterministic_order(self):
        import json
        trace = make_trace("mixed_prefixes", 4)
        one = analyze(trace, POLICIES[2])
        two = analyze(json.loads(json.dumps(trace)), POLICIES[2])
        self.assertEqual(one, two)
        step = trace["steps"][0]
        order = [e["id"] for e in one["steps"][0]["schedule"]["journal"]]
        forced = schedule(step["events"], Geometry(), POLICIES[2], order)
        self.assertEqual(forced, one["steps"][0]["schedule"])

    def test_transaction_chain_and_bonus_row_binding(self):
        trace = make_trace("mixed_prefixes", 4)
        trace["steps"][1]["inputs"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "anchor mismatch"):
            analyze(trace, POLICIES[2])
        trace = make_trace("mixed_prefixes", 4)
        trace["steps"][0]["events"][0]["value"] ^= 1
        with self.assertRaisesRegex(ValueError, "branch input binding"):
            analyze(trace, POLICIES[2])

    def test_source_geometry_serial_identity(self):
        g = Geometry(layers=10, experts=10, expert_bytes=495360,
                     shared_bytes_per_layer=875136, head_bytes=1089792,
                     input_row_bytes=272, engram_requests_per_row=8)
        r = analyze(make_trace("no_draft", 1, total_outputs=1, geometry=g), SERIAL)
        self.assertEqual(r["counts"]["total_bytes"], 14799120)
        self.assertEqual(r["counts"]["pi_input"], 272)
        self.assertEqual(r["counts"]["sd_engram"], 4096)

    def test_ratio_uses_joint_totals_and_exposes_sparse_tails(self):
        r = analyze(make_trace("mixed_prefixes", 8, total_outputs=33), POLICIES[2])
        totals_ratio = sum(s["schedule"]["total_bytes"] for s in r["steps"]) / sum(s["commit"]["committed_outputs"] for s in r["steps"])
        mean_ratio = sum(s["schedule"]["total_bytes"] / s["commit"]["committed_outputs"] for s in r["steps"]) / len(r["steps"])
        self.assertEqual(r["bytes_per_committed_output"], totals_ratio)
        self.assertNotEqual(totals_ratio, mean_ratio)
        self.assertTrue(r["positions"][-1]["sparse_tail"])

    def test_dropped_causal_resident_dependency_rejected(self):
        trace = make_trace("high_accept_high_reuse", 2)
        resident = next(e for e in trace["steps"][0]["events"] if e["id"] == "resident:1:0")
        resident["deps"].remove("resident:0:0")
        with self.assertRaisesRegex(ValueError, "resident dependency"):
            analyze(trace, POLICIES[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
