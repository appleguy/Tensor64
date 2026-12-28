"""Position, rank, placement and byte checks for prefill through prediction zero."""
from io import StringIO
import unittest

from . import v6_prefill_traffic as p
from .test_v6_weight_layout import fixture
from .v6_weight_layout import make_mix


A = (0, 1, 2, 3)
B = (4, 5, 6, 7)


def step(name, groups):
    flat = ",".join(str(x) for g in groups for x in g)
    return f"STEP\t{name}\t4\tfree\t0\t18\t21\t{flat}\n"


class PrefillTraffic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = make_mix({"Q4_K_M": fixture("Q4"), "Q8_0": fixture("Q8_0")}, "V8")

    def test_first_prediction_matches_one_position_layout(self):
        row = p.prefill_traffic([18], [A]*12, self.layout)
        self.assertEqual(row["pi_bytes"], self.layout["pi8"])
        self.assertEqual(row["requested_bytes"], self.layout["one_embedding_plus_active"])
        self.assertEqual(row["sd_bytes"], 34_283_520)
        self.assertEqual(row["sd_jobs"], 48*6)
        self.assertEqual(row["sd_sectors"]*512, row["sd_bytes"])
        first, second = row["cart_stage_offsets"]
        self.assertGreaterEqual(second-first, max(self.layout["bundle_bytes"]))
        self.assertEqual((first % p.PAGE, second % p.PAGE), (0, 0))
        self.assertEqual(row["kv_write_bytes"], 12_288)
        self.assertEqual(row["kv_read_bytes"], 12_288)
        self.assertEqual(row["scalar_kv_read_bytes"], 3*12_288)
        self.assertEqual(row["pi_floor_ms"], row["pi_bytes"]/51_100)
        self.assertEqual(row["transport_floor_ms"], row["sd_bytes"]/23_110)
        faster = p.prefill_traffic([18], [A]*12, self.layout, sd_mb_s=50)
        self.assertEqual(faster["transport_floor_ms"], faster["pi_floor_ms"])

    def test_retains_early_groups_in_order_and_ignores_decode(self):
        prompts = p.read_prompts(["PROMPT\ta\t17,18\n", "OUT\ta\t21,7\n"])
        original = (B,) + (A,)*11 + (A[::-1],)*12
        lines = [step("a", original), "STEP\ta\t4\tfree\t1\t21\t7\tignored\n"]
        groups = p.read_step_zero(lines, prompts)["a"]
        self.assertEqual(groups, original)
        row = p.prefill_traffic(prompts["a"], groups, self.layout, pi_mb_s=100, sd_mb_s=10)
        self.assertEqual(row["layer_loads"], [8] + [4]*11)
        self.assertEqual(row["expert_calls"], 96)
        self.assertEqual(row["expert_bytes"], 34_283_520 + 4*764_928)
        self.assertEqual(row["embedding_bytes"], 2*8*630)
        self.assertEqual(row["head_bytes"], 20_160_000)
        self.assertEqual(row["transport_floor_ms"], row["sd_bytes"]/10_000)

    def test_tile_tail_reloads_and_kv_stays_causal(self):
        prompt = [18]*33
        routes = [A]*(33*12)
        for batch, tiles in ((1, 33), (8, 5), (16, 3), (32, 2)):
            row = p.prefill_traffic(prompt, routes, self.layout, batch=batch)
            self.assertEqual(row["tiles"], tiles)
            self.assertEqual(row["expert_loads"], 48*tiles)
            self.assertEqual(row["attention_bytes"], 11_796_480*tiles)
            self.assertEqual(row["fp32_read_bytes"], (961_536-3072)*tiles + 3072)
            self.assertEqual(row["readout_rows"], 1)
            self.assertEqual(row["readout_index"], 32)
            self.assertEqual(row["pi_bytes"], 33*5040 + 46_080_000*tiles + 20_160_000)
            self.assertEqual(row["kv_read_bytes"], 12_288*sum(range(1, 34)))
            self.assertEqual(row["scalar_kv_read_bytes"], 3*row["kv_read_bytes"])
            self.assertEqual(row["kv_write_bytes"], 33*12_288)

    def test_whole_panel_independent_of_file_order(self):
        names = [f"b{i:02d}" for i in range(1, 65)]
        tape = StringIO("".join(f"PROMPT\t{name}\t18\n" for name in names))
        trace = StringIO("".join(step(name, [A]*12) for name in reversed(names)))
        results = p.broad64(tape, trace, self.layout)
        self.assertEqual(tuple(results), (1, 8, 16, 32))
        for batch in results.values():
            self.assertEqual(set(batch), set(names))
            self.assertEqual(sum(r["expert_loads"] for r in batch.values()), 64*48)
        with self.assertRaises(ValueError):
            p.broad64(["PROMPT\tb01\t18"], [], self.layout)

    def test_reject_bad_turn_or_workload(self):
        other = make_mix({"Q4_K_M": fixture("Q4"), "Q8_0": fixture("Q8_0")}, "KV8")
        with self.assertRaises(ValueError):
            p.prefill_traffic([18], [A]*12, other)
        line = step("a", [A]*12)
        for lines, ids in (([], [18]), ([line, line], [18]), ([line], [19]),
                           ([line], [17, 18]), ([step("a", [(1, 1, 2, 3)]*12)], [18])):
            with self.assertRaises(ValueError):
                p.read_step_zero(lines, {"a": ids})
        for options in (dict(batch=0), dict(batch=33), dict(pi_mb_s=0), dict(sd_mb_s=float("nan"))):
            with self.assertRaises(ValueError):
                p.prefill_traffic([18], [A]*12, self.layout, **options)
        for length, count in ((0, 0), (128, 128*12), (2, 12), (1, 24)):
            with self.assertRaises(ValueError):
                p.prefill_traffic([18]*length, [A]*count, self.layout)


if __name__ == "__main__":
    unittest.main()

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.4
