"""Exercise the physical projection scorer via the shared wire decoder."""
import unittest

from scripts.test_v6_qkv_train import receipt, runner, TARGET
from .v6_qkv_price import panel
from .v6_stream_price import PINS, score


def result(physical=True, hits=(1, 0)):
    return runner.logs.verify(TARGET, receipt(physical, hits))


class ProjectionPrice(unittest.TestCase):
    def test_ownership_pays_the_preloads_separately(self):
        from scripts.test_v6_qkv_owned import TARGET as owned, receipt as wire
        from .v6_qkv_price import owned_panel
        self.assertEqual(PINS[owned],runner.IMAGES[owned][1])
        r=runner.logs.verify(owned,wire())
        s=owned_panel(r)
        self.assertEqual(s["lease"]["total"],120)
        self.assertEqual(s["metrics"]["saved_total"],0)
        self.assertEqual(s["metrics"]["saved_with_maintenance"],130)
        self.assertEqual(s["metrics"]["saved_with_pre"],0)
        self.assertEqual(s["metrics"]["wins_with_maintenance"],4)
        self.assertEqual(s["metrics"]["f_lines"],10560)
        self.assertEqual(s["metrics"]["r_lines"],0)
        self.assertEqual(s["metrics"]["r_q"],20)
        self.assertEqual(s["metrics"]["r_v"],50)
        self.assertEqual(s["metrics"]["r_pi"],660)
        self.assertEqual(s["metrics"]["r_gaps"],160)
        with self.assertRaises(ValueError):
            owned_panel(runner.logs.verify(owned,wire(False)))
        r["cases"][2]["pre"]["q"]+=1
        with self.assertRaises(ValueError):
            owned_panel(r)

    def test_scheduled_pairs_and_independent_arm_groups(self):
        from scripts.test_v6_qkv_train import SCHEDULED
        self.assertEqual(PINS[SCHEDULED], runner.IMAGES[SCHEDULED][1])
        r = runner.logs.verify(SCHEDULED, receipt(scheduled=True))
        for c in r["cases"][:16]:
            cost = 200*(c["arm"] == "t") + 300*(c["impl"] == "s")
            c["total"] -= cost
            c["end"] = (c["end"] - cost) & 0xffffffff
            if c["id"] == 1:
                c["v1_hit"] = 1
        s = panel(r, scheduled=True)
        self.assertEqual(set(s["pairs"]), {"lb_ls", "tb_ts"})
        self.assertEqual(set(s["diag"]), {"lb", "tb", "ls", "ts"})
        self.assertEqual(s["pairs"]["tb_ts"][1]["ids"], [11, 10])
        self.assertEqual(s["metrics"]["lb_ls_saved"], 300)
        self.assertEqual(s["metrics"]["tb_ts_saved"], 300)
        self.assertEqual(s["metrics"]["ls_ts_medians_saved"], 200)
        self.assertEqual(s["metrics"]["lb_ts_medians_saved"], 500)
        self.assertEqual(s["metrics"]["ls_v1_hits"], 1)
        self.assertEqual(s["metrics"]["ls_v3_hits"], 4)
        self.assertEqual(s["metrics"]["lb_v1_hits"], 4)
        r["cases"][16]["impl"] = "s"
        with self.assertRaises(ValueError):
            panel(r, scheduled=True)

    def test_scheduled_prompt_split(self):
        from scripts.test_v6_value_q8 import receipt as values
        from .v6_stream_price import value_multi_panel
        name = "v6-value-exact-pair"
        self.assertEqual(PINS[name], runner.IMAGES[name][1])
        r = runner.logs.verify(name, values(variant="V6XP"))
        s = value_multi_panel(r, exact_pair=True)
        self.assertEqual(s["metrics"]["logits"], 1536)
        self.assertEqual([s["clocks"][i]["rows"] for i in "bxsp"], [1, 1, 2, 2])
        self.assertEqual([p["ids"] for p in s["details"]["paired_a"]["pairs"]],
                         [[6, 7], [9, 8]])
        r["cases"][3]["check"]["logits"] = 64
        with self.assertRaises(ValueError):
            value_multi_panel(r, exact_pair=True)

    def test_matched_pairs_and_rollover(self):
        r = result()
        self.assertEqual(PINS[TARGET], runner.IMAGES[TARGET][1])
        for c, n in zip(r["cases"], (200, 400, 800, 900, 300, 450, 950, 750)):
            c["total"] -= n
            c["end"] = (c["end"]-n) & 0xffffffff
        s = score(dict(target=TARGET, state=TARGET, status="complete",
                       evidence="physical-capture", readback_verified=True,
                       sram_before="same", sram_after="same",
                       rom_zhash=PINS[TARGET], result=r))
        self.assertEqual([x["saved"] for x in s["pairs"]["l_t"]], [200, -100, -150, -200])
        self.assertEqual(s["metrics"]["l_t_saved"], -125)
        self.assertEqual(s["metrics"]["l_t_saved_after_first"], -150)
        self.assertEqual(s["metrics"]["l_t_losses"], 3)
        self.assertEqual(s["metrics"]["l_v1_hits"], 4)
        self.assertEqual(s["metrics"]["l_v3_hits"], 0)
        self.assertEqual(s["metrics"]["l_total"], 29325)
        self.assertEqual(s["metrics"]["t_total"], 29425)

    def test_disjoint_work_and_exposed_join(self):
        for hits in ((0, 0), (0, 1), (1, 0), (1, 1)):
            s = panel(result(hits=hits))
            self.assertEqual(len(s["lean"]), 8)
            for key, d in s["diag"].items():
                self.assertEqual(sum(d["parts"].values()), 30000)
                self.assertEqual(d["parts"]["qk_work"], 1600)
                self.assertEqual(d["parts"]["v_work"], 4800 if key=="t" else 200+sum(hits)*300)
                self.assertEqual(d["parts"]["busy_join_idle"], 1800)
                self.assertEqual(d["parts"]["clear_join_idle"], 600)
                self.assertEqual(d["parts"]["open_len"], 2400)
                self.assertEqual(d["parts"]["idle_clear"], 2400)
                self.assertEqual(d["lines"], 10560)
                self.assertEqual(d["pi"][0]["length_at"], 1100)
                self.assertEqual(d["pi"][-1]["clear"], 24600)

    def test_no_fallback_or_diagnostic_leak(self):
        with self.assertRaises(ValueError):
            panel(result(False))
        for i, k, v in [(0, "diag", 1), (2, "qk_mask", 255), (8, "o_ready", 0),
                        (1, "v1_hit", 1), (3, "total", 123), (9, "pi", [])]:
            r = result()
            r["cases"][i][k] = v
            with self.subTest(i=i, k=k), self.assertRaises(ValueError):
                panel(r)

    def test_reject_corrupted_diagnostics(self):
        for k, v in (("wr", 4), ("len", 0), ("ready", 0)):
            r = result()
            r["cases"][8]["pi"][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                panel(r)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.219
