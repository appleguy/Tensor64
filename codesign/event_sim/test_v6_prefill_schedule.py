"""Small in-memory checks of causal scheduling. No model or console required."""
import json
from types import SimpleNamespace
import unittest

from . import v6_prefill_schedule as s
from .test_v6_prefill_traffic import step
from .test_v6_weight_layout import fixture
from .v6_attention_price import N
from .v6_weight_layout import make_mix


def donors():
    states = "idle post consume sync carry read_join read_consume read_pi gate end".split()
    gaps = {key: dict.fromkeys(states, 2) for key in ["begin", *states]}
    service = dict(name="resident1", dat=[15000]+[25600]*9, gaps=[1]*40,
                   consumer=[100]*112, gates=[23]*4, post=[10, 6, 4, 6, 4, 6, 4],
                   visibility=5)
    service["dat"] *= 4
    return dict(services=[service], gaps=gaps, reads=dict(idle=4, join=3, consume=2, pi=1),
                transport=dict(resident1=dict(slope=.05, after_length=1, launch=4, join=3)),
                head=dict(head6=10, head6_act=1, head6_setup=5, merge=7))


def prices():
    # Deliberately signed, different for every role and distinct from the
    # launch/tail/whole-bracket changes. Only the work correction belongs.
    clocks = {role:dict(bytes=s.PAIRED_LENGTHS[role], idle=idle, work_delta=d,
                        issue_delta=888, tail_delta=999, total_delta=2222)
              for role, idle, d in (("gate4", 4600, 9), ("dn4", 7100, 5),
                                    ("dn6", 7700, -10), ("head6", 5600, 13))}
    return dict(clocks=clocks)


class Schedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = make_mix({"Q4_K_M":fixture("Q4"), "Q8_0":fixture("Q8_0")}, "V8")
        cls.physical = dict(cases={str(n):dict(grouped=dict(
            wall=3*n, stamped=dict(qk=n, soft=n, av=n))) for n in N})
        cls.costs = dict(gup4=9000, dn4=7000, dn6=7500.5, head6=5500.5,
                         gup4_act=123, dn4_act=17, dn6_act=29, head6_act=251,
                         gup4_repack=192, dn4_repack=163, dn6_repack=124, head6_repack=324,
                         gup4_setup=32, dn4_setup=9, dn6_setup=11, head6_setup=12)
        cls.data = json.loads(json.dumps(donors()))

    def run_case(self, n, batch=32, **options):
        result = s.schedule([159]*n, [(3, 1, 2, 0)]*(n*12), self.layout, self.physical,
                            self.costs, discovery=self.data, batch=batch,
                            donors=("resident1",), **options)
        return result["turns"][str(batch)]["resident1"]["prompt"]

    def test_ownership_and_rank_bindings(self):
        groups = [(3, 1, 2, 0)]*12 + [(0, 1, 2, 4)]*12
        demands = list(s.plan([8, 9], groups, self.layout, offline=True))
        self.assertEqual(len(demands), 12*5)
        self.assertEqual([d["expert"] for d in demands[:5]], list(range(5)))
        self.assertEqual(demands[0]["rows"], [(0, 3), (1, 0)])
        self.assertEqual(demands[3]["rows"], [(0, 0)])
        self.assertEqual(demands[4]["rows"], [(1, 3)])
        self.assertEqual(demands[0]["bands"], (("gup4", 8, 56832), ("dn6", 12, 26880)))
        self.assertEqual(demands[5]["bands"][-1], ("dn4", 12, 18944))
        self.assertEqual(demands[5]["source_sector"], 24*1518)
        self.assertEqual(demands[0]["cart"], demands[2]["cart"])
        self.assertEqual([d["cart"] for d in demands[:2]], [a for a, _ in s.SCRATCH_SPANS])
        self.assertGreaterEqual(demands[1]["cart"]-demands[0]["cart"], 777216)
        self.assertLess(demands[1]["cart"]+777216, s.CART["usb"][0])
        for d in demands:
            self.assertEqual(d["nbytes"], sum(n*b for _, n, b in d["bands"]))

    def test_grouped_reuse_without_reordering_or_repeated_prep(self):
        for mode, r in self.run_case(6).items():
            w, c = r["wall"], r["counters"]
            self.assertEqual(r["count"], sum(w.values()))
            self.assertEqual(c["pi_wire"], w["pi_exposed"] + c["pi_hidden"])
            self.assertEqual(c["sd_jobs"], 48*6)
            self.assertEqual(c["sd_bytes"], 34_283_520)
            self.assertEqual(c["pi_bytes"], 6*5040+46_080_000+20_160_000)
            self.assertEqual(c["gup4_calls"], 48*8*6)
            self.assertEqual(c["gup4_loads"], 48*8)
            self.assertEqual(c["head6_calls"], 250)
            self.assertEqual(w["head6"], 250*5500.5)
            self.assertEqual(w["activation"], 6*(12*123 + 24*(17+29)) + 251)
            # Eight paired GUP bands, twelve downs, one final projection.
            self.assertEqual(w["repack"], 48*8*192 + 24*12*(163+124) + 250*324)
            self.assertEqual(w["setup"], 6*32 + 6*4*(32+11))
            self.assertEqual(w["gate"], 6*48*23)
            # Short positions use the first calibrated live length, four.
            self.assertEqual(w["qk"], 12*(4*4+5+6))
            self.assertEqual(c["inflight_max"], 6 if mode == "serial" else 12)
            self.assertGreater(w["host_gap"], 0)
            self.assertGreater(w["publish"], 0)
            self.assertGreater(r["sd_wait_count"], 0)

    def test_offline_and_wire_sensitivity(self):
        paired = self.run_case(6, offline=True)
        a, b = paired["serial"], paired["overlap"]
        self.assertGreater(a["sd_wait_count"], b["sd_wait_count"])
        self.assertGreater(a["count"], b["count"])
        self.assertEqual(a["wall"]["repack"], 0)
        self.assertEqual(a["counters"]["sd_bytes"], 24*(777216+681984))
        base = self.run_case(6)["overlap"]
        self.assertEqual(b["counters"]["pi_bytes"] - base["counters"]["pi_bytes"], 737280)
        alt = self.run_case(6, offline=True, line_rates=True)["overlap"]
        for key in ("sd_jobs", "sd_setup", "sd_bytes", "pi_bytes"):
            self.assertEqual(alt["counters"][key], b["counters"][key])
        self.assertGreater(alt["counters"]["sd_dat"], b["counters"]["sd_dat"])

    def test_gate16_layout_and_embedding_seam(self):
        groups = [(0, 1, 2, 3)]*12
        demands = list(s.plan([240], groups, self.layout, offline=True, gate_layout="gate16"))
        self.assertEqual(demands[0]["bands"], (("gate4", 16, 28416), ("dn6", 12, 26880)))
        self.assertEqual(demands[4]["source_sector"], 24*1518)
        # In Q4 down the first short job is only 52 sectors. No gate can
        # start until observed job 2. The fifth gate crosses a PI seam.
        _, stage = s._expert_bands(demands[4]["bands"])[0]
        self.assertEqual((stage[0], stage[4]), ((2, (28416,)), (2, (17408, 11008))))
        # Token 240 needs 1680, (32 + 1648), 1680. Repeated IDs are independent.
        result = s.schedule([240, 240], groups*2, self.layout, self.physical, self.costs,
                            discovery=self.data, donors=("resident1",), paired=prices(), offline=True)
        self.assertEqual(result["gate_layout"], "gate16")
        turn = result["turns"]["32"]["resident1"]["prompt"]["staged"]
        self.assertEqual(turn["counters"]["embedding_reads"], 8)
        self.assertEqual(turn["counters"]["gate4_calls"], 2*48*16)
        self.assertEqual(turn["wall"]["gate4"], 2*48*16*4600)
        self.assertEqual(turn["wall"]["gate"], 2*48*23)
        self.assertEqual(turn["wall"]["head6"], 250*5600)

    def test_paired_only_once_for_matching_role_and_actual_length(self):
        model = s._Model(self.data, "resident1", self.costs, True, False, prices(), "gate16")
        c = s._Clock(model)
        c.stream([(0, (26880,)), (0, (26880,)), (0, (12000, 14880))], "dn6", 7, staged=True)
        self.assertEqual(c.stats["dn6_matches"], 1)
        self.assertEqual(c.stats["dn6_unmatched"], 2)
        self.assertEqual(c.stats["pi_reads"], 4)
        self.assertEqual(c.wall["paired_work_delta"], -10)
        self.assertEqual(c.wall["dn6"], 3*7*7700)
        # Even a fragment of exactly 28416 bytes cannot convert an interleaved
        # 128-row paired invocation into a 64-row gate invocation.
        c.stream([(0, (56832,)), (0, (28416, 28416))], "gup4", 7, staged=True)
        self.assertEqual(c.stats["gup4_unmatched"], 2)
        self.assertEqual(c.wall["paired_work_delta"], -10)
        self.assertEqual(c.now, sum(c.wall.values()))

    def test_staged_reuses_only_visible_fragments(self):
        for order in ("gate16", "pair8"):
            turns = self.run_case(32, offline=True, gate_layout=order, paired=prices())
            base, staged = turns["overlap"], turns["staged"]
            self.assertGreater(staged["counters"]["extra_carries"], 0)
            self.assertLess(staged["count"], base["count"])
            for k in ("sd_jobs", "sd_bytes", "sd_dat", "pi_wire", "pi_reads", "pi_bytes"):
                self.assertEqual(staged["counters"][k], base["counters"][k])
            for k in ("gate", "activation", "repack", "local_winner", "setup"):
                self.assertEqual(staged["wall"][k], base["wall"][k])
            for r in turns.values():
                c, w = r["counters"], r["wall"]
                delta = sum(c.get(role+"_matches", 0)*clock["work_delta"]
                            for role, clock in prices()["clocks"].items())
                self.assertEqual(w["paired_work_delta"], delta)
                self.assertEqual(c["sd_dat"], r["resources"]["sd_hidden"]+c["sd_dat_wait"])
                self.assertLessEqual(c["sd_dat_wait"], r["sd_wait_count"])
                self.assertEqual(c.get("gate4_calls", 0), 48*32*16 if order == "gate16" else 0)
                self.assertEqual(r["count"], sum(w.values()))

    def test_banked_price_is_per_active_row_not_per_load_or_token(self):
        paired = prices()
        paired["clocks"]["gate4"]["idle"] = 25423
        paired["clocks"]["dn4"]["idle"] = 17430
        bank = dict(gate4=5414, dn4=3319)
        for n in (1, 6, 33):
            baseline = self.run_case(n, paired=paired, offline=True)
            dual = self.run_case(n, paired=paired, offline=True, bank_savings=bank)
            for mode, r in dual.items():
                old = baseline[mode]
                w, c = r["wall"], r["counters"]
                # 4 expert ranks x 12 layers. Eight gate bands and eight up
                # bands per rank. Just six layers have Q4 down.
                self.assertEqual(c["gate4_calls"], n*48*16)
                self.assertEqual(c["dn4_calls"], n*24*12)
                for role, saving in bank.items():
                    saved = c[role+"_calls"]*saving
                    self.assertEqual(old["wall"][role]-w[role], saved)
                    self.assertEqual(r["resources"][role+"_bank_saved"], saved)
                self.assertEqual(r["readout_index"], n-1)
                self.assertEqual(c["head6_calls"], 250)
                for k in ("gate", "activation", "setup", "dn6", "head6", "qk", "av"):
                    self.assertEqual(w[k], old["wall"][k])
                for k in ("pi_bytes", "pi_wire", "pi_reads", "sd_setup", "sd_dat", "sd_jobs",
                          "sd_bytes", "gate4_loads", "dn4_loads"):
                    self.assertEqual(c[k], old["counters"][k])
                self.assertEqual(w["paired_work_delta"], sum(
                    c.get(k+"_matches", 0)*v["work_delta"] for k, v in paired["clocks"].items()))
                self.assertEqual(r["count"], sum(w.values()))
        self.assertEqual(paired["clocks"]["gate4"]["idle"], 25423)

    def test_banked_requires_matching_offline_paired_gate16(self):
        for options in ({}, {"paired":prices(), "gate_layout":"pair8"},
                        {"paired":prices(), "offline":False}):
            with self.assertRaises(ValueError):
                self.run_case(1, bank_savings={"gate4":100}, **{"offline":True, **options})
        for key, value in (("dn6", 1), ("gup4", 1), ("dn4", -1), ("gate4", 4600)):
            with self.assertRaises(ValueError):
                self.run_case(1, paired=prices(), offline=True, bank_savings={key:value})
        wrong = prices()
        wrong["clocks"]["gate4"]["bytes"] = 56832
        with self.assertRaises(ValueError):
            self.run_case(1, paired=wrong, offline=True, bank_savings={"gate4":100})

    def test_row_reuse_keeps_odd_expert_and_tile_tails_independent(self):
        # Only three experts share both rows. Singleton experts 3 and 4
        # cannot share a weight just because both have an odd tail.
        groups = [(3, 1, 2, 0)]*12 + [(0, 1, 2, 4)]*12
        one = s.q4_row_reuse([8, 9], groups, self.layout, batch=1)
        two = s.q4_row_reuse([8, 9], groups, self.layout, batch=2)
        for role, pairs, tiles in (("gate4", 12*3*16, 24), ("dn4", 6*3*12, 16)):
            a, b = one[role], two[role]
            self.assertEqual(a["saved_bytes"], 0)
            self.assertEqual(b["paired_groups"], pairs)
            self.assertEqual(b["calls"], 2*pairs+b["singles"])
            self.assertEqual(b["saved_bytes"], pairs*tiles*1152)
            self.assertEqual(b["sp_in_bytes"], b["candidate_sp_in_bytes"]+b["saved_bytes"])
            for k in ("calls", "sp_in_bytes", "sp_out_bytes", "rsp_launches"):
                self.assertEqual(a[k], b[k])

    def test_first_down_changes_only_staged_and_never_bills_a_cpu_gate_as_rsp(self):
        options = dict(paired=prices(), offline=True, bank_savings=dict(gate4=100, dn4=50))
        base = self.run_case(32, **options)
        early = self.run_case(32, first_down=True, **options)
        for mode in s.MODES:
            self.assertEqual(base[mode], early[mode])
        a, b = base["staged"], early["staged"]
        self.assertLess(b["count"], a["count"])
        self.assertEqual(b["counters"]["first_down_carries"], 48)
        self.assertEqual(b["counters"]["first_down_hidden"],
                         a["wall"]["pi_exposed"]-b["wall"]["pi_exposed"])
        for field in ("gate", "activation", "paired_work_delta", "dn4", "dn6", "pi_host"):
            self.assertEqual(a["wall"][field], b["wall"][field])
        for field in ("pi_wire", "pi_reads", "pi_bytes", "sd_dat", "sd_jobs", "sd_bytes"):
            self.assertEqual(a["counters"][field], b["counters"][field])

    def test_final_layer_only_last_query(self):
        a=self.run_case(43,offline=True)["overlap"]
        b=self.run_case(43,offline=True,last_only=True)["overlap"]
        self.assertEqual(b["visits"],11*43+1)
        self.assertEqual(b["readout_index"],42)
        self.assertEqual(a["counters"]["sd_jobs"]-b["counters"]["sd_jobs"],4*6)
        self.assertEqual(a["wall"]["combine"]*b["visits"],b["wall"]["combine"]*a["visits"])
        self.assertLess(b["count"],a["count"])

    def test_source_released_after_last_cart_join(self):
        opts=dict(offline=True,gate_layout="gate16",last_only=True,paired=prices())
        a=self.run_case(43,**opts)
        b=self.run_case(43,advance=True,**opts)
        self.assertEqual(a["overlap"],b["overlap"])
        self.assertEqual(b["staged"]["counters"]["advanced_posts"],2*(2*11+1))
        for key in ("sd_bytes","pi_bytes","sd_jobs","pi_reads","pi_wire","sd_dat"):
            self.assertEqual(a["staged"]["counters"][key],b["staged"]["counters"][key])

    def test_full_tile_and_causal_length(self):
        fixed = self.run_case(43)["overlap"]
        full = self.run_case(43, batch="full")["overlap"]
        self.assertEqual(full["tiles"], 1)
        self.assertEqual(fixed["tiles"], 2)
        self.assertEqual(full["readout_index"], 42)
        self.assertEqual(fixed["counters"]["sd_bytes"], 2*full["counters"]["sd_bytes"])
        for key in ("activation", "qk", "soft", "av", "gup4", "dn4", "dn6", "head6"):
            self.assertEqual(fixed["wall"][key], full["wall"][key])
        self.assertTrue(s.workspace(43)["fits"])
        self.assertTrue(s.workspace(43)["recompile"])
        self.assertFalse(s.workspace(127)["fits"])
        with self.assertRaises(ValueError):
            self.run_case(127, batch="full")

    def test_first_observable_sample_not_raw_done(self):
        model = SimpleNamespace(reads=dict(idle=4), visibility=5,
                                gaps=dict(begin=dict(idle=3), idle=dict(idle=6)))
        c = s._Clock(model)
        c.starts = [2, 10]
        c.raw = [10, 11]
        # Midpoint probes at 5, 15, 25. A read at 15 cannot see job 2.
        c.wait(1)
        self.assertEqual((c.head, c.now), (1, 17))
        c.wait(2)
        self.assertEqual((c.head, c.now), (2, 27))
        # Both service intervals fall into the first wait. Visibility and
        # polling cannot make the second wait an additional DAT charge.
        self.assertEqual(c.stats["sd_dat_wait"], 9)
        with self.assertRaises(ValueError):
            c.wait(3)

    def test_paired_panel_keeps_stamp_proxies_outside_lean_work(self):
        names = [f"b{i:02d}" for i in range(1, 65)]
        groups = [(0, 1, 2, 3)]*12
        donor = dict(self.data, stamps={"head6": {
            "tiles":48, "sp_in":80736, "sp_out":1536, "wall":90000, "in":13000,
            "out":5700, "reduce":11500, "first":10, "activation_dma":500,
            "final_drain":215, "wait":58000, "execution_lo":67000, "execution_hi":70000}})
        result = s.broad64([f"PROMPT\t{name}\t18\n" for name in names],
                           [step(name, groups) for name in names],
                           self.layout, self.physical, self.costs, discovery=donor,
                           donors=("resident1",), batches=(32,), offline=True, paired=prices())
        stage = result["summary"]["32"]["resident1"]["staged"]
        self.assertEqual(stage["mean_count"],
                         self.run_case(1, offline=True, paired=prices())["staged"]["count"])
        r = stage["mean_resources"]
        self.assertEqual(r["stamp_wall"], 250*90000)
        self.assertEqual(r["stamp_sp_helpers"], 250*19200)
        self.assertEqual(r["stamp_cpu_rsp_hidden_lo"], 250*8990)
        self.assertEqual(r["stamp_cpu_rsp_hidden_hi"], 250*11490)
        self.assertGreater(r["unstamped_consumer"], 0)

    def test_panel_resets_queues_and_ignores_other_predictions(self):
        names = [f"b{i:02d}" for i in range(1, 65)]
        prompts = [f"PROMPT\t{name}\t18\n" for name in names]
        groups = [(0, 1, 2, 3)]*12
        trace = [step(name, groups) for name in reversed(names)]
        trace.append("STEP\tb01\t4\tfree\t1\t21\t7\tunneeded\n")
        result = s.broad64(prompts, trace, self.layout, self.physical, self.costs,
                           discovery=self.data, donors=("resident1",), batches=(1,))
        cases = result["turns"]["1"]["resident1"]
        report = result["summary"]["1"]["resident1"]
        self.assertEqual(len(cases), 64)
        for mode in s.MODES:
            self.assertEqual(cases["b01"][mode], cases["b64"][mode])
            self.assertEqual(cases["b01"][mode]["count"], report[mode]["mean_count"])


if __name__ == "__main__":
    unittest.main()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.4
