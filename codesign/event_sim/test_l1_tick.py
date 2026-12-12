"""Host invariants and independent L1 map reconciliation. No physical qualification."""
import unittest
from .l1_tick import Config, Decode, allocation, simulate, trace, timeline, MS


class L1Test(unittest.TestCase):
    def test_maps(self):
        # research/l-series-20261211/l1-red-team-followup-20261211/l1-map-receipt-20261211.json
        for shape, expected in {
            "base": (64612320, 79720, 39845888, 11690496, 174, 20774864, 25820),
            "wide": (64603904, 87912, 42205184, 12879360, 174, 22369616, 30572),
            "deep": (63888518, 221544, 41418752, 11987712, 202, 21583368, 26723),
            "deep512": (64125678, 231784, 44367872, 13473792, 202, 23092488, 28403),
        }.items():
            graph = Decode(Config(shape=shape)).build()
            m, c = graph.mem, graph.counts
            self.assertEqual((m["model_rom"], m["rdram_margin"], c["projection_mac"],
                              c["weight_pi"], c["requests"], c["gemv_sp_bytes"],
                              c["gemv_dmas"]), expected)
            end = 0
            for a, b in m["spans"].values():
                self.assertGreaterEqual(a, end)
                self.assertGreater(b, a)
                end = b
            self.assertEqual(end, m["rdram_high"])

    def test_safety(self):
        r, s, g = simulate(Config(shape="deep512", adapters="last"))
        self.assertFalse(r["allocation"]["spill_coda_qo"])
        self.assertEqual(r["allocation"]["rdram_margin"], 66664)
        self.assertEqual(r["traffic"]["projection_mac"], 44367872+5*65536)
        self.assertEqual(r["traffic"]["weight_pi"], 13473792)
        self.assertEqual(r["traffic"]["imem_bytes"], 37*3072)
        spans = {a.name: a for a in s.spans}
        self.assertAlmostEqual(sum(r["critical_ms"].values()), s.makespan_ticks/MS, delta=.025)
        for resource, u in r["utilization"].items():
            self.assertLessEqual(u, 1)
            items = timeline(s, resource)
            self.assertTrue(all(a.end <= b.start for a, b in zip(items, items[1:])))
        slots, owners = [], {}
        for a in s.spans:
            self.assertTrue(all(spans[d].end <= a.start for d in a.dependencies))
            label = g.labels[a.name]
            if label["stage"] == "rope_kv":
                slots.append(label["slot"])
            if label["stage"] == "weights":
                bank = label["bank"]
                self.assertEqual(label["release"], owners.get(bank))
                if bank in owners:
                    self.assertLessEqual(spans[owners[bank]].end, a.start)
                owners[bank] = a.name[:-3]+".done"
                if ".e0." in a.name or ".e1." in a.name:
                    self.assertLessEqual(spans[label["route"]].end, a.start)
                    self.assertIn(a.name[:4]+".norm2", spans[label["route"]].dependencies)
        self.assertEqual(sorted(slots), list(range(18)))
        self.assertTrue(any(e.get("args", {}).get("critical") for e in trace(s,g)["traceEvents"]))

    def test_counters(self):
        a = Decode(Config()).build().counts
        b = Decode(Config(paired=False, interleave=False, positions=1)).build().counts
        self.assertEqual((a["attention_sp_bytes"], a["attention_dmas"]), (1196032, 1792))
        self.assertEqual((b["attention_sp_bytes"], b["attention_dmas"]), (2244608, 3584))
        self.assertEqual(a["weight_pi"], b["weight_pi"])
        self.assertEqual(a["projection_mac"], b["projection_mac"])
        self.assertTrue(allocation(Config(adapters="both"))["spill_coda_qo"])
        self.assertFalse(allocation(Config(shape="deep512", adapters="fork",
                                           panel_tiles=36))["spill_coda_qo"])

    def test_inputs(self):
        for bad in [dict(paired="false"), dict(positions=129), dict(positions=0),
                    dict(profile="pwd2"), dict(gemv_mmac=0), dict(cpu_factor=True),
                    dict(adapters=True), dict(sd_misses=9), dict(panel_tiles=8)]:
            with self.assertRaises(ValueError):
                Config(**bad)

    def test_timing(self):
        warm, _, _ = simulate()
        cold, s, g = simulate(Config(cold=True))
        self.assertEqual(sum(m["bytes"] for m in g.labels.values() if m["stage"] == "cold_load"),
                         cold["allocation"]["cold_payload"])
        self.assertGreater(cold["ticks"], warm["ticks"])
        self.assertGreater(simulate(Config(profile="stock"))[0]["ticks"], warm["ticks"])
        early, s, _ = simulate(Config(early_route=True))
        spans = {a.name: a for a in s.spans}
        self.assertEqual(spans["p0.A.route"].dependencies, ("p0.A.norm1",))
        self.assertLess(spans["p0.A.e0.gate.0.pi"].start, spans["p0.A.norm2"].end)
        self.assertEqual(early["traffic"], warm["traffic"])

    def test_two_pass_specific_residuals(self):
        r, s, g = simulate(Config(shape="deep512", adapters="both"))
        self.assertEqual(r["allocation"]["model_rom"], 64455918)
        self.assertEqual(r["allocation"]["rdram_margin"], 165736)
        self.assertTrue(r["allocation"]["spill_coda_qo"])
        self.assertEqual(r["traffic"]["projection_mac"], 44367872+10*65536)
        self.assertEqual(r["traffic"]["weight_pi"], 13473792+256*1032)
        self.assertEqual(r["traffic"]["requests"], 206)
        extra = [a for a in s.spans if ".adapter_" in a.name and a.name.endswith(".rsp")]
        self.assertEqual(len(extra), 20)
        self.assertTrue(all(a.name.startswith(("p1.", "p2.")) for a in extra))
        self.assertEqual(sum(m["bytes"] for name, m in g.labels.items()
                             if name.startswith(("coda.q.", "coda.o."))
                             and m["stage"] == "weights"), 256*1032)
