"""Causality, lease and observed-HEAD controls for first-readout SD fills."""
from types import SimpleNamespace
import unittest

from . import v6_early_slates as early, v6_readout_fill as fill
from . import v6_early_score, v6_signed_readout


ENDPOINTS = (269517, 541122, 810837, 1077267, 1346802, 1619247, 1888902, 2155362)
SERVICE = SimpleNamespace(post=(2542,), visibility=200, poll=350)


class ReadoutFill(unittest.TestCase):
    def setUp(self):
        # 69 fixed, 213 lazy and six uncovered, without a scored route.
        fixed = [(0, k) for k in (5, 18, 22)]
        later = [(i, k) for i in range(1, 12) for k in range(24)]
        fixed += later[:66]
        lazy = [(0, k) for k in range(24) if (0, k) not in fixed] + later[66:-6]
        _, starts = fill.pack.slots("stable213")
        self.owner = early.allocation(dict(
            fixed_starts=[(*k, a) for k, a in zip(fixed, starts[:69], strict=True)],
            lazy_starts=[(*k, a) for k, a in zip(lazy, starts[69:], strict=True)],
            gap_slots=[dict(layer=0, key=5, start=0x016e0000, sectors=750, depth=4)]))
        self.valid = early.initial(self.owner, dict(seeded=[(0, 5, 4)] +
                                                    [(*k, 1) for k in lazy[21:127]]))

        def order(token, layer, prev, recent):
            self.assertEqual((token, layer, prev, recent), (-1, 0, 0, None))
            return [(k, p) for k in reversed(range(24)) for p in range(4)]

        self.selector = SimpleNamespace(programs=SimpleNamespace(post={13}), order=order)

    def plan(self, mode, cursor=0):
        return fill.select(self.owner, self.valid, self.selector, mode, cursor)

    def test_live_phase_including_unfilled_control(self):
        service=dict(name="resident1",dat=(),gaps=(),consumer=(),gates=(),
                     post=SERVICE.post,pi={},launch=1,join=1)
        data=dict(owner=self.owner,selector=self.selector,
                  decode=dict(discovery=dict(services=[service]),endpoints=dict(resident1=ENDPOINTS)))
        for mode,n,wraps in (("phase",0,0),("first8",8,0),("l0",21,1),("all",107,2)):
            label="ringvalue611+row32.lookup__"+mode
            self.assertEqual(early.schedule_parts(label),("ringvalue611+row32","lookup",mode))
            self.assertEqual(early.configuration(label),("ringvalue611","row32"))
            plan,cost=early.first_fills(data,"resident1",self.valid,mode,1590)
            self.assertEqual((cost["cursor"],plan.cursor,cost["wraps"]),(1590+n,1590+n,wraps))
            self.assertEqual(cost["count"]>0,mode!="phase")
            self.assertGreaterEqual(cost["sensitivity"]["stress"],cost["count"])
        for label in ("fixed__all","ringvalue611__","ringvalue611__winner","ringvalue611__l0.lookup"):
            with self.assertRaises(ValueError):
                early.configuration(label)

    def test_stop_at_zero_pays_once(self):
        p=self.plan("first8",1590)
        record=dict(fill.charge(p,ENDPOINTS,SERVICE),start=p.start,unused=8,jobs=p.jobs,
                    sensitivity=dict(high=4100,stress=4600))
        t=dict(id="case",prefill_ms=30,turn_ms=30,decode_ms=0,steps=0,generated=1)
        prompts=dict(case=dict(staged=dict(counters=dict(sd_jobs=1590))))
        m=v6_early_score.charge_fills([t],prompts,dict(case=record))
        self.assertEqual(m["fill_unused"],8)
        self.assertEqual(t["first_fill_bytes"],8*111*512)
        self.assertAlmostEqual(t["turn_ms"],30+record["count"]/46875)
        self.assertEqual(t["prefill_ms"],t["turn_ms"])
        self.assertEqual(t["decode_ms"],0)
        self.assertRaises(ValueError,v6_early_score.charge_fills,[t],prompts,dict(case=record))
        self.assertRaises(ValueError,v6_signed_readout.replace_turn,t,{},dict(stats=dict(workload="dual")))
        prompts["case"]["staged"]["counters"]["sd_jobs"]+=1
        self.assertRaises(ValueError,v6_early_score.charge_fills,[dict(id="case")],prompts,dict(case=record))

    def test_noop_never_needs_a_winner_or_prior(self):
        plan = fill.select(None, self.valid, None, "none", 406)
        self.assertEqual(plan.valid, self.valid)
        self.assertIsNot(plan.valid, self.valid)
        control = fill.charge(plan, (), None, setup=99)
        self.assertEqual(control["cursor"], 406)
        self.assertEqual(control["count"], 0)
        self.assertFalse(control["groups"])

    def test_full_eight_partial_and_cross_layer(self):
        before = dict(self.valid)
        for mode, n, sizes, count in (
                ("first8", 8, [8], 4044), ("l0", 21, [8, 8, 5], 11700),
                ("all", 107, [8]*13+[3], 57592)):
            plan = self.plan(mode)
            self.assertEqual(plan.keys[:3], ((0, 23), (0, 21), (0, 20)))
            self.assertEqual(len(plan.valid), len(self.valid)+n)
            self.assertEqual(plan.cursor, n)
            for (layer, k), (origin, sectors, dest) in zip(plan.keys, plan.jobs, strict=True):
                self.assertEqual(origin, early.SOURCES[layer]["bases_by_key"][k])
                self.assertEqual(sectors, 111)
                self.assertEqual(dest, self.owner[1][layer, k])
                self.assertEqual(plan.valid[layer, k], (dest,))
            self.assertEqual(self.valid, before)
            self.assertEqual(plan.valid[0, 5], before[0, 5])
            result = fill.charge(plan, ENDPOINTS, SERVICE)
            self.assertEqual(result["count"], count)
            self.assertEqual(result["count"], sum(result["terms"].values()))
            self.assertEqual(result["polls"], len(sizes))
            self.assertEqual(result["sectors"], n*111)
            self.assertEqual([g["jobs"] for g in result["groups"]], sizes)
            for i, g in enumerate(result["groups"]):
                self.assertEqual(g["band"], 16*i)
                self.assertLessEqual(g["visible"], g["observed"]-175)
                self.assertEqual(g["full_head"], min(8*(i+1), n))
        self.assertEqual(len(plan.valid), 282)

    def test_preseed_checks_partial_and_cursor(self):
        for k in self.plan("l0").keys[:17]:
            self.valid[k] = (self.owner[1][k],)
        plan = self.plan("first8", 126)
        self.assertEqual((plan.checks, len(plan.jobs)), (21, 4))
        r = fill.charge(plan, ENDPOINTS, SERVICE, setup=70, profile="solo")
        self.assertEqual((r["cursor"], r["wraps"]), (130, 1))
        self.assertEqual(r["count"], 70+21*16+350+2542+350+4*128)
        self.assertEqual(r["raw"], fill.limits.raw_service(ENDPOINTS, plan.jobs)[-1])
        self.assertEqual(fill.charge(self.plan("first8", 124), ENDPOINTS, SERVICE)["wraps"], 0)

    def test_visibility_once_and_boundary_deferral(self):
        plan = self.plan("l0")
        # First post -> post+1,056,792 is one complete sixteen-band period.
        last = ENDPOINTS[-1]+1056792+175-200-946346
        ready = fill.charge(plan, ENDPOINTS[:-1]+(last,), SERVICE, profile="solo")
        self.assertEqual(ready["misses"], 0)
        g = ready["groups"][0]
        self.assertEqual(g["visible"], g["observed"]-175)
        late = fill.charge(plan, ENDPOINTS[:-1]+(last+1,), SERVICE, profile="solo")
        self.assertEqual(late["misses"], 2)
        self.assertEqual(late["groups"][1]["band"], 32)
        self.assertEqual(late["count"]-ready["count"], 700)
        self.assertEqual(late["terms"]["idle"], 0)

    def test_terminal_drain_and_last_available_boundary(self):
        # No subsequent decode is provided to the selector or calendar.
        only = fill.charge(self.plan("first8"), ENDPOINTS, SERVICE, sd_scale=25)
        g = only["groups"][0]
        self.assertGreater(only["drain"], 0)
        self.assertEqual(g["observed"] + 8*128, 20416511+only["count"])
        self.assertLessEqual(g["visible"], g["observed"]-175)
        self.assertLess(g["observed"]-175-g["visible"], 2694)
        all_ = fill.charge(self.plan("all"), ENDPOINTS, SERVICE, sd_scale=2)
        self.assertEqual(all_["groups"][-1]["band"], 288)
        self.assertGreater(all_["terms"]["idle"], 0)
        self.assertEqual(all_["groups"][-1]["full_head"], 107)
        for a, b in zip(all_["groups"], all_["groups"][1:]):
            self.assertLess(a["observed"], b["posted"])

    def test_paired_work_and_wire_only_once(self):
        plan = self.plan("first8")
        nominal = fill.charge(plan, ENDPOINTS, SERVICE)
        high = fill.charge(plan, ENDPOINTS, SERVICE, profile="high")
        self.assertGreater(high["raw"], nominal["raw"])
        self.assertEqual(high["terms"]["pi"], 0)
        slow = fill.charge(plan, ENDPOINTS, SERVICE, pi_scale=1.2)
        self.assertGreater(slow["terms"]["pi"], 0)
        both = fill.charge(plan, ENDPOINTS, SERVICE, pi_scale=1.2, work_scale=1.25)
        self.assertEqual(both["terms"]["pi"], 0)
        self.assertGreater(both["terms"]["work"], 0)
        self.assertEqual(both["count"], nominal["count"]+both["terms"]["work"])
        self.assertLessEqual(both["joint_pi"], both["raw"])

    def test_signed_trace_and_cold_exclusion(self):
        from scripts.test_v6_head_signed_stream import receipt, runner, TARGET
        from .v6_stream_price import signed_stream, PINS
        from .v6_tied import project
        # Use the same synthetic panel fixture as test_v6_stream_price.
        panel = dict(signed_stream(runner.logs.verify(TARGET, receipt())),
                     rom_zhash=PINS[TARGET], evidence="MEASURED-PHYS")
        setup = dict(rom_zhash=PINS["v6-head-dual"], evidence="MEASURED-PHYS", init=dict(setup=500))
        head = project(panel, "strips", emit=True, setup_panel=setup)
        t, bands = fill._bands(head)
        self.assertEqual(len(bands), 307)
        self.assertEqual(t, head["count"])
        r = fill.charge(self.plan("first8"), ENDPOINTS, SERVICE, head)
        cold = next(s for s in head["spans"] if s[2] == ["pi"])
        self.assertGreater(r["groups"][0]["posted"], cold[1])
        cold[1] += 1
        with self.assertRaises(ValueError):
            fill.charge(self.plan("first8"), ENDPOINTS, SERVICE, head)

    def test_invalid_ownership_and_sentinel(self):
        self.selector.programs.post.add(-1)
        with self.assertRaises(ValueError):
            self.plan("all")
        self.selector.programs.post.clear()
        self.valid[0, 23] = (fill.pack.SCRATCH,)
        with self.assertRaises(ValueError):
            self.plan("first8")


if __name__ == "__main__":
    unittest.main()
