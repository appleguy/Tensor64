"""Causal schedule and accounting regressions for the normal token command."""
from unittest import TestCase

from . import v6_token_search as token, v6_token_report as report
from . import v6_layer_window as window
from .test_v6_layer_window import fixture
from .test_v6_event_cost import synthetic_clock
from .test_v6_search_adapter import model
from .v6_pi_lookahead import Policy, ExpertPrep, simulate


def example(hot=True):
    p = token.s.p
    _, slots = p.v6c.slots("stable213")
    owners = ((slots[0],) if hot else (), (slots[77],), (), (slots[3],))
    depths = tuple(map(len, owners))
    placement, packed = p.px.v6c_transfers(420, owners, release="d-complete")
    sd = p.tariff_service(model().services["resident1"],420,111,depths,0,native=True,release="d-complete")
    clock = token.s.broad.NativeClock(synthetic_clock(), [dict(idle=61100,work_delta=0,bytes=28416)]*112)
    opts = dict(placement=placement,packed=packed,timing=clock,detail=True,redispatch=True,
                prep=ExpertPrep(normalized=9000,q4_setup=15,down_activation=30,q6_setup=20),
                row_probe=None,wire_delta=None)
    return sd, depths, Policy(longer=True), opts


class SearchTests(TestCase):
    def test_public_entry_and_grid(self):
        from .__main__ import COMMANDS
        self.assertEqual(COMMANDS["token"], "v6_token_search")
        shallow, full = map(lambda quick:set(token.grid(quick)), (True, False))
        self.assertTrue(shallow < full)
        self.assertIn(token.CONTROL, shallow)
        self.assertEqual(len(full), 11520)
        for axis in range(len(token.AXES)):
            self.assertTrue(any([i for i,(a,b) in enumerate(zip(token.CONTROL,p)) if a!=b]==[axis]
                                for p in full))

    def test_open_only_warm_and_join_all(self):
        for hot in (False, True):
            problem = example(hot)
            reference = token.evaluate(problem,token.CONTROL)
            for p in ((0,7,"inline",293,True,True), (15,0,"group",4688,False,False)):
                sd, depths, policy, options = token.configure(problem,p)
                result = simulate(sd,depths,policy,**options)
                self.assertEqual(token.evaluate(problem,p)[0],result["ticks"])
                self.assertEqual(result["pi"][0]["overlap"]=="input", hot and p[-1])
                self.assertTrue(all(r["head"]>=r["need"] for r in result["pi"]))
                self.assertEqual(sum(x["size"] for x in result["pi"]),4*options["packed"].bundle_bytes)
                self.assertEqual(result["stats"]["terminal_window"],61100)
                self.assertEqual(sum(result["stats"].get(k,0) for k in token.s.p.TERMS), result["ticks"])
            self.assertEqual(reference, token.evaluate(problem,token.CONTROL))

    def test_units_interventions_and_frontier(self):
        self.assertEqual(report.MS,46875)
        problem = example()
        r = token.response([(problem, None)],token.CONTROL)
        self.assertEqual(len(r),16)
        self.assertAlmostEqual(r["sd"]["saved_ms"],(r["reference"]["ticks"]-r["sd"]["ticks"])/46875)
        self.assertLess(r["sd"]["sd_service"],r["reference"]["sd_service"])
        rows = list(report.pareto([(1,3,0),(2,2,1),(3,2,2),(2,3,3)]))
        self.assertEqual([r["key"] for r in rows],[0,1])

    def test_output_slots_live_through_last_slice(self):
        price = fixture()["owned"]["layer"]
        for stages in (1,2,4,8):
            _, events = window.stream(price["cuts"],price,False,lambda n:(5,n//32,10),
                                      checkpoints=stages)
            for i in range(4,12):
                issues = [a for a,b,k,t,u in events if t.startswith(f"O{i} part ") and t.endswith(" issue")]
                joins = [b for a,b,k,t,u in events if t.startswith(f"O{i} part ") and t.endswith(" join")]
                old = max(b for a,b,k,t,u in events if k=="attn4" and t.startswith(f"O{i-4} "))
                first = min(a for a,b,k,t,u in events if k=="attn4" and t.startswith(f"O{i} "))
                self.assertEqual(len(joins),len(price["cuts"][i]))
                self.assertLessEqual(old,min(issues))
                self.assertLessEqual(max(joins),first)

    def test_startup_is_only_a_conditional_probe(self):
        t = dict(readout_start=0, spans=[[0,17,["prep"],"Q6 image"],
            [17,1017,["cpu"],"Prepare one Q6 vocabulary vector"],
            [1017,1117,["cpu"],"Open first output PI"],
            [1117,3117,["pi"],"Read first output band"]])
        probe = report.opening(t)
        self.assertEqual(probe["upper_ms"],1000/46875)
        self.assertEqual(probe["trials"][0]["saved_ms"],744/46875)
        t["spans"][1][1] -= 1
        with self.assertRaises(ValueError):
            report.opening(t)

    def test_new_causes_remain_visible(self):
        cause = "Uninstrumented phase"
        missing = report.coverage(dict(control_account=dict(waits={}),
                                       selected_account=dict(waits={cause:1})))
        self.assertEqual(missing[cause], "Unmodeled dependency")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
