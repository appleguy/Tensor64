"""The selector must not see the request length or learn from held positions."""
import unittest
from importlib.util import find_spec

from .native_klm_adaptive import FIXED, apply, compare, fit, hybrid_turns, rule, simulate, totals
from .native_klm_attention import prepare
from .native_klm_margin import witness
from .native_klm_yields import interleave


def rows(crossover=32):
    items = []
    for pos in range(1,129):
        chosen = "tile16" if pos <= crossover else "group"
        items.append({key:((1000,800) if key == chosen else (1500,1200))
                      for key in FIXED})
    return items


class ChoiceTest(unittest.TestCase):
    def test_hybrid_prices_are_already_elapsed_ms(self):
        cases = {}
        for i, key in enumerate(("s5", "fp32_low", "fp32_high"), 1):
            cases[key] = dict(curve=dict(decode_ms={str(j): i*j for j in range(1, 5)},
                                         intermediate_ms={"1": 10*i, "2": 20*i}))
        data = dict(capacity=128, plans=cases)
        panel = dict(short=dict(pairs=[[3, 1], [2, 3]]))
        raw = hybrid_turns(data, panel)
        self.assertEqual(raw["s5"]["short"]["per_request_ms"]["turn"], [33, 19])
        self.assertEqual(raw["fp32_high"]["short"]["mean_serial_turn_ms"], 78)
        self.assertEqual(raw["fp32_low"]["short"]["mean_decode_ms"], 7)
        with self.assertRaises(ValueError):
            hybrid_turns(dict(data, capacity=96), panel)

    def test_training_boundary(self):
        raw = rows()
        plan = fit(raw)
        self.assertEqual((plan["early"], plan["late"], plan["cut"]), ("tile16","group",32))
        for i in range(1,129):
            for choice in ("switch","bins"):
                self.assertEqual(rule(plan,choice,i), "tile16" if i<=32 else "group")
        for i in range(1,128,2):
            raw[i] = {key:(1000,300) if key=="tile64" else (20000,18000) for key in FIXED}
        self.assertEqual(plan,fit(raw))

    def test_stop_count_and_selector(self):
        raw = rows()
        plan = fit(raw)
        d,m = apply(raw,plan,"switch",25)
        panel = dict(pairs=[[32,1],[1,4],[31,97]])
        q = totals(panel,d,m)
        self.assertEqual(q["prefill"],[31*825+1025,1025,30*825+1025])
        self.assertEqual(q["post"],[0,3*1025,96*1025])
        self.assertEqual(q["turn"],[x+y for x,y in zip(q["prefill"],q["post"])])
        d,m = apply(raw,plan,"group",25)
        self.assertEqual((d[1],m[128]),(1500,800))
        screen = compare(raw,plan,panel,1,25)
        direct = min(sum(totals(panel,*apply(raw,plan,f,0))["turn"]) for f in FIXED)
        self.assertAlmostEqual(screen["compared"]["turn"]["switch"]["saved_mean_ms"],
                               (direct-sum(q["turn"]))/3)
        self.assertAlmostEqual(screen["compared"]["turn"]["switch"]["selection_ms"],
                               25*(32+4+127)/3)
        reduced = screen["compared"]["turn"]["switch"]
        self.assertAlmostEqual(reduced["prefill_vs_turn_best_ms"]+reduced["post_vs_turn_best_ms"],
                               reduced["saved_mean_ms"])
        self.assertAlmostEqual(reduced["saved_if_selected_at_every_visit_ms"],
                               reduced["saved_mean_ms"]-23*25*(32+4+127)/3)

    def test_no_switch_needed(self):
        raw = rows(0)
        target = compare(raw,fit(raw),dict(pairs=[(15,1)]),1,38)["compared"]
        self.assertEqual(target["turn"]["best"],"group")
        self.assertEqual(target["turn"]["switch"]["saved_mean_ms"],-15*38)
        self.assertIsNone(target["post"]["bins"]["fee_break_even_count"])
        self.assertEqual(target["post"]["bins"]["saved_mean_ms"],0)

    @unittest.skipUnless(find_spec("onnx"), "install ONNX")
    def test_costs_match_untiled_and_measured_checkpoints(self):
        p = prepare(dict(records=[dict(id="short",prompt_tokens=12,length=4,stop=2,
                                       reason="eos",token_count=3)]))
        raw = simulate(p,"kv4_1024","base",32,32)[0]
        self.assertEqual(raw["tile32"],raw["group"])
        self.assertEqual(raw["tile64"],raw["group"])
        c,n = interleave(p,p["cases"]["kv4_1024"],32,10,16,38)
        self.assertEqual(n,2*24*4)
        self.assertAlmostEqual(witness(p,c,32)["makespan_ms"],raw["tile16"][0]*1000/p["tick_hz"])
