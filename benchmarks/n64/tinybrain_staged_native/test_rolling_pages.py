"""Check the generated page LUT against native scratch and the descriptor ring."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import test_roll
from test_roll_session import SESSION, SPLIT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"tinybrain"))
from joint_ring_v8 import DEFAULT_GRANTS, check_cart, lower_pages

HEADER = (HERE.parent/"tinybrain/v8_image_c_roll.h").read_text()
BASE = (0x12000800, 0x12008800, 0x12010800, 0x12018800)
ALT = (0x12000800, 0x107c0800, 0x12008800, 0x107c8800)
FOUR = (0x12000800, 0x107c0800, 0x11fc0800, 0x137f0800)
OUTSIDE = (0x121a0800, *FOUR[1:])


def guarded(pages):
    return [(p-4, p+0x7004) for p in pages]


def policy(end=0x107c0004):
    return SimpleNamespace(slots=[SimpleNamespace(allocation=(0x10700000, end))])


class TestPages(unittest.TestCase):
    def test_shared_extension_keeps_ids_and_excludes_both_placements(self):
        import json
        from cart_pages_v6 import bounds, extend_pages
        domain = json.loads((HERE/"development/v6/tinybrain-search.json").read_text())["rolling_domain"]
        extra = (0x107c8800, 0x107d0800, 0x107d8800, 0x107e0800)
        # The first candidate is also the first incumbent. It cannot supply
        # another credit even when both placements have space for it.
        deployed = (FOUR[1], FOUR[2], FOUR[0], FOUR[3])
        options = (deployed[0], *extra)
        plans = (policy(), policy(0x107a5004))
        pages = extend_pages(plans,domain,deployed,options)
        self.assertEqual(pages,deployed+extra)
        code, intervals, ring = lower_pages(HEADER,plans[0],pages,**bounds(domain))
        self.assertEqual(intervals,guarded(pages))
        self.assertEqual(ring,(0x1fff0800,0x1fff0c00))
        self.assertTrue(code.startswith("#define V8R_CREDITS 8u\n"))
        self.assertIn("v8r_sources[8]",code)
        self.assertIn("v8r_overlay=0x4u",code)
        self.assertIn("page<8;page++",code)
        self.assertIn("i<8;i++",code)
        normal = lower_pages(HEADER,plans[0],deployed,**bounds(domain))[0]
        self.assertNotIn("#define V8R_CREDITS 8u",normal)
        for bad in (pages[:-1], pages[:-1]+pages[:1], pages[:4]+pages[:4]):
            with self.assertRaises(ValueError):
                lower_pages(HEADER,plans[0],bad,**bounds(domain))
        end = extra[-1]+0x7004
        for plan in plans:
            plan.slots.append(SimpleNamespace(allocation=(end-1,end)))
            with self.assertRaisesRegex(ValueError,"four extra"):
                extend_pages(plans,domain,deployed,options)
            plan.slots.pop()
        domain["reservations"].append((extra[0]-4,extra[0]))
        with self.assertRaisesRegex(ValueError,"four extra"):
            extend_pages(plans,domain,deployed,options)

    def test_solver_and_scout_can_lose_every_standard_page(self):
        import json
        from cart_pages_v6 import bounds, candidates, page_spans, place_requests
        spec = json.loads((HERE/"development/v6/tinybrain-search.json").read_text())["rolling_domain"]
        spec["grants"] = guarded(OUTSIDE)
        result, seed = candidates(policy(),spec,())
        self.assertTrue(result.complete)
        self.assertEqual(len(result.layouts),24)
        self.assertCountEqual(seed,OUTSIDE)
        for row in result.layouts:
            page_spans(policy(),row.pages,bounds(spec))
        group = {"requests":[{"cart":p} for p in BASE],
                 "actions":[(i,"USE",i,0) for i in range(4)]}
        place_requests({"experts.0.bypass":group},seed)
        self.assertEqual(tuple(r["cart"] for r in group["requests"]),seed)
        with self.assertRaisesRegex(ValueError,"outside available space"):
            candidates(policy(),spec,(),control=True)
        spec["reservations"].append(guarded(OUTSIDE)[0])
        with self.assertRaisesRegex(ValueError,"no guarded layout"):
            candidates(policy(),spec,())

    def test_controller_and_search_share_bank_and_native_boundaries(self):
        import json
        from cart_pages_v6 import bounds, candidates, page_spans
        spec = json.loads((HERE/"development/v6/tinybrain-search.json").read_text())["rolling_domain"]
        spec.update(grants=[(0x12ff0000,0x13010000), (0x12000000,0x12020000),
                            (0x13800000,0x13900000)],reservations=[])
        ranked,_ = candidates(policy(),spec,())
        self.assertTrue(ranked.complete)
        self.assertTrue(any(0x13000000 <= p for l in ranked.layouts for p in l.pages))
        for layout in ranked.layouts:
            page_spans(policy(),layout.pages,bounds(spec))
            self.assertTrue(all(p<0x13800000 for p in layout.pages))

    def test_ranges(self):
        self.assertEqual(lower_pages(HEADER, policy()), (HEADER, *check_cart(HEADER, policy())))
        for pages in (BASE, ALT):
            _, slots, ring = lower_pages(HEADER, policy(), list(pages))
            self.assertEqual(slots, [(p-4, p+0x7004) for p in pages])
            self.assertEqual(ring, (0x1fff0800, 0x1fff0c00))
        lower_pages(HEADER, policy(ALT[1]-4), ALT)
        with self.assertRaises(ValueError):
            lower_pages(HEADER, policy(ALT[1]-3), ALT)
        for pages in ([], BASE[:3], ALT+ALT, BASE[:3]+BASE[:1], FOUR,
                      [float(p) for p in ALT], (*ALT[:3],0x12010000)):
            with self.assertRaises(ValueError):
                lower_pages(HEADER, policy(), pages)

    def test_grants(self):
        spans = guarded(FOUR)
        lo, hi = spans[-1]
        for pages in (FOUR, FOUR[::-1], ALT[::-1], OUTSIDE):
            _, result, _ = lower_pages(HEADER, policy(), pages, grants=guarded(pages))
            self.assertEqual(result, guarded(pages))
        lower_pages(HEADER, policy(), FOUR, grants=spans, reservations=[(hi, hi+4)])
        for bad in ([], [(lo+1, hi)], [(lo, hi-1)], [(lo, hi-4), (hi-4, hi)],
                    [(hi, lo)], [(lo, float(hi))], [(0, 1 << 32)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lower_pages(HEADER, policy(), FOUR, grants=spans[:-1]+bad)
        for reserved in ([(hi-1, hi)], [(lo-4, lo+1)], [(hi, lo)], [None]):
            with self.subTest(reserved=reserved), self.assertRaises(ValueError):
                lower_pages(HEADER, policy(), FOUR, grants=spans, reservations=reserved)
        with self.assertRaises(ValueError):
            lower_pages(HEADER, policy(), grants=[])

    def test_exclusions(self):
        # Even a broad caller window cannot override the device layout.
        for p in (0x10000800, 0x10700800, 0x10800800, 0x12200800, 0x13800800,
                  0x1fff0800, 0x12010000, 0x1200a000, 0x13000000, 0x137f0a00):
            with self.subTest(p=p), self.assertRaises(ValueError):
                lower_pages(HEADER, policy(), (*FOUR[:3],p), grants=[(0x10000000,0x14000000)])
        # Guard words touch the neighboring payload even at a 0x7000 stride.
        with self.assertRaises(ValueError):
            lower_pages(HEADER, policy(), (*BASE[:3], BASE[2]+0x7000))

    def test_session(self):
        for pages, mask in ((BASE, 3), (ALT, 5), (FOUR, 1), (OUTSIDE, 0)):
            grants = DEFAULT_GRANTS if pages in (BASE, ALT) else guarded(pages)
            controller, _, _ = lower_pages(HEADER, policy(), pages, grants=grants)
            # Both scratch guards change only if the actual native DMA covers them.
            # Full native reads bracket rolling waves and two descriptor wraps.
            for model in (SESSION, "#define V8C_ROLL_PLANNED 1\n"+SESSION, SPLIT):
                with self.subTest(pages=pages, split=model is SPLIT):
                    code = model.replace('#include "v8_image_c_roll.h"', controller)
                    if not mask and model is SESSION:
                        # An out-of-scratch page 0 corruption must survive
                        # native writes and fail the closing guard check.
                        code = code.replace("reason==why[fault]",
                            "reason==((fault==4 || fault==14) ? 257 : why[fault])")
                        code = code.replace("assert(!stops);",
                            "assert(stops==(fault==4 || fault==14));")
                    checks = f"""
    unsigned expected[4]={{{','.join(map(str,pages))}}};
    assert(v8r_overlay=={mask});
    for (unsigned i=0;i<4;i++) {{
        assert(v8c_roll_source(i)==expected[i]);
        assert(v8r_reserved(expected[i],512));
    }}
    assert(v8r_reserved(0x107c0600,512)=={int(ALT[1] in pages)});
    assert(v8r_reserved(0x107c7800,512)=={int(ALT[1] in pages)});
    assert(!v8r_reserved(0x107c7a00,512));
    for (unsigned i=0;i<4;i++) {{
        unsigned p=expected[i];
        assert(v8r_reserved(p-4,4) && v8r_reserved(p+0x7000,4));
        if (p<0x12000000 || p>=0x12020000) {{
            assert(!v8r_reserved(p-8,4) && !v8r_reserved(p+0x7004,4));
        }}
    }}
"""
                    code = code.replace("int main(void) {", "int main(void) {" + checks)
                    self.assertIn("unsigned expected[4]", code)
                    test_roll.TestRoll.run_model(self, code)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
