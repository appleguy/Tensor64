"""Check the generated page LUT against native scratch and the descriptor ring."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import test_roll
from test_roll_session import SESSION, SPLIT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"tinybrain"))
from joint_ring_v8 import check_cart, lower_pages

HEADER = (HERE.parent/"tinybrain/v8_image_c_roll.h").read_text()
BASE = (0x12000800, 0x12008800, 0x12010800, 0x12018800)
ALT = (0x12000800, 0x107c0800, 0x12008800, 0x107c8800)


def policy(end=0x107c0004):
    return SimpleNamespace(slots=[SimpleNamespace(allocation=(0x10700000, end))])


class TestPages(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(lower_pages(HEADER, policy()), (HEADER, *check_cart(HEADER, policy())))
        for pages in (BASE, ALT):
            _, slots, ring = lower_pages(HEADER, policy(), list(pages))
            self.assertEqual(slots, [(p-4, p+0x7004) for p in pages])
            self.assertEqual(ring, (0x1fff0800, 0x1fff0c00))
        lower_pages(HEADER, policy(ALT[1]-4), ALT)
        with self.assertRaises(ValueError):
            lower_pages(HEADER, policy(ALT[1]-3), ALT)
        for pages in ([], BASE[:3], ALT+ALT, BASE[:3]+BASE[:1], ALT[::-1],
                      [float(p) for p in ALT], (*ALT[:3],0x12010000)):
            with self.assertRaises(ValueError):
                lower_pages(HEADER, policy(), pages)

    def test_session(self):
        for pages, mask in ((BASE, 3), (ALT, 5)):
            controller, _, _ = lower_pages(HEADER, policy(), pages)
            # Both scratch guards change only if the actual native DMA covers them.
            # Full native reads bracket rolling waves and two descriptor wraps.
            for model in (SESSION, "#define V8C_ROLL_PLANNED 1\n"+SESSION, SPLIT):
                with self.subTest(pages=pages, split=model is SPLIT):
                    code = model.replace('#include "v8_image_c_roll.h"', controller)
                    checks = f"""
    unsigned expected[4]={{{','.join(map(str,pages))}}};
    assert(v8r_overlay=={mask});
    for (unsigned i=0;i<4;i++) {{
        assert(v8c_roll_source(i)==expected[i]);
        assert(v8r_reserved(expected[i],512));
    }}
    assert(v8r_reserved(0x107c0600,512)=={int(mask==5)});
    assert(v8r_reserved(0x107c7800,512)=={int(mask==5)});
    assert(!v8r_reserved(0x107c7a00,512));
"""
                    code = code.replace("int main(void) {", "int main(void) {" + checks)
                    self.assertIn("unsigned expected[4]", code)
                    test_roll.TestRoll.run_model(self, code)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
