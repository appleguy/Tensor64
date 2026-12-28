"""Exercise the two-block V6KA sweep, clock wrap and diagnostic rows."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-attention-append"


def receipt():
    lines, emit = packet("V6KA")
    emit("BOOT", build="v6ka28", schema=1, ctx=128, heads=12, kv=4, dim=64,
         count_hz=46875000, cases=117)
    emit("PLAN", lives="4/8/16/32/64/65/96/127/128", main="hffhfhhf", unroll="huuh", diag="64/65/128")
    at = 2**32-35
    for live in (4, 8, 16, 32, 64, 65, 96, 127, 128):
        emit("CAL", live=live, pre_min=2, pre_max=4, post_min=1, post_max=3)
        orders = [("main", "hffhfhhf"), ("unroll", "huuh")]
        if live in (64, 65, 128):
            orders.append(("diag", "hfu"))
        for mode, order in orders:
            for rep, arm in enumerate(order):
                stamp = mode == "diag"
                emit("TIME", live=live, mode=mode, rep=rep, arm=arm, append_start=at,
                     append_end=(at+30) % 2**32, start=(at+40) % 2**32, end=(at+440) % 2**32,
                     append=30, wall=400, qk=stamp*80, soft=stamp*90, av=stamp*130,
                     groups=stamp*4, kv_bad=0, out_bad=0)
                at = (at+500) % 2**32
    emit("END", cases=117, errors=0)
    return ("\n".join(lines)+"\n").encode()


class Append(unittest.TestCase):
    def test_registration_and_clock(self):
        self.assertEqual(runner.IMAGES[TARGET],
                         (294912, "b3006447b8957226347e5c07e48dc15668191a839830a99081e2f87ed3377194"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_attention_append_log"), modules.index("q8_capture_log"))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(receipt())
        result = wire.result(TARGET, 0)
        self.assertFalse(result["timing_usable"])
        self.assertEqual(len(result["brackets"]), 9)
        rows = result["cases"]
        self.assertEqual(len(rows), 117)
        self.assertEqual([c["live"] for c in rows if c["groups"]], [64]*3+[65]*3+[128]*3)
        self.assertLess(rows[0]["start"], rows[0]["append_end"])
        for row in rows:
            self.assertEqual((row["append"], row["gap"], row["wall"], row["total"]), (30, 10, 400, 440))

    def test_rejections(self):
        raw = receipt()
        for src, dst in ((b"build=v6ka28", b"build=v6attn1"), (b"cases=117", b"cases=108"),
                         (b"kv=4", b"kv=2"), (b"64/65/96", b"64/96"), (b"live=65", b"live=64"),
                         (b"pre_min=2", b"pre_min=5"), (b"post_max=3", b"post_max=0"),
                         (b"rep=0,arm=h", b"rep=0,arm=f"), (b"mode=unroll,rep=0", b"mode=unroll,rep=8"),
                         (b"mode=diag", b"mode=main"), (b"append=30", b"append=29"),
                         (b"wall=400", b"wall=440"), (b"start=5,end=405", b"start=4294967270,end=374"),
                         (b"append_end=4294967291", b"append_end=0"),
                         (b"groups=4", b"groups=3"), (b"groups=0", b"groups=4"),
                         (b"qk=0", b"qk=1"), (b"soft=90", b"soft=0"), (b"av=130", b"av=240"),
                         (b"kv_bad=0", b"kv_bad=1"), (b"out_bad=0", b"out_bad=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw+raw, raw[:-1], raw.replace(b"V6KA,TIME", b"ATTN,TIME", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6KA,FAIL,reason=setup\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.117
