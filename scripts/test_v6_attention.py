"""Offline fixtures for the V6 post-append attention comparison."""
import unittest

from scripts.test_q8_capture import runner
import v6_attention_log as attn


def sample():
    lines = [attn.BOOT]
    for n in attn.LIVE:
        lines.append(f"ATTN,CAL,live={n},pre_min=1,pre_max=4,post_min=1,post_max=4")
        for mode in ("lean", "stamped"):
            for i, arm in enumerate(attn.ORDER):
                groups = 12 if arm == "scalar" else 4
                cost = 20 if mode == "stamped" else 0
                lines.append(f"ATTN,TIME,live={n},mode={mode},rep={i},arm={arm},"
                             f"start=4294967295,end=99,wall=100,qk={cost},soft={cost},"
                             f"av={cost},groups={groups if cost else 0},bad=0")
    return ("\n".join(lines + [attn.END])+"\n").encode()


class V6Attention(unittest.TestCase):
    def test_full(self):
        parsed = runner.logs.verify("v6-attention",sample())
        self.assertFalse(parsed["timing_usable"])
        self.assertEqual(len(parsed["cases"]),64)
        self.assertEqual(len(parsed["brackets"]),8)
        self.assertIn("v6-attention", runner.IMAGES)

    def test_bad(self):
        full = sample()
        for before, after in ((b"v6attn1",b"other"), (b"pre_max=4",b"pre_max=0"),
                              (b"live=4",b"live=8"), (b"bad=0",b"bad=1"),
                              (b"arm=scalar",b"arm=grouped"), (b"rep=0",b"rep=1"),
                              (b"wall=100",b"wall=1"), (b"qk=20",b"qk=90"),
                              (b"av=0",b"av=1"), (b"groups=12",b"groups=4"),
                              (b"soft=20",b"soft=0"), (b"errors=0",b"errors=1")):
            self.assertIn(before,full)
            with self.subTest(before=before), self.assertRaises(ValueError):
                runner.logs.verify("v6-attention",full.replace(before,after,1))
        for raw in (full[:-10],full+full,b"T64BENCH,CRASH\n"+full):
            with self.assertRaises(ValueError):
                runner.logs.verify("v6-attention",raw)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
