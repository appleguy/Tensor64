"""Matched serial/ahead samples with fixed pins, paid issue and nested wait."""
import unittest
from ahead_receipt import validate
from test_fixed_slots_receipt import sample as fixed


def sample(tokens=(31928, 21661, 25, 7), *, active=True):
    tag = "TBAH" if active else "TBAS"
    rows = fixed(tokens).replace("TBLF,", tag + ",").replace("tblf28", tag.lower() + "28").splitlines()
    for i, hits in enumerate((0, 20, 0, 32)[:len(tokens)], 1):
        batches, fills = (150, 32) if i == 1 else (48, 0)
        eligible = (batches-hits-fills)*15
        posts = eligible if active else 0
        busy = posts // 2 if i == 1 else posts
        rows.insert(-3, f"{tag},AHEAD,i={i},cold={batches},hit={hits*15},fill={fills*15},"
                    f"tail={batches},serial={eligible-posts},submit={posts},claim={posts},"
                    f"release={batches*16},busy={busy},ready={posts-busy},issue={int(active)},"
                    f"project=10,sample={int(active)},busy_window={3 if busy else 0},"
                    f"wait={5 if active else 0},window={6 if posts>busy else 3 if busy else 0}")
    return "\n".join(rows)


class TestAhead(unittest.TestCase):
    def test_pair(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            for active in (True, False):
                raw = sample(tokens, active=active)
                r = validate(raw.splitlines(), active=active)
                self.assertEqual(r, validate(raw))
                self.assertEqual(r["media"]["build"], "tbah28" if active else "tbas28")
                self.assertEqual(r["terminal"], raw.splitlines()[-1])
                self.assertEqual([p["ahead"]["submit" if active else "serial"] for p in r["phases"][1:]],
                                 [1770, 420, 720, 240][:len(tokens)])
                with self.assertRaises(ValueError):
                    validate(raw, active=not active)

    def test_bad(self):
        raw = sample()
        for old, new in (("hit=300,", "hit=0,"), ("fill=480,", "fill=479,"),
                         ("release=2400,", "release=2399,"), ("claim=420,", "claim=0,"),
                         ("busy=420,", "busy=419,"), ("wait=5,", "wait=11,"),
                         ("issue=1,", "issue=4,"), ("sample=1,", "sample=0,"),
                         ("busy_window=3,", "busy_window=7,"), ("window=6\n", "window=3\n"),
                         ("TBAH,WAVE", "TBAS,WAVE"), ("tbah28", "tbas28"),
                         ("AHEAD,i=1", "AHEAD,i=2"), ("AHEAD,i=1", "EXTRA,i=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(raw.replace(old, new, 1))
        for bad in (fixed(), raw.splitlines()[-1], raw.replace("TBAH", "TBAS").replace("tbah28", "tbas28"),
                    sample(active=False).replace("wait=0,", "wait=1,")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
