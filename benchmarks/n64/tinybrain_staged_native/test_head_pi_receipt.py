"""Paired head PI wire checks with unchanged physical-path dependencies."""
import unittest
from head_pi_receipt import validate
from test_down_ahead_receipt import sample as down


def sample(tokens=(31928, 21661, 25, 7), *, active=True):
    tag = "TBPH" if active else "TBPG"
    raw = down(tokens).replace("TBDH,", tag + ",").replace("tbdh28", tag.lower()+"28")
    # Reassign warm REST wall and PI to OP9 while keeping the same phase clocks.
    raw = raw.replace("op=0,wall=51,reader=33,copy=4,rail=19,sd=9,pi=3,",
                      "op=0,wall=39,reader=33,copy=4,rail=17,sd=9,pi=1,")
    raw = raw.replace("op=9,wall=1,reader=1,copy=0,rail=1,sd=0,pi=1,",
                      "op=9,wall=13,reader=5,copy=0,rail=3,sd=0,pi=3,")
    rows = raw.splitlines()
    rows.insert(-3, tag + ",HEADPI,i=1,reads=0,ahead=0,slot0=0,slot1=0,bytes=0,tail=0,"
                "busy=0,issue=0,span=0,wait=0,project=0,busy_window=0")
    for i in range(2, len(tokens)+1):
        rows.insert(-3, f"{tag},HEADPI,i={i},reads=308,ahead={307 if active else 0},"
                    f"slot0=154,slot1=154,bytes=20165120,tail=1,busy=308,issue=3,"
                    f"span={10 if active else 4},wait=2,project=7,busy_window={6 if active else 0}")
    return "\n".join(rows)


class TestHeadPI(unittest.TestCase):
    def test_stops(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            for active in (True, False):
                raw = sample(tokens, active=active)
                r = validate(raw.splitlines(), active=active)
                self.assertEqual(r, validate(raw))
                self.assertEqual(r["terminal"], raw.splitlines()[-1])
                self.assertEqual([p["head_pi"]["ahead"] for p in r["phases"][1:]],
                                 [0] + [307 if active else 0]*(len(tokens)-1))
                with self.assertRaises(ValueError):
                    validate(raw, active=not active)

    def test_no_busy_edge_required_at_join(self):
        for n in (0, 1):
            validate(sample().replace("busy=308,", f"busy={n},").replace("busy_window=6", "busy_window=0"))

    def test_reject(self):
        raw = sample()
        for old, new in (("TBPH,HEADPI", "TBPG,HEADPI"), ("HEADPI,i=1", "HEADPI,i=2"),
                         ("HEADPI,i=1,reads=0", "HEADPI,i=1,reads=1"),
                         ("slot0=154", "slot0=155"), ("bytes=20165120,tail=1", "bytes=20160000,tail=1"),
                         ("ahead=307", "ahead=308"), ("tail=1,busy=308", "tail=0,busy=308"),
                         ("busy=308,", "busy=309,"), ("busy_window=6", "busy_window=0"),
                         ("span=10,", "span=8,"), ("wait=2,project=7", "wait=3,project=7"),
                         ("issue=3,span=10", "issue=5,span=10"), ("claim=308,", "claim=0,")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(raw.replace(old, new, 1))
        for bad in (down(), raw.splitlines()[-1], raw.replace("TBPH", "TBPG").replace("tbph28", "tbpg28"),
                    sample(active=False).replace("span=4,", "span=10,")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
