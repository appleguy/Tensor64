"""Check closure and projection coverage on the existing whole-session fixture."""
import unittest

import whole_v6_cost_receipt as cost
from test_plan_observation import sample as observed


def sample(tokens=(31928, 21661, 25, 7)):
    rows = observed(tokens).splitlines()
    for j, row in enumerate(rows):
        if row.startswith("TBDS,RPI,"):
            n = int(row.split("busy_join=")[1].split(",")[0])
            early = 26 * (n // 28)
            rows[j] = (row.replace("early=0", f"early={early}")
                       .replace("busy_use=0", f"busy_use={early}")
                       .replace("busy_release=0", f"busy_release={early}")
                       .replace("ready_before_use=0", "ready_before_use=1"))
    base = cost.validate_plan(rows, rom_zhash=cost.BOTH_ROM)
    pos = max(j for j, row in enumerate(rows) if row.startswith("TBDS,IMEM_END,")) + 1
    data = []
    for i, phase in enumerate(base["phases"][1:], 1):
        proj = phase["projection"]
        a, g, d = proj["ajobs"], phase["mix"]["projects"], proj["djobs"]
        calls = (a//4, a//4, a//4, g//2, g-g//2, d//2, a-3*(a//4), d-d//2,
                 proj["heads"], proj["scans"], 12)
        for r, n in enumerate(calls):
            clocks = (7, 1, 4, 1, 1, 2, 2, 1, 1, 1) if r in (3, 4) else (0,)*10
            pairs = zip(cost.FIELDS.split(), (i, r, n, *clocks), strict=True)
            data.append("TBDS,COST," + ",".join(f"{k}={v}" for k, v in pairs))
    return "\n".join(rows[:pos] + data + ["TBDS,CLOCK,n=256,ticks=832"] + rows[pos:])


class WholeV6Cost(unittest.TestCase):
    def test_closure_and_short_stop(self):
        for tokens in ((7,), (31928, 7), (31928, 21661, 25, 7)):
            with self.subTest(tokens=tokens):
                out = cost.validate(sample(tokens), rom_zhash=cost.COST_ROM)
                self.assertEqual(len(out["phases"]), len(tokens)+1)
                row = out["phases"][1]["cost"]["gate"]
                self.assertEqual(sum(row["disjoint"].values()), row["wall"])
                self.assertEqual(row["disjoint"]["rsp_window_unresolved"], 2)
                self.assertEqual(row["disjoint"]["cpu_fold_in_rsp_window"], 1)

    def test_reject_unclosed_or_misidentified_counters(self):
        raw = sample()
        cases = (("rsp_fold=1", "rsp_fold=51"), ("dspan=2", "dspan=110"),
                 ("n=256,ticks=832", "n=255,ticks=832"), ("r=0,calls=", "r=1,calls="),
                 ("r=8,calls=308", "r=8,calls=309"))
        for old, new in cases:
            with self.subTest(old=old), self.assertRaises(ValueError):
                cost.validate(raw.replace(old, new, 1), rom_zhash=cost.COST_ROM)

    def test_reject_wrong_rom(self):
        with self.assertRaisesRegex(ValueError, "instrumented ROM"):
            cost.validate(sample(), rom_zhash=cost.BOTH_ROM)
