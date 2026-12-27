"""Small synthetic band ledgers including one transfer under the first consumer."""
import unittest

from .band_events import compare, costs, validate


def example(kind="observed"):
    x = dict(part=0, start=1, end=5, size=64, cart=0, carried=False)
    y = dict(part=0, start=8, end=18, size=64, cart=64, carried=True,
             launch=[7, 9], join=[17, 18])
    return dict(case=kind, clock_hz=46875000, evidence=kind, wall=24,
                bands=[dict(band=0, slot=0, pi=[x], consume=[9, 16], carry=False),
                       dict(band=1, slot=1, pi=[y], consume=[19, 24], carry=True,
                            head_required=2, head_seen=2, head_read=[5, 7], raw=[4, 6])],
                poll_spans=[dict(lo=5, hi=7)], publications=[dict(start=0, end=1)])


class BandTests(unittest.TestCase):
    def test_overlap(self):
        c = example()
        self.assertIs(validate(c), c)
        self.assertEqual(costs(c), dict(wall=24, consumer=12, gate=0, plain_pi=4,
                                       carried_exposed=4, publish=1, poll=2,
                                       other=1, carry_brackets=3, exposed_pi=8))

    def test_compare_preserves_uncertainty_and_unknowns(self):
        m, o = example("modeled"), example()
        m["bands"][1]["raw"] = [3, 3]
        result = compare(m, o)
        self.assertEqual(result["bands"][1]["raw"], [1, 3])
        self.assertEqual(result["bands"][1]["poll_minus_raw"], [[2, 4], [-1, 3]])
        self.assertEqual(result["changed"], [])
        o["bands"][1].update(raw=None, slot=None, head_seen=None, head_read=None)
        self.assertIsNone(compare(m, o)["bands"][1]["raw"])

    def test_negative_control(self):
        for key, wrong in (("slot", 0), ("head_seen", 1), ("head_read", [4, 5]),
                           ("consume", [17, 24]), ("raw", [7, 5])):
            c = example()
            c["bands"][1][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(c)

    def test_other_pi_owner(self):
        for kind, p in (("poll_spans", dict(lo=9, hi=12)),
                        ("publications", dict(start=15, end=19))):
            c = example()
            c[kind].append(p)
            with self.assertRaises(ValueError):
                validate(c)
        c = example()
        c["bands"][1]["pi"].append(dict(part=1, cart=128, size=12, carried=False,
                                         start=17, end=19))
        with self.assertRaisesRegex(ValueError, "multiple PI"):
            validate(c)

    def test_wrong_pair(self):
        for change in ("clock", "source", "size", "mode"):
            m, o = example("modeled"), example()
            if change == "clock":
                m["clock_hz"] *= 2
            if change == "source":
                m["bands"][0]["source"], o["bands"][0]["source"] = "c", "d"
            if change == "size":
                m["bands"][0]["pi"][0]["size"] += 1
            if change == "mode":
                m["evidence"] = "observed"
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(m, o)
