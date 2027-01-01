import unittest

import joint
import plan
from geometry import PlacementError
from program_images import faults, from_symbols, reload_cost
from test_joint_reply import MACHINE, WORK, layout, prompt

PRICE = dict(MACHINE, program_reload=dict(extra_us=2., min_bytes=1024))


def image(address, size=1376, **counts):
    return dict(dict(name="loop", address=address, bytes=size, first=1000, later=50), **counts)


class ProgramImageTest(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(faults(image(0x8005ba40)), [])
        self.assertEqual(len(faults(image(0x8005b870))), 1)
        self.assertEqual(len(faults(image(0x8005bfc0))), 1)
        self.assertEqual(faults(image(0x80080cf0, 16)), [])
        self.assertEqual(len(faults(image(0x80080cd0, 32))), 1)
        self.assertEqual(faults(image(0x80001040, 4000)), [])

    def test_symbols(self):
        found = from_symbols(dict(a_start=64, a_end=128, b_start=256, _end=512), dict(a=(3, 1)))
        self.assertEqual(found, [dict(name="a", address=64, bytes=64, first=3, later=1)])

    def test_recorded_build_is_priced_and_gaps_are_listed(self):
        doc = dict(recorded=True, programs=[image(0x8005b870), image(0x8005b820)])
        first, later, unpriced = reload_cost(doc, PRICE)
        self.assertAlmostEqual(first, 2.)
        self.assertAlmostEqual(later, .1)
        self.assertEqual(unpriced, ["loop"])

    def test_solver_rejects_new_and_charges_recorded(self):
        def variant(name, **extra):
            return dict(name=name, layout=dict(layout("ram"), **extra), choice=(1, 1, 0, "first", 1))
        good, bad = image(0x80010000), image(0x80010010)
        case = dict(name="p", prompt_tokens=1, routes=[{}]*2, mandatory_prompt=[],
                    prompts={n: prompt(10, 500) for n in ("good", "new", "recorded")})
        out = joint.solve_replies(plan, WORK, PRICE, [case], [
            variant("good", programs=[good]), variant("new", programs=[bad]),
            variant("recorded", programs=[bad], recorded=True)], [1, 3])
        self.assertEqual(out["layout"]["name"], "good")
        self.assertIn("16 B past a 64 B", out["rejected"]["new"])
        rows = {r["name"]: r["rows"] for r in out["evaluated"]}
        self.assertAlmostEqual(rows["recorded"][0]["wall_ms"] - rows["good"][0]["wall_ms"], 2.)
        self.assertAlmostEqual(rows["recorded"][1]["wall_ms"] - rows["good"][1]["wall_ms"], 2.2)
        self.assertAlmostEqual(rows["recorded"][1]["first_ms"] - rows["good"][1]["first_ms"], 2.)


if __name__ == "__main__":
    unittest.main()
