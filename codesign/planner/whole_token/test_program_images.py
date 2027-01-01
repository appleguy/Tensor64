import unittest

import joint
import plan
from program_images import faults, from_transfers, reload_cost
from test_joint_reply import MACHINE, WORK, layout, prompt

PRICE = dict(MACHINE, program_reload=dict(loop=dict(extra_us=2.)))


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

    def test_only_sent_images_count(self):
        found = from_transfers([(64, 128, 0), (64, 128, 0), (64, 128, 2), (512, 64, 1)],
                               dict(loop=64, dormant=256))
        self.assertEqual(found, [dict(name="loop", address=64, bytes=128, first=2, later=1),
                                 dict(name="0x200", address=512, bytes=64, first=0, later=1)])

    def test_price_needs_a_measured_image_that_is_loaded(self):
        doc = dict(programs=[image(0x8005b870), image(0x8005b820, name="other"),
                             image(0x8005b820, name="dormant", first=0, later=0)])
        first, later, unpriced = reload_cost(doc, PRICE)
        self.assertAlmostEqual(first, 2.)
        self.assertAlmostEqual(later, .1)
        self.assertEqual(unpriced, ["other"])
        self.assertEqual(reload_cost(doc, MACHINE)[:2], (0., 0.))

    def test_solver_charges_the_price_and_names_gaps(self):
        def variant(name, *images):
            return dict(name=name, layout=dict(layout("ram"), programs=list(images)), choice=(1, 1, 0, "first", 1))
        case = dict(name="p", prompt_tokens=1, routes=[{}]*2, mandatory_prompt=[],
                    prompts={n: prompt(10, 500) for n in ("good", "off", "open")})
        out = joint.solve_replies(plan, WORK, PRICE, [case], [
            variant("good", image(0x80010000)), variant("off", image(0x80010010)),
            variant("open", image(0x80010010, name="other"))], [1, 3])
        self.assertEqual(out["layout"]["name"], "good")
        found = {r["name"]: r for r in out["evaluated"]}
        gain = lambda i, key: found["off"]["rows"][i][key] - found["good"]["rows"][i][key]
        self.assertAlmostEqual(gain(0, "wall_ms"), 2.)
        self.assertAlmostEqual(gain(1, "wall_ms"), 2.2)
        self.assertAlmostEqual(gain(1, "first_ms"), 2.)
        self.assertEqual(found["open"]["program_faults_unpriced"], ["other"])


if __name__ == "__main__":
    unittest.main()
