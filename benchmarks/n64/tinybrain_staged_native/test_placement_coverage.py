"""Small independent demand and lifetime checks for a replay."""
import unittest

from placement_coverage import check_schedule


def band(lba, start, ram):
    names = ("pi_issue", "pi_join", "ram_ready", "use", "ram_release")
    return dict(lba=lba, ram=ram, bytes=512, valid=420,
                times={op: [start+i, start+i+1] for i, op in enumerate(names)})


class PlacementCoverage(unittest.TestCase):
    def setUp(self):
        self.doc = dict(image="toy", layers=0, attention=[], head=[
            dict(lba=sector, padded_bytes=512) for sector in (10, 11)])
        self.phase = dict(i=2, input=3, calls=3, pi_bytes=1536)
        self.rows = [band(10, 0, 0), band(11, 2, 512)]
        self.plan = dict(layout=[[0, 512], [512, 1024]], waves=[
            dict(start=0, end=7, kind="head", layer=-1, packets=self.rows)])

    def check(self, native=None):
        return check_schedule(self.doc, dict(waves=[]), self.phase, self.plan, native)

    def test_different_slots_allow_overlap(self):
        self.assertEqual(self.check()["outside_bytes"], 512)

    def test_reuse_before_release(self):
        self.rows[1]["ram"] = 0
        with self.assertRaisesRegex(ValueError, "premature"):
            self.check()

    def test_duplicate_with_identical_totals(self):
        self.rows[1]["lba"] = 10
        with self.assertRaisesRegex(ValueError, "identities"):
            self.check()

    def test_no_join(self):
        del self.rows[0]["times"]["pi_join"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check()

    def test_native_order_and_input(self):
        job = dict(role="router", cart=123, lba=12, pi_bytes=512, valid_bytes=420)
        native = dict(phases={"2": dict(input=3, jobs=[job])})
        self.plan["model"] = dict(scratch=[1024, 1536], packed="toy", input=3)
        b = dict(band(12, 9, 1024), role="router", source=123)
        b["times"].update(sd_issue=[7, 8], sd_ready=[8, 9])
        self.plan["waves"].append(dict(kind="native", start=7, end=14, packets=[b]))
        self.assertEqual(self.check(native)["outside_bytes"], 0)
        b["source"] += 1
        with self.assertRaisesRegex(ValueError, "native schedule"):
            self.check(native)
        native["phases"]["2"]["input"] = 5
        with self.assertRaisesRegex(ValueError, "wrong scheduled"):
            self.check(native)


if __name__ == "__main__":
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
