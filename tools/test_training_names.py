"""Exercise display labels without touching the trainer, scheduler or artifacts."""
import unittest

from tools import training_names as names


class TrainingNames(unittest.TestCase):
    def test_stable_key(self):
        for k in ("T8Q", "t8qat"):
            r = names.lookup(k)
            self.assertEqual(r.run_key, k)
            self.assertEqual(r.logical_name, "r1-moe29.finish.fresh-03")
            self.assertIn("fresh-data segment 3", r.title)

    def test_controls(self):
        self.assertEqual(names.lookup("B6Q").logical_name, "r1-moe29.finish.old-04")
        self.assertEqual(names.lookup("t5qat").logical_name, "r1-moe29.finish.old-05")
        self.assertIn("control", names.lookup("t9midqat").title)
        self.assertIn("changed evidence", names.lookup("t8bind").title)
        self.assertNotEqual(names.lookup("trunk8").logical_name, names.lookup("T8Q").logical_name)

    def test_context(self):
        nameset = [names.lookup("r1-moe29.context." + k) for k in names.PILOTS]
        self.assertEqual(len({r.logical_name for r in nameset}), 4)
        self.assertTrue(all(r.logical_name == r.run_key for r in nameset))
        self.assertIn("32 tokens of overlap", nameset[-1].title)

    def test_pilot_sidecars(self):
        for key, variant in zip(("c128", "c256", "c512", "co128"), names.PILOTS):
            for prefix in ("", "data-", "run-"):
                item = names.lookup(prefix + key)
                self.assertEqual(item.logical_name, "r1-moe29.context." + variant)
                self.assertEqual(item.run_key, prefix + key)

    def test_unknown_never_guesses(self):
        for key in ("trunk99", "foo", "dawn-t8qat-pre", "t8qat2"):
            self.assertEqual(names.lookup(key).display, key)
            self.assertIsNone(names.lookup(key).logical_name)

    def test_queue(self):
        q = ["# private", " t8bind p.json  ", "", "trunk9 # comment", "t8bind"]
        self.assertEqual(list(names.queue_keys(q)), ["t8bind", "trunk9", "t8bind"])

    def test_reject_bad_labels(self):
        for bad in ("T8Q", "R1.pilot.128", ".pilot.128", "a.b.c.d", "a.b.1/2", "r1..v"):
            with self.assertRaises(ValueError):
                names.label("key", bad, "Control")
        with self.assertRaises(ValueError):
            names.label("key", "r1.moe.new", "  ")


if __name__ == "__main__":
    unittest.main()
