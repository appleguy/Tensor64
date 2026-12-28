"""T64INV directory receipts for the six scoped read-only locations."""
import unittest

from scripts import tinybrain_inventory_log as inv
from scripts.test_tinybrain_inventory import receipt, V8


def slots(index=1, item=V8):
    rows = receipt((item,) if item else ()).replace(inv.BUILD, inv.PATHS_BUILD).splitlines()
    result = rows[:2]
    for i, _ in enumerate(inv.DIRECTORIES):
        if i == index:
            result.extend(rows[2:-2])
        hit = int(bool(item) and i == index)
        first = int(bool(item) and i > index)
        present = int(i == 0 or i == index)
        result.append(f"T64INV,DIR,id={i},present={present},first={first},count={hit},rc=0")
    return result + rows[-2:]


class Locations(unittest.TestCase):
    def test_missing_distinct_from_empty(self):
        result = inv.verify(slots(2, None), paths=True)
        self.assertEqual([d["present"] for d in result["directories"]], [1, 0, 1, 0, 0, 0])
        self.assertEqual(result["listing"], "empty")
        self.assertTrue(result["names_complete"])
        self.assertFalse(result["timing_usable"])

    def test_path_and_model(self):
        for i, directory in enumerate(inv.DIRECTORIES):
            result = inv.verify(slots(i), paths=True)
            self.assertEqual(result["files"][0]["path"], directory.rstrip("/") + "/TB360V8.GGUF")
            self.assertEqual(result["files"][0]["map"]["contig"], 1)

    def test_size_only(self):
        body = ("weights.bin", *V8[1:])
        result = inv.verify(slots(3, body), paths=True)
        self.assertEqual(result["listing"], "size_candidate")
        self.assertFalse(result["names_complete"])
        with self.assertRaises(ValueError):
            inv.verify(slots(0, body), paths=True)
        with self.assertRaises(ValueError):
            inv.verify(slots(1, ("weights.bin", 512, [(4096, 1)])), paths=True)

    def test_wrong_directory_and_partial_records(self):
        for old, new in (("DIR,id=0,present=1", "DIR,id=0,present=0"),
                         ("DIR,id=1,present=1", "DIR,id=1,present=0"),
                         ("DIR,id=4", "DIR,id=3"),
                         ("first=1,count=0", "first=0,count=0"),
                         ("id=5,present=0,first=1,count=0,rc=0",
                          "id=5,present=0,first=1,count=0,rc=1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                inv.verify([r.replace(old, new) for r in slots()], paths=True)
        with self.assertRaises(ValueError):
            inv.verify(slots()[:-3] + slots()[-2:], paths=True)

    def test_failed_dir_clean_release(self):
        rows = slots(1, None)
        rows = rows[:3] + [rows[3].replace("rc=0", "rc=1"), rows[-2],
                           rows[-1].replace("list=0", "list=1").replace("ok=1", "ok=0")]
        with self.assertRaises(ValueError):
            inv.verify(rows, paths=True)
        self.assertFalse(inv.verify(rows, rejected=True, paths=True)["inventory_usable"])

    def test_disjoint_builds(self):
        with self.assertRaises(ValueError):
            inv.verify(receipt().splitlines(), paths=True)
        with self.assertRaises(ValueError):
            inv.verify(slots())


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.299
