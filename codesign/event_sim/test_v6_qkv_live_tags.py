"""Deterministic clean-tag and ownership counterexamples for the folded reader."""
from pathlib import Path
import re
import unittest

from . import v6_qkv_live_tags as t


class TestQkvLiveTags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = (Path(__file__).resolve().parents[2]
                 / "benchmarks/n64/v6_qkv_train/plan.h").read_text()
        by_name = t.boundary.guest(train)
        indices = re.search(r"\btrain\[\]\s*=\s*\{([^}]+)", train)[1]
        first = [int(i) for i in indices.split(",") if i.strip()]
        cuts = [(t.NAMES.index(name), offset, n, i == len(parts)-1)
                for name, parts in by_name.items()
                for i, (_, offset, n) in enumerate(parts)]
        cls.rows = [cuts[i] for i in first]

    def test_concurrent_needs_q_reads_at_short_live(self):
        before = t.before_reader(self.rows, "c")
        kv_only = t.reader_indices(3, 1, auxiliaries=False)
        extra, _ = t.output_masks(before, kv_only)
        self.assertEqual(len(extra["O0"]), 14)
        self.assertEqual(extra["O0"][:2], [1152, 1168])
        q_only = {t.inv.index(a) for a in t.region(t.QK_OUT, 12*t.ROW)}
        self.assertEqual(t.output_masks(before, q_only)[0], {})

    def test_boundary_and_full_length(self):
        for layer in (0, 3, 4, 5, 11):
            self.assertEqual(len(t.reader_indices(layer, 1, auxiliaries=False)), 16)
            self.assertEqual(len(t.reader_indices(layer, 32, auxiliaries=False)), 512)
            for live in (1, 29, 30, 34, 64, 65, 128):
                before = t.before_reader(self.rows, "c")
                mask, old = t.output_masks(before, t.reader_indices(layer, live))
                self.assertEqual(mask, {})
                following = t.before_reader(self.rows, "c", old, lifted=bool(layer % 2))
                self.assertEqual(t.output_masks(following, t.reader_indices((layer+1) % 12, 1))[0], {})

    def test_stale_o4_o8_and_serial_control(self):
        before = t.before_reader(self.rows, "c")
        mask, _ = t.output_masks(before, t.reader_indices(3, 34), kept=())
        self.assertEqual({k: len(v) for k, v in mask.items()}, {"O4": 48, "O8": 48})
        serial = t.before_reader(self.rows, "r")
        self.assertEqual(t.output_masks(serial, set())[0], {})

    def test_destination_cannot_reopen_before_consumer_retires(self):
        rows = [*self.rows]
        # Open O0 before Q0 retires in the serial schedule.
        rows[0] = (20, 0, t.inv.Q, True)
        with self.assertRaisesRegex(ValueError, "overwrites live QKV"):
            t.before_reader(rows, "r")

    def test_hit_invalidation_does_not_evict_other_physical_tag(self):
        tags = t.inv.Tags()
        tags.consume([0])
        t.invalidate(tags, [t.inv.CACHE])
        self.assertEqual(tags.consume([0]), [0])

    def test_split_owner_requires_full_join(self):
        rows = [(band, off, n, ready and band != 17) for band, off, n, ready in self.rows]
        with self.assertRaisesRegex(ValueError, "before exclusive complete"):
            t.before_reader(rows, "c")


if __name__ == "__main__":
    unittest.main()
