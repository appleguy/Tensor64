import hashlib
import json
import unittest

from build_tinystories_generation_panel import build_panel


def rows(*texts):
    return b"".join((json.dumps(dict(text=t, record_id=hashlib.sha256(t.encode()).hexdigest()))
                     + "\n").encode() for t in texts)


class StoryPanelTest(unittest.TestCase):
    def test_only_exact_openings_and_one_per_duplicate(self):
        opening = "The little gray bird lived in the garden."
        other = "There was once a quiet village by the sea."
        tail = " The secret answer was never printed. " + "Then the bird flew far away. " * 8
        raw = rows(opening + tail, opening + tail + "The end.", other + tail)
        digest = hashlib.sha256(raw).hexdigest()
        out = build_panel(raw, digest, 2)
        self.assertEqual({row["prompt"] for row in out}, {opening, other})
        self.assertTrue(all(set(row) == {"id", "prompt"} for row in out))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            build_panel(raw, digest, 3)

    def test_reject_wrong_bytes_or_repeat_id(self):
        raw = rows("Duplicate", "Duplicate")
        with self.assertRaisesRegex(ValueError, "digest"):
            build_panel(raw, "0" * 64, 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_panel(raw, hashlib.sha256(raw).hexdigest(), 1)
