import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from split_integrity_v1 import (
    CURRENT_TOKENIZER_SHA256,
    ROLES,
    SCHEMA,
    main,
    validate_receipts,
)


def h(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


class SplitIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = {}
        for role in ROLES:
            self.write(role, [{"item_key_sha256": h(role), "source_sha256": h(role + " source"),
                               "normalized_sha256": h(role + " normalized")}])

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, role, items, tokenizer=CURRENT_TOKENIZER_SHA256):
        path = self.root / f"{role}.json"
        path.write_text(json.dumps({"schema_version": SCHEMA, "role": role,
                                    "tokenizer_sha256": tokenizer, "items": items}), encoding="utf-8")
        self.paths[role] = path

    def test_disjoint_memberships_pass_with_explicit_nonclearance(self):
        report = validate_receipts(self.paths)
        self.assertEqual(report["result"], "PASS_ENUMERATED_HASH_RULES_ONLY")
        self.assertFalse(report["clearance"])
        self.assertEqual(len(report["pairwise_intersections"]), 6)

    def test_exact_item_and_content_overlap_fails(self):
        overlap = {"item_key_sha256": h("train"), "source_sha256": h("train source"),
                   "normalized_sha256": h("train normalized")}
        self.write("lockbox", [overlap])
        report = validate_receipts(self.paths)
        self.assertEqual(report["result"], "FAIL_OVERLAP")
        self.assertTrue(any(pair["left"] == "train" and pair["right"] == "lockbox"
                            and any(pair["overlap_counts"].values())
                            for pair in report["pairwise_intersections"]))

    def test_missing_role_fails_closed(self):
        del self.paths["confirmation"]
        with self.assertRaisesRegex(ValueError, "missing required role"):
            validate_receipts(self.paths)

    def test_missing_input_cli_fails_closed(self):
        args = []
        for role in ROLES:
            args.extend([f"--{role}", str(self.paths[role] if role != "confirmation" else self.root / "absent.json")])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(main(args), 2)
        self.assertIn('"result": "FAIL_INPUT"', stderr.getvalue())

    def test_stale_1888_tokenizer_is_rejected(self):
        self.write("train", [{"item_key_sha256": h("x"), "source_sha256": h("xs"),
                              "normalized_sha256": h("xn")}],
                   "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db")
        with self.assertRaisesRegex(ValueError, "not the selected b6f63"):
            validate_receipts(self.paths)


if __name__ == "__main__":
    unittest.main()
