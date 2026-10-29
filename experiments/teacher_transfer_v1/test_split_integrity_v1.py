import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from split_integrity_v1 import CURRENT_TOKENIZER_SHA256, ITEM_FIELDS, ROLES, SCHEMA, main, validate_receipts


def h(value: bytes) -> str:
    import hashlib
    return hashlib.sha256(value).hexdigest()


class SplitIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = {}
        self.roots = {}
        for role in ROLES:
            self.roots[role] = self.root / role
            self.roots[role].mkdir()
            self.write(role, [self.item(role, "one")])

    def tearDown(self):
        self.tmp.cleanup()

    def item(self, role, suffix, source=None, normalized=None):
        source = source if source is not None else f"{role} source {suffix}".encode()
        normalized = normalized if normalized is not None else f"{role} normalized {suffix}".encode()
        source_path, normalized_path = f"source-{suffix}.bin", f"normalized-{suffix}.bin"
        (self.roots[role] / source_path).write_bytes(source)
        (self.roots[role] / normalized_path).write_bytes(normalized)
        return {"item_key_sha256": h(f"{role} key {suffix}".encode()),
                "source_path": source_path, "source_sha256": h(source),
                "normalized_path": normalized_path, "normalized_sha256": h(normalized)}

    def write(self, role, items, tokenizer=CURRENT_TOKENIZER_SHA256):
        path = self.root / f"{role}.json"
        path.write_text(json.dumps({"schema_version": SCHEMA, "role": role,
                                    "tokenizer_sha256": tokenizer, "items": items}), encoding="utf-8")
        self.paths[role] = path

    def test_disjoint_memberships_pass_with_explicit_nonclearance(self):
        report = validate_receipts(self.paths, self.roots)
        self.assertEqual(report["result"], "PASS_ENUMERATED_HASH_RULES_ONLY")
        self.assertFalse(report["clearance"])
        self.assertEqual(len(report["pairwise_intersections"]), 6)

    def test_exact_item_and_content_overlap_fails(self):
        train = json.loads(self.paths["train"].read_text())["items"][0]
        duplicate = dict(train)
        for path_field in ("source_path", "normalized_path"):
            data = (self.roots["train"] / train[path_field]).read_bytes()
            (self.roots["lockbox"] / duplicate[path_field]).write_bytes(data)
        self.write("lockbox", [duplicate])
        report = validate_receipts(self.paths, self.roots)
        self.assertEqual(report["result"], "FAIL_OVERLAP")
        self.assertTrue(any(row["left"] == "train" and row["right"] == "lockbox"
                            and any(row["overlap_counts"].values()) for row in report["pairwise_intersections"]))

    def test_report_never_emits_item_values_or_paths(self):
        stdout = io.StringIO()
        args = []
        for role in ROLES:
            args.extend([f"--{role}", str(self.paths[role])])
            args.extend([f"--{role}-root", str(self.roots[role])])
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(args), 0)
        report = stdout.getvalue()
        for role in ROLES:
            item = json.loads(self.paths[role].read_text())["items"][0]
            for private_value in (item["item_key_sha256"], item["source_sha256"],
                                  item["normalized_sha256"], item["source_path"],
                                  item["normalized_path"], f"{role} source one", f"{role} normalized one"):
                self.assertNotIn(private_value, report)

    def test_fabricated_digest_and_tampered_file_fail_closed(self):
        receipt = json.loads(self.paths["train"].read_text())
        receipt["items"][0]["source_sha256"] = h(b"fabricated source bytes")
        self.paths["train"].write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match file bytes"):
            validate_receipts(self.paths, self.roots)
        item = self.item("train", "replacement")
        self.write("train", [item])
        (self.roots["train"] / item["source_path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "does not match file bytes"):
            validate_receipts(self.paths, self.roots)

    def test_root_escape_and_symlink_alias_fail_closed(self):
        receipt = json.loads(self.paths["train"].read_text())
        receipt["items"][0]["source_path"] = "../outside.bin"
        self.paths["train"].write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stay beneath"):
            validate_receipts(self.paths, self.roots)
        first = self.item("train", "first")
        second = dict(first, item_key_sha256=h(b"unique key"), source_path="source-alias.bin",
                      normalized_path="normalized-alias.bin")
        (self.roots["train"] / second["source_path"]).symlink_to(self.roots["train"] / first["source_path"])
        (self.roots["train"] / second["normalized_path"]).symlink_to(self.roots["train"] / first["normalized_path"])
        self.write("train", [first, second])
        with self.assertRaisesRegex(ValueError, "duplicate or aliased"):
            validate_receipts(self.paths, self.roots)

    def test_within_role_duplicate_key_source_and_normalized_rejected(self):
        for duplicate_field in ("item_key_sha256", "source_sha256", "normalized_sha256"):
            first = self.item("train", f"first-{duplicate_field}")
            second = self.item("train", f"second-{duplicate_field}")
            second[duplicate_field] = first[duplicate_field]
            if duplicate_field == "source_sha256":
                (self.roots["train"] / second["source_path"]).write_bytes(
                    (self.roots["train"] / first["source_path"]).read_bytes())
            if duplicate_field == "normalized_sha256":
                (self.roots["train"] / second["normalized_path"]).write_bytes(
                    (self.roots["train"] / first["normalized_path"]).read_bytes())
            self.write("train", [first, second])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validate_receipts(self.paths, self.roots)

    def test_duplicate_json_keys_rejected(self):
        self.paths["train"].write_text(
            '{"schema_version":"t64-split-membership-v1","schema_version":"t64-split-membership-v1",'
            '"role":"train","tokenizer_sha256":"' + CURRENT_TOKENIZER_SHA256 + '","items":[]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON receipt"):
            validate_receipts(self.paths, self.roots)

    def test_missing_role_and_root_fail_closed(self):
        del self.paths["confirmation"]
        with self.assertRaisesRegex(ValueError, "missing required role"):
            validate_receipts(self.paths, self.roots)
        self.paths["confirmation"] = self.root / "confirmation.json"
        del self.roots["confirmation"]
        with self.assertRaisesRegex(ValueError, "missing explicit file root"):
            validate_receipts(self.paths, self.roots)

    def test_missing_input_cli_fails_closed(self):
        args = []
        for role in ROLES:
            args.extend([f"--{role}", str(self.paths[role] if role != "confirmation" else self.root / "absent.json")])
            args.extend([f"--{role}-root", str(self.roots[role])])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(main(args), 2)
        self.assertIn('"result": "FAIL_INPUT"', stderr.getvalue())

    def test_missing_receipt_cli_hides_caller_path_and_reports_cause(self):
        marker = "PRIVATE_RECEIPT_PATH_MARKER_4f7c91"
        missing = self.root / f"{marker}.json"
        args = [sys.executable, str(Path(__file__).with_name("split_integrity_v1.py"))]
        for role in ROLES:
            receipt = missing if role == "confirmation" else self.paths[role]
            args.extend([f"--{role}", str(receipt), f"--{role}-root", str(self.roots[role])])

        result = subprocess.run(args, capture_output=True, text=True, check=False)

        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn(marker, result.stdout)
        self.assertNotIn(marker, result.stderr)
        error = json.loads(result.stderr)
        self.assertEqual(error["result"], "FAIL_INPUT")
        self.assertEqual(error["error"], "receipt input error: file not found")
        self.assertFalse(error["clearance"])

    def test_stale_tokenizer_is_rejected(self):
        self.write("train", [self.item("train", "stale")], "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db")
        with self.assertRaisesRegex(ValueError, "not the selected b6f63"):
            validate_receipts(self.paths, self.roots)

    def test_item_contract_is_exact(self):
        item = self.item("train", "extra")
        item["unexpected"] = "rejected"
        self.write("train", [item])
        self.assertEqual(set(item) - ITEM_FIELDS, {"unexpected"})
        with self.assertRaisesRegex(ValueError, "missing or unexpected fields"):
            validate_receipts(self.paths, self.roots)


if __name__ == "__main__":
    unittest.main()
