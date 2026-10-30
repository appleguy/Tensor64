from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from experiments.teacher_transfer_v1 import lfm25_vocab16k_train_manifest_v1 as manifest


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Lfm25TrainManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "train"
        (self.root / "items").mkdir(parents=True)
        self.receipt_path = Path(self.temp.name) / "train.receipt.json"
        self.items = []
        for i, text in enumerate(("alpha\n" * 10, "βeta\n" * 8, "gamma\n" * 7)):
            name = f"items/{i:06}.normalized"
            data = text.encode("utf-8")
            (self.root / name).write_bytes(data)
            self.items.append({
                "item_key_sha256": sha(f"item-{i}".encode()),
                "normalized_path": name,
                "normalized_sha256": sha(data),
                "source_path": f"items/{i:06}.source",
                "source_sha256": sha(data),
            })
        self.write_receipt()

    def write_receipt(self, role="train", items=None):
        receipt = {
            "schema_version": manifest.TRAIN_RECEIPT_SCHEMA,
            "role": role,
            "data_integrity_label": "UNCLEAN / owner-accepted residual risk",
            "tokenizer_sha256": "b" * 64,
            "items": self.items if items is None else items,
        }
        self.receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        self.receipt_sha = sha(self.receipt_path.read_bytes())

    def build(self, budget=20):
        return manifest.build_manifest(self.root, self.receipt_path,
                                       self.receipt_sha, budget,
                                       "unit-test-seed")

    def test_deterministic_train_only_selection_and_byte_accounting(self):
        first = self.build()
        second = self.build()
        self.assertEqual(first, second)
        self.assertEqual(first["data_role"], "train")
        self.assertEqual(first["label"], "UNCLEAN")
        self.assertGreaterEqual(first["selected_unique_utf8_bytes"], 20)
        self.assertEqual(first["selected_unique_utf8_bytes"],
                         sum(row["utf8_bytes"] for row in first["selected_documents"]))
        self.assertTrue(all(row["normalized_path"].endswith(".normalized")
                            for row in first["selected_documents"]))

    def test_rejects_non_train_role(self):
        self.write_receipt(role="selection")
        with self.assertRaisesRegex(ValueError, "only the train role"):
            self.build()

    def test_rejects_wrong_receipt_hash(self):
        with self.assertRaisesRegex(ValueError, "receipt hash"):
            manifest.build_manifest(self.root, self.receipt_path, "c" * 64,
                                    20, "unit-test-seed")

    def test_rejects_path_escape_and_source_path(self):
        bad = list(self.items)
        bad[0] = dict(bad[0], normalized_path="../lockbox/items/000000.normalized")
        self.write_receipt(items=bad)
        with self.assertRaisesRegex(ValueError, "unexpected normalized path"):
            self.build()

    def test_rejects_changed_selected_file(self):
        first = min(self.items, key=lambda item: hashlib.sha256(
            f"unit-test-seed\0{item['item_key_sha256']}".encode("utf-8")).hexdigest())
        (self.root / first["normalized_path"]).write_text("mutated", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash differs from its receipt"):
            self.build(budget=1)

    def test_manifest_write_is_create_only(self):
        value = self.build()
        out = Path(self.temp.name) / "manifest.json"
        digest = manifest.write_manifest(out, value)
        self.assertEqual(digest, sha(out.read_bytes()))
        with self.assertRaises(FileExistsError):
            manifest.write_manifest(out, value)

    def test_bundle_contains_only_pinned_normalized_train_items(self):
        value = self.build()
        manifest_path = Path(self.temp.name) / "manifest.json"
        bundle_path = Path(self.temp.name) / "bundle.zip"
        manifest.write_manifest(manifest_path, value)
        bundle_sha = manifest.write_train_bundle(manifest_path, bundle_path)
        self.assertEqual(bundle_sha, sha(bundle_path.read_bytes()))
        with zipfile.ZipFile(bundle_path) as archive:
            names = archive.namelist()
            self.assertIn("train_manifest.json", names)
            self.assertEqual(len(names) - 1, value["selected_document_count"])
            self.assertTrue(all(name.startswith("train/items/") and name.endswith(".normalized")
                                for name in names if name != "train_manifest.json"))


if __name__ == "__main__":
    unittest.main()
