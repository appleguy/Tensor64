"""CPU integration coverage for a view-backed G1 general family plus L255 exclusions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality.document_corpus_view_v1 import METADATA_DTYPE
from experiments.t64_quality.train_t64cs import (
    LOCKED_EVAL_FIXTURE_SHA256, checkpoint_due, sampler_exclusions_for_general_root,
    validate_general_view_options,
)
from experiments.t64_quality.v2_training_adapter import V2TrainerSamplerAdapter, sha256, verify_superset_root


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_masked_family(root: Path, split: str, family: str):
    banned = None
    for doc in range(4):
        start = doc * 12
        values = np.full(12, 10 + doc * 10, dtype=np.uint16)
        with (root / f"{split}_{family}.bin").open("ab") as stream:
            stream.write(values.tobytes())
        with (root / f"{split}_{family}.assistant_mask.bin").open("ab") as stream:
            stream.write(np.ones(12, dtype=np.uint8).tobytes())
        digest = hashlib.sha256(f"{split}:{family}:{doc}".encode()).hexdigest()
        row = {"sha256": digest, "start": start, "end": start + 12, "assistant_target_tokens": 12}
        with (root / f"{split}_{family}.doc_spans.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if doc == 1:
            banned = digest
    return banned


def _write_view_root(root: Path, tokenizer_json: Path):
    root.mkdir()
    tokens = np.concatenate([np.full(12, 40 + i * 10, dtype=np.uint16) for i in range(4)])
    tokens.tofile(root / "general.bin")
    starts = np.asarray([0, 12, 24, 36], dtype="<i8")
    lengths = np.asarray([12, 12, 12, 12], dtype="<i8")
    cumulative = np.asarray([11, 22, 33, 44], dtype="<i8")
    np.save(root / "general.doc_spans.start.npy", starts, allow_pickle=False)
    np.save(root / "general.doc_spans.length.npy", lengths, allow_pickle=False)
    np.save(root / "general.doc_spans.cumulative_starts.npy", cumulative, allow_pickle=False)
    metadata = np.zeros(4, dtype=METADATA_DTYPE)
    metadata["holdout_flag"] = np.asarray([0b000, 0b010, 0b001, 0b011], dtype=np.uint8)
    np.save(root / "general.doc_spans.metadata.npy", metadata, allow_pickle=False)
    doc_hashes = [hashlib.sha256(f"g1-doc-{i}".encode()).digest() for i in range(4)]
    np.asarray(doc_hashes, dtype="V32").tofile(root / "general.doc_spans.sha256.bin")
    hits = {"doc_ordinals": [1, 3], "doc_sha256": sorted(value.hex() for value in (doc_hashes[1], doc_hashes[3]))}
    (root / "locked_eval_hits.json").write_text(json.dumps(hits), encoding="utf-8")
    exclusion_sha = hashlib.sha256("\n".join(hits["doc_sha256"]).encode()).hexdigest()
    files = {}
    for path in sorted(root.iterdir()):
        files[path.name] = {"bytes": path.stat().st_size, "sha256": _sha(path)}
    manifest = {
        "schema": "t64-document-superset-root-v1",
        "pretrain_only": True,
        "tokenizer": {"sha256": _sha(tokenizer_json)},
        "files": files,
        "locked_eval": {
            "schema": "t64-locked-eval-scan-v1",
            "eval_fixture_sha256": LOCKED_EVAL_FIXTURE_SHA256,
            "hits_file": "locked_eval_hits.json",
            "split_hit_counts": {"train": 1, "val": 1},
            "total_hit_count": 2,
            "exclusion_set_sha256": exclusion_sha,
        },
    }
    manifest_path = root / "build_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_sha = _sha(manifest_path)
    views = {}
    for split, ordinal, token_value in (("train", 0, 40), ("val", 2, 60)):
        view_dir = root.parent / f"{split}_view"
        view_dir.mkdir()
        stem = f"{split}_general.view"
        index_path = view_dir / f"{stem}_doc_ordinals.npy"
        cumulative_path = view_dir / f"{stem}_cumulative_starts.npy"
        np.save(index_path, np.asarray([ordinal], dtype="<i8"), allow_pickle=False)
        np.save(cumulative_path, np.asarray([11], dtype="<i8"), allow_pickle=False)
        receipt = {
            "schema": "t64-document-view-receipt-v1",
            "algorithm": "splitmix64-pps-token-budget-v1",
            "split": split,
            "family": "general",
            "root_manifest_sha256": manifest_sha,
            "index_path": index_path.name,
            "index_sha256": _sha(index_path),
            "cumulative_starts_path": cumulative_path.name,
            "cumulative_starts_sha256": _sha(cumulative_path),
            "index_count": 1,
            "document_count": 1,
            "index_dtype": "little-endian int64 global document ordinal",
            "spec_sha256": "a" * 64,
            "selected_sample_start_count": 11,
            "selected_token_count": 12,
            "locked_eval_hit_count": 1,
            "persona_marker": "include",
        }
        receipt_path = view_dir / f"{stem}_receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        views[split] = index_path
    self_test = verify_superset_root(root, tokenizer_json)
    assert self_test == manifest_sha
    return views


class GeneralSupersetViewTests(unittest.TestCase):
    def test_train_and_val_views_coexist_with_existing_locked_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            tokenizer = Path(__file__).with_name("tokenizer.json")
            v2 = td / "v2"
            v2.mkdir()
            excluded = {split: _write_masked_family(v2, split, "reasoning") for split in ("train", "val")}
            superset = td / "g1_root_20261018"
            views = _write_view_root(superset, tokenizer)
            audit_exclusions = {
                "train": {"general": {"v2-general-doc-sha"}, "reasoning": {excluded["train"]}},
                "val": {"general": {"v2-general-val-doc-sha"}, "reasoning": {excluded["val"]}},
            }
            exclusions = sampler_exclusions_for_general_root(audit_exclusions, superset)
            self.assertEqual(exclusions["train"]["general"], set())
            self.assertEqual(exclusions["val"]["general"], set())
            self.assertEqual(exclusions["train"]["reasoning"], {excluded["train"]})
            self.assertEqual(exclusions["val"]["reasoning"], {excluded["val"]})
            self.assertEqual(audit_exclusions["train"]["general"], {"v2-general-doc-sha"})
            adapter = V2TrainerSamplerAdapter(
                v2, 8, {"general": 0.5, "reasoning": 0.5}, 0, 128, 7,
                exclusions=exclusions,
                family_roots={"general": superset},
                view_indices_train={"general": views["train"]},
                view_indices_val={"general": views["val"]},
            )
            self.assertEqual(adapter.exclusion_stats["train"]["general"]["documents_excluded"], 1)
            self.assertEqual(adapter.exclusion_stats["train"]["reasoning"]["documents_excluded"], 1)
            train_general = adapter.train.docs["general"].ordinals
            np.testing.assert_array_equal(train_general, np.asarray([0], dtype=np.int64))
            val_batches = list(adapter.val_batches("general", 4, 4, torch.device("cpu")))
            self.assertTrue(val_batches)
            val_tokens = val_batches[0][0]
            # A view-selected document may be shorter than seq_len after a random
            # start, so the sampler right-pads with EOS. Every non-padding token
            # must still come from the val-only document at ordinal 2.
            self.assertTrue(torch.all((val_tokens == 60) | (val_tokens == 0)))
            self.assertTrue(torch.all(torch.any(val_tokens == 60, dim=1)))
            list(adapter.val_batches("reasoning", 4, 4, torch.device("cpu")))
            self.assertEqual(adapter.exclusion_stats["val"]["general"]["documents_excluded"], 1)
            self.assertEqual(adapter.exclusion_stats["val"]["reasoning"]["documents_excluded"], 1)

    def test_general_view_requires_v2_audit_fixture_sha(self):
        with tempfile.TemporaryDirectory() as temp:
            td = Path(temp)
            tokenizer = Path(__file__).with_name("tokenizer.json")
            superset = td / "g1_root_20261018"
            _write_view_root(superset, tokenizer)
            self.assertEqual(verify_superset_root(
                superset, tokenizer, expected_locked_eval_fixture_sha256=LOCKED_EVAL_FIXTURE_SHA256),
                _sha(superset / "build_manifest.json"))

            manifest_path = superset / "build_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["locked_eval"]["eval_fixture_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fixture SHA mismatch"):
                verify_superset_root(
                    superset, tokenizer,
                    expected_locked_eval_fixture_sha256=LOCKED_EVAL_FIXTURE_SHA256)

    def test_general_v2_sha_exclusions_are_unchanged_without_general_root(self):
        exclusions = {"train": {"general": {"v2-general-doc-sha"}, "facts": {"fact-sha"}}}
        self.assertIs(sampler_exclusions_for_general_root(exclusions, None), exclusions)
        configured = sampler_exclusions_for_general_root(exclusions, Path("g1"))
        self.assertEqual(configured["train"]["general"], set())
        self.assertEqual(configured["train"]["facts"], {"fact-sha"})

    def test_general_view_options_are_all_or_none_and_reject_policy_list(self):
        from types import SimpleNamespace
        base = {"general_root": None, "general_view_train": None, "general_view_val": None,
                "v2_corpus_root": None, "policy_exclusion_list": None}
        validate_general_view_options(SimpleNamespace(**base))
        with self.assertRaisesRegex(ValueError, "used together"):
            validate_general_view_options(SimpleNamespace(**{**base, "general_root": Path("g1")}))
        configured = {**base, "general_root": Path("g1"), "general_view_train": Path("train.npy"),
                      "general_view_val": Path("val.npy"), "v2_corpus_root": Path("v2")}
        validate_general_view_options(SimpleNamespace(**configured))
        with self.assertRaisesRegex(ValueError, "policy-exclusion-list"):
            validate_general_view_options(SimpleNamespace(**{**configured, "policy_exclusion_list": Path("policy.json")}))

    def test_extra_checkpoint_schedule(self):
        self.assertTrue(checkpoint_due(20600, 76294, 5000, (20600, 68665)))
        self.assertTrue(checkpoint_due(25000, 76294, 5000, (20600, 68665)))
        self.assertTrue(checkpoint_due(76294, 76294, 5000, (20600, 68665)))
        self.assertFalse(checkpoint_due(20601, 76294, 5000, (20600, 68665)))


if __name__ == "__main__":
    unittest.main()
