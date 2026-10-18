"""Scale and compatibility checks for the v2 document sampler."""
import hashlib
import json
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
from experiments.t64_quality.document_corpus_view_v1 import METADATA_DTYPE, build_document_view
from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler


def write_binary_index(root: Path, split: str, family: str, starts, lengths,
                       eligible_counts=None, hashes=None):
    stem = root / f"{split}_{family}.doc_spans"
    start_map = np.lib.format.open_memmap(str(stem) + ".start.npy", mode="w+",
                                         dtype=np.int64, shape=np.shape(starts))
    length_map = np.lib.format.open_memmap(str(stem) + ".length.npy", mode="w+",
                                          dtype=np.int64, shape=np.shape(lengths))
    start_map[:] = starts
    length_map[:] = lengths
    if eligible_counts is not None:
        cum_map = np.lib.format.open_memmap(str(stem) + ".cumulative_starts.npy", mode="w+",
                                            dtype=np.int64, shape=np.shape(eligible_counts))
        cum_map[:] = np.cumsum(eligible_counts, dtype=np.int64)
        del cum_map
    if hashes is not None:
        Path(str(stem) + ".sha256.bin").write_bytes(b"".join(hashes))
    del start_map, length_map


def make_masked_fixture(root: Path):
    docs = [
        ([10, 11, 12, 13, 14, 15, 16, 17, 18, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
        ([21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
    ]
    tokens = np.asarray([x for row, _ in docs for x in row], dtype=np.uint16)
    masks = np.asarray([x for _, row in docs for x in row], dtype=np.uint8)
    tokens.tofile(root / "train_dialogue.bin")
    masks.tofile(root / "train_dialogue.assistant_mask.bin")
    starts, lengths, counts, hashes = [], [], [], []
    rows = []
    cursor = 0
    for i, (ids, flags) in enumerate(docs):
        starts.append(cursor)
        lengths.append(len(ids))
        counts.append(sum(flags))
        digest = hashlib.sha256(f"legacy-doc-{i}".encode()).digest()
        hashes.append(digest)
        rows.append({"start": cursor, "end": cursor + len(ids), "sha256": digest.hex(),
                     "assistant_target_tokens": sum(flags)})
        cursor += len(ids)
    (root / "train_dialogue.doc_spans.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return starts, lengths, counts, hashes


def make_pretrain_fixture(root: Path, n_docs: int = 4):
    doc_len = 10
    starts = np.arange(n_docs, dtype=np.int64) * doc_len
    lengths = np.full(n_docs, doc_len, dtype=np.int64)
    tokens = np.concatenate([
        np.arange(100 + i * 20, 100 + i * 20 + doc_len, dtype=np.uint16)
        for i in range(n_docs)
    ])
    tokens.tofile(root / "train_general.bin")
    (root / "build_manifest.json").write_text(
        json.dumps({"schema": "fixture", "pretrain_only": True}), encoding="utf8")
    hashes = [hashlib.sha256(f"pretrain-doc-{i}".encode()).digest() for i in range(n_docs)]
    write_binary_index(root, "train", "general", starts, lengths,
                       np.maximum(lengths - 1, 0), hashes)
    return hashes


def make_view_fixture(root: Path):
    def file_record(path: Path):
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size}

    n_docs, doc_len = 12, 10
    tokens = np.concatenate([
        np.arange(100 + i * 20, 100 + i * 20 + doc_len, dtype=np.uint16)
        for i in range(n_docs)
    ])
    groups = [1, 2, 3, 4]
    group_path = root / "groups.tsv"
    group_path.write_text("source_group_id\tgroup_string\n" +
                          "".join(f"{i}\tgroup-{i}.example\n" for i in groups), encoding="utf8")
    file_hashes = {"groups.tsv": file_record(group_path)}
    doc_hashes = []
    rows = np.zeros(n_docs, dtype=METADATA_DTYPE)
    for i in range(n_docs):
        source_id = i % 2
        rows[i] = (source_id, 100 + source_id, groups[i % len(groups)], 0.9,
                   2 if source_id == 1 and i == 1 else 3, 1, 0, doc_len, 0,
                   np.nan, np.nan)
        doc_hashes.append(hashlib.sha256(f"view-doc-{i}".encode()).digest())
    rows[2]["holdout_flag"] = 0b100  # persona marker
    rows[4]["holdout_flag"] = 0b010  # mandatory locked-eval exclusion
    rows[6]["holdout_flag"] = 0b001  # validation only
    token_path = root / "general.bin"
    tokens.tofile(token_path)
    file_hashes[token_path.name] = file_record(token_path)
    stem = root / "general.doc_spans"
    starts = np.lib.format.open_memmap(str(stem) + ".start.npy", mode="w+",
                                       dtype="<i8", shape=(n_docs,))
    lengths = np.lib.format.open_memmap(str(stem) + ".length.npy", mode="w+",
                                        dtype="<i8", shape=(n_docs,))
    cumulative = np.lib.format.open_memmap(str(stem) + ".cumulative_starts.npy", mode="w+",
                                          dtype="<i8", shape=(n_docs,))
    metadata = np.lib.format.open_memmap(str(stem) + ".metadata.npy", mode="w+",
                                         dtype=METADATA_DTYPE, shape=(n_docs,))
    starts[:] = np.arange(n_docs, dtype=np.int64) * doc_len
    lengths[:] = doc_len
    cumulative[:] = np.arange(1, n_docs + 1, dtype=np.int64) * (doc_len - 1)
    metadata[:] = rows
    del starts, lengths, cumulative, metadata
    sha_path = Path(str(stem) + ".sha256.bin")
    sha_path.write_bytes(b"".join(doc_hashes))
    for suffix in ("start.npy", "length.npy", "cumulative_starts.npy", "metadata.npy", "sha256.bin"):
        path = Path(str(stem) + "." + suffix)
        file_hashes[path.name] = file_record(path)
    locked_sha_values = sorted({doc_hashes[4].hex()})
    locked_hits_path = root / "locked_eval_hits.json"
    locked_hits_path.write_text(json.dumps({"doc_ordinals": [4], "doc_sha256": locked_sha_values},
                                           sort_keys=True), encoding="utf8")
    file_hashes[locked_hits_path.name] = file_record(locked_hits_path)
    manifest = {
        "schema": "t64-document-superset-root-v1",
        "pretrain_only": True,
        "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": "3" * 64},
        "document_index": {"schema": "t64-document-binary-index-v1"},
        "files": file_hashes,
        "registries": {
            "sources": [
                {"source_id": 0, "name": "source_zero", "license": "CC-BY-4.0", "revision": "r0"},
                {"source_id": 1, "name": "source_one", "license": "CC0-1.0", "revision": "r1"},
            ],
            "shards": [
                {"shard_id": 100, "source_id": 0, "filename": "s0.parquet", "lfs_sha256": "a" * 64},
                {"shard_id": 101, "source_id": 1, "filename": "s1.parquet", "lfs_sha256": "b" * 64},
            ],
            "policy_screens": [
                {"policy_screen_version": 1, "rule_module_sha256": "1" * 64,
                 "marker_list_sha256": "2" * 64},
            ],
            "source_groups": {"path": "groups.tsv", "sha256": file_hashes["groups.tsv"]["sha256"]},
        },
        "locked_eval": {
            "schema": "t64-locked-eval-scan-v1",
            "exclusion_set_sha256": hashlib.sha256("\n".join(locked_sha_values).encode()).hexdigest(),
            "split_hit_counts": {"train": 1, "val": 0},
            "total_hit_count": 1,
            "hits_file": "locked_eval_hits.json",
        },
    }
    (root / "build_manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf8")
    return doc_hashes


class DocumentMaskedSamplerScaleTests(unittest.TestCase):
    def test_binary_index_batches_match_existing_json_fixture_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            starts, lengths, counts, hashes = make_masked_fixture(root)
            legacy = DocumentMaskedSamplerV2(root, "train", 8, {"dialogue": 1.0}, seed=431)
            sample_counts = [length - 1 if count else 0 for length, count in zip(lengths, counts)]
            write_binary_index(root, "train", "dialogue", starts, lengths, sample_counts, hashes)
            indexed = DocumentMaskedSamplerV2(root, "train", 8, {"dialogue": 1.0}, seed=431)
            self.assertTrue(indexed.binary_index["dialogue"])
            for _ in range(24):
                old_batch = legacy.batch(13, torch.device("cpu"))
                new_batch = indexed.batch(13, torch.device("cpu"))
                for old, new in zip(old_batch, new_batch):
                    if torch.is_tensor(old):
                        self.assertEqual(old.numpy().tobytes(), new.numpy().tobytes())
                    else:
                        self.assertEqual(old, new)

    def test_pretrain_only_without_mask_supervises_every_in_document_token(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_pretrain_fixture(root)
            sampler = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, seed=17)
            self.assertIsNone(sampler.mask["general"])
            x, y, _left, valid = sampler.batch(128, torch.device("cpu"))
            self.assertGreater(valid, 0)
            self.assertEqual(valid, int(torch.count_nonzero(y != -100)))
            self.assertTrue(torch.all(y[y != -100] >= 100))
            self.assertTrue(torch.all(y[y != -100] < 180))

    def test_missing_mask_requires_explicit_pretrain_only_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_pretrain_fixture(root)
            (root / "build_manifest.json").write_text(json.dumps({"pretrain_only": False}))
            with self.assertRaisesRegex(ValueError, "without pretrain_only manifest"):
                DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0})

    def test_binary_index_ddp_rank_sharding_is_disjoint_and_repeatable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_pretrain_fixture(root, n_docs=12)
            rank0 = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, seed=991)
            rank1 = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, seed=991)
            rank1_replay = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, seed=991)
            x0 = rank0.batch(32, torch.device("cpu"), rank=0, world_size=2)[0]
            x1 = rank1.batch(32, torch.device("cpu"), rank=1, world_size=2)[0]
            x1_again = rank1_replay.batch(32, torch.device("cpu"), rank=1, world_size=2)[0]
            self.assertFalse(set(x0[:, 0].tolist()) & set(x1[:, 0].tolist()))
            self.assertEqual(x1.numpy().tobytes(), x1_again.numpy().tobytes())

    def test_locked_eval_exclusion_uses_binary_sha_index_without_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hashes = make_pretrain_fixture(root, n_docs=4)
            exclusions = {
                "train": {"general": {hashes[1].hex()}},
                "val": {"general": set()},
            }
            sampler, stats = build_eval_disjoint_sampler(
                root, "train", 8, {"general": 1.0}, 0, 8192, 55, exclusions)
            self.assertEqual(stats["general"]["documents_excluded"], 1)
            self.assertEqual(stats["general"]["eligible_start_positions_removed"], 9)
            for _ in range(12):
                x, y, _left, _valid = sampler.batch(64, torch.device("cpu"))
                doc_ids = (x[:, 0] - 100) // 20
                self.assertFalse(torch.any(doc_ids == 1))
                self.assertGreater(int(torch.count_nonzero(y != -100)), 0)

    def test_one_million_document_index_stays_mapped_and_bounded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n_docs, doc_len = 1_000_000, 10
            token_count = n_docs * doc_len
            with (root / "train_general.bin").open("wb") as token_file:
                token_file.truncate(token_count * 2)
            (root / "build_manifest.json").write_text(
                json.dumps({"schema": "fixture", "pretrain_only": True}), encoding="utf8")
            stem = root / "train_general.doc_spans"
            starts = np.lib.format.open_memmap(str(stem) + ".start.npy", mode="w+",
                                               dtype=np.int64, shape=(n_docs,))
            lengths = np.lib.format.open_memmap(str(stem) + ".length.npy", mode="w+",
                                                dtype=np.int64, shape=(n_docs,))
            cumulative = np.lib.format.open_memmap(str(stem) + ".cumulative_starts.npy", mode="w+",
                                                   dtype=np.int64, shape=(n_docs,))
            chunk = 100_000
            for first in range(0, n_docs, chunk):
                end = min(n_docs, first + chunk)
                starts[first:end] = np.arange(first, end, dtype=np.int64) * doc_len
                lengths[first:end] = doc_len
                cumulative[first:end] = np.arange(first + 1, end + 1, dtype=np.int64) * (doc_len - 1)
            del starts, lengths, cumulative
            tracemalloc.start()
            sampler = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, seed=4)
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.assertLess(peak, 64 * 1024 * 1024)
            spans = sampler.docs["general"]
            self.assertNotIsInstance(spans, list)
            self.assertIsInstance(spans.starts, np.memmap)
            self.assertIsInstance(spans.lengths, np.memmap)
            self.assertIsInstance(sampler.cumulative_starts["general"], np.memmap)
            self.assertEqual(len(spans), n_docs)
            self.assertEqual(sampler.total_starts["general"], n_docs * (doc_len - 1))

    def test_view_is_deterministic_applies_metadata_filters_and_sampler_uses_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            hashes = make_view_fixture(root)
            spec = {
                "schema": "t64-document-view-spec-v1",
                "split": "train",
                "sources": [
                    {"source_id": 0, "weight": 1, "min_policy_screen_version": 1},
                    {"source_id": 1, "weight": 2, "min_policy_screen_version": 1},
                ],
                "quality_thresholds": {"1": {"min_int": 3}},
                "token_budget": 50,
                "seed": 1996,
                "persona_marker": "exclude",
                "exclusions": {"source_group_ids": [4],
                               "document_sha256": [hashes[9].hex()]},
            }
            output = Path(td) / "view"
            first = build_document_view(root, "train", "general", spec, output, chunk_rows=3)
            index1 = first["index"].read_bytes()
            receipt1 = first["receipt"].read_bytes()
            second = build_document_view(root, "train", "general", spec, output, chunk_rows=4)
            self.assertEqual(index1, second["index"].read_bytes())
            self.assertEqual(receipt1, second["receipt"].read_bytes())
            ordinals = np.load(second["index"], mmap_mode="r", allow_pickle=False)
            self.assertEqual(ordinals.tolist(), [0, 5, 8, 10])
            self.assertEqual(second["selected_token_count"], 40)
            sampler = DocumentMaskedSamplerV2(
                root, "train", 8, {"general": 1.0}, seed=75,
                view_indices={"general": second["index"]})
            _locked_sampler, locked_stats = build_eval_disjoint_sampler(
                root, "train", 8, {"general": 1.0}, 0, 8192, 75,
                {"train": {"general": {hashes[4].hex()}}, "val": {"general": set()}},
                view_indices={"general": second["index"]})
            self.assertEqual(locked_stats["general"]["documents_excluded"], 1)
            allowed = set(ordinals.tolist())
            for _ in range(10):
                x, y, _left, _valid = sampler.batch(32, torch.device("cpu"))
                sampled_doc_ids = ((x[:, 0] - 100) // 20).tolist()
                self.assertTrue(set(sampled_doc_ids) <= allowed)
                self.assertGreater(int(torch.count_nonzero(y != -100)), 0)
            rank0 = DocumentMaskedSamplerV2(
                root, "train", 8, {"general": 1.0}, seed=83,
                view_indices={"general": second["index"]})
            rank1 = DocumentMaskedSamplerV2(
                root, "train", 8, {"general": 1.0}, seed=83,
                view_indices={"general": second["index"]})
            rank1_replay = DocumentMaskedSamplerV2(
                root, "train", 8, {"general": 1.0}, seed=83,
                view_indices={"general": second["index"]})
            x0 = rank0.batch(32, torch.device("cpu"), rank=0, world_size=2)[0]
            x1 = rank1.batch(32, torch.device("cpu"), rank=1, world_size=2)[0]
            x1_again = rank1_replay.batch(32, torch.device("cpu"), rank=1, world_size=2)[0]
            self.assertFalse(set(x0[:, 0].tolist()) & set(x1[:, 0].tolist()))
            self.assertEqual(x1.numpy().tobytes(), x1_again.numpy().tobytes())

    def test_val_view_selects_only_val_bit_and_still_excludes_locked_eval(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            hashes = make_view_fixture(root)
            spec = {
                "schema": "t64-document-view-spec-v1", "split": "val",
                "sources": [{"source_id": 0, "weight": 1, "min_policy_screen_version": 1},
                            {"source_id": 1, "weight": 1, "min_policy_screen_version": 1}],
                "quality_thresholds": {}, "token_budget": 100, "seed": 9,
                "persona_marker": "include", "exclusions": {},
            }
            result = build_document_view(root, "val", "general", spec, Path(td) / "view")
            ordinals = np.load(result["index"], mmap_mode="r", allow_pickle=False)
            self.assertEqual(ordinals.tolist(), [6])

    def test_view_requires_scanner_contract_and_checks_per_split_counts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            hashes = make_view_fixture(root)
            spec = {
                "schema": "t64-document-view-spec-v1", "split": "train",
                "sources": [{"source_id": 0, "weight": 1, "min_policy_screen_version": 1},
                            {"source_id": 1, "weight": 1, "min_policy_screen_version": 1}],
                "quality_thresholds": {}, "token_budget": 100, "seed": 9,
                "persona_marker": "exclude", "exclusions": {},
            }
            manifest_path = root / "build_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf8"))
            del manifest["locked_eval"]
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "missing the locked-eval scan contract"):
                build_document_view(root, "train", "general", spec, Path(td) / "view-missing")

            manifest["locked_eval"] = {
                "schema": "t64-locked-eval-scan-v1",
                "exclusion_set_sha256": hashlib.sha256("\n".join(sorted({hashes[4].hex()})).encode()).hexdigest(),
                "split_hit_counts": {"train": 0, "val": 1},
                "total_hit_count": 1,
                "hits_file": "locked_eval_hits.json",
            }
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "manifest counts disagree with metadata"):
                build_document_view(root, "train", "general", spec, Path(td) / "view-mismatch")

    def test_view_locked_eval_uses_mandatory_bit_when_sha_sidecar_is_absent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            hashes = make_view_fixture(root)
            sha_path = root / "general.doc_spans.sha256.bin"
            sha_path.unlink()
            manifest_path = root / "build_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf8"))
            del manifest["files"][sha_path.name]
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf8")
            spec = {
                "schema": "t64-document-view-spec-v1", "split": "train",
                "sources": [{"source_id": 0, "weight": 1, "min_policy_screen_version": 1},
                            {"source_id": 1, "weight": 1, "min_policy_screen_version": 1}],
                "quality_thresholds": {}, "token_budget": 100, "seed": 9,
                "persona_marker": "include", "exclusions": {},
            }
            result = build_document_view(root, "train", "general", spec, Path(td) / "view")
            exclusions = {"train": {"general": {hashes[4].hex()}},
                          "val": {"general": set()}}
            sampler, stats = build_eval_disjoint_sampler(
                root, "train", 8, {"general": 1.0}, 0, 8192, 91, exclusions,
                view_indices={"general": result["index"]})
            self.assertEqual(stats["general"]["documents_excluded"], 1)
            self.assertEqual(stats["general"]["eligible_start_positions_removed"], 0)
            self.assertEqual(stats["general"]["exclusion_source"],
                             "mandatory holdout_flag bit1 in binary view")
            self.assertEqual(sampler.trainable_docs["general"], 10)


if __name__ == "__main__":
    unittest.main()
