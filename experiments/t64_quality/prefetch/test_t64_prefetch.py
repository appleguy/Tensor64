from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.t64_quality.prefetch import n_drive_probe, t64_prefetch
from experiments.t64_quality.prefetch.prefetch_common import (
    build_sampler, iter_doc_reads, touch_window,
)


SCRATCH_ROOT = Path(os.environ.get(
    "T64_PREFETCH_TEST_TMP",
    "/Volumes/NVM/AI Agent Runtime/tmp/t64-data/prefetch-tests",
))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class PrefetchTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(dir=SCRATCH_ROOT)
        self.base = Path(self._temporary.name)
        self.root = self.base / "root"
        self.view = self.base / "view"
        self.root.mkdir()
        self.view.mkdir()
        self._make_synthetic_root()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _make_synthetic_root(self) -> None:
        lengths = np.asarray([32, 25, 41, 19, 34], dtype=np.int64)
        starts = np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(lengths[:-1])))
        tokens = np.concatenate([
            (np.arange(int(length), dtype=np.uint16) + 100 * index).astype(np.uint16)
            for index, length in enumerate(lengths)
        ])
        tokens.tofile(self.root / "general.bin")
        np.save(self.root / "general.doc_spans.start.npy", starts)
        np.save(self.root / "general.doc_spans.length.npy", lengths)
        np.save(self.root / "general.doc_spans.cumulative_starts.npy",
                np.cumsum(lengths - 1, dtype=np.int64))
        metadata = np.zeros(len(lengths), dtype=[("holdout_flag", np.uint8)])
        np.save(self.root / "general.doc_spans.metadata.npy", metadata)
        manifest = self.root / "build_manifest.json"
        manifest.write_text(json.dumps({"pretrain_only": True}, sort_keys=True), encoding="utf-8")

        ordinals = np.asarray([0, 2, 4], dtype=np.int64)
        cumulative = np.cumsum(lengths[ordinals] - 1, dtype=np.int64)
        index_path = self.view / "train_general.view_doc_ordinals.npy"
        cumulative_path = self.view / "train_general.view_cumulative_starts.npy"
        receipt_path = self.view / "train_general.view_receipt.json"
        np.save(index_path, ordinals)
        np.save(cumulative_path, cumulative)
        receipt = {
            "schema": "t64-document-view-receipt-v1",
            "algorithm": "splitmix64-pps-token-budget-v1",
            "split": "train",
            "family": "general",
            "root_manifest_sha256": _sha256(manifest),
            "index_path": index_path.name,
            "index_sha256": _sha256(index_path),
            "cumulative_starts_path": cumulative_path.name,
            "cumulative_starts_sha256": _sha256(cumulative_path),
            "index_count": len(ordinals),
            "document_count": len(ordinals),
            "index_dtype": "little-endian int64 global document ordinal",
            "spec_sha256": "0" * 64,
            "selected_sample_start_count": int(cumulative[-1]),
            "selected_token_count": int(np.sum(lengths[ordinals], dtype=np.uint64)),
            "persona_marker": "none",
        }
        receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        self.ordinals = set(ordinals.tolist())

    def test_sampler_replay_is_repeatable_and_view_restricted(self) -> None:
        sampler = build_sampler(self.root, self.view / "train_general.view_doc_ordinals.npy")
        first = list(iter_doc_reads(sampler, 100, seed=29, seq_len=16, batch_size=4))
        second = list(iter_doc_reads(sampler, 100, seed=29, seq_len=16, batch_size=4))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 100)
        self.assertTrue(all(item.doc_ordinal in self.ordinals for item in first))
        self.assertTrue(all(item.byte_start == item.token_start * 2 for item in first))
        self.assertTrue(all(item.byte_length == (item.token_stop - item.token_start) * 2
                            for item in first))

    def test_probe_reads_sequential_random_and_sampler_paths(self) -> None:
        # Use a separate 8 MiB probe file so the tiny sampler fixture remains valid.
        probe_file = self.base / "probe.bin"
        probe_file.write_bytes(bytes((index % 251 for index in range(8 << 20))))
        file_result = n_drive_probe._probe_file(
            "probe", str(probe_file), sequential_mib=8,
            thread_counts=[1], operations=8, seed=3,
        )
        self.assertEqual(file_result["sequential"][0]["bytes"], 8 << 20)
        self.assertEqual(set(file_result["random"]), {"2.6KiB", "64KiB", "1MiB"})
        self.assertEqual(file_result["random"]["1MiB"]["operations"], 8)

        sampler = build_sampler(self.root, self.view / "train_general.view_doc_ordinals.npy")
        replay = n_drive_probe._probe_replay(
            "fixture", self.root, self.view / "train_general.view_doc_ordinals.npy",
            reads=50, seed=11, seq_len=16, batch_size=2, start_read=0,
        )
        self.assertEqual(replay["documents"], 50)
        self.assertGreater(replay["tokens_per_second"], 0)
        direct = list(iter_doc_reads(sampler, 50, seed=11, seq_len=16, batch_size=2))
        self.assertEqual(replay["payload_bytes"], sum(item.byte_length for item in direct))

    def test_warm_reads_general_and_numpy_indexes(self) -> None:
        expected_files = [self.root / "general.bin"]
        expected_files += sorted(self.root.glob("*.npy"))
        expected_files += sorted(self.view.glob("*.npy"))
        result = t64_prefetch.warm_files(self.root, self.view)
        self.assertEqual(result["bytes"], sum(path.stat().st_size for path in expected_files))
        self.assertGreaterEqual(result["seconds"], 0)

    def test_stage_resumes_and_verifies_checksum(self) -> None:
        cache = self.base / "cache"
        source = self.root / "general.bin"
        target = cache / "general.bin"
        target.parent.mkdir(parents=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(source.read_bytes()[:7])
        result = t64_prefetch.stage_files(self.root, cache, ["general.bin"], 10_000)
        self.assertTrue(result["files"][0]["resumed"])
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(_sha256(target), result["files"][0]["sha256"])
        repeated = t64_prefetch.stage_files(self.root, cache, ["general.bin"], 10_000)
        self.assertTrue(repeated["files"][0]["skipped"])

    def test_read_ahead_touches_requested_deterministic_windows(self) -> None:
        index_path = self.view / "train_general.view_doc_ordinals.npy"
        sampler = build_sampler(self.root, index_path, seed=5, seq_len=12)
        selected = list(iter_doc_reads(
            sampler, 12, seed=5, seq_len=12, start=6, batch_size=2,
        ))
        expected_checksum = sum(touch_window(sampler.tokens["general"], item)
                                for item in selected) & 0xFFFFFFFFFFFFFFFF
        result = t64_prefetch.readahead(
            self.root, index_path, seed=5, start_step=3, steps=6,
            batch_size=2, seq_len=12, lookahead_docs=3,
        )
        self.assertEqual(result["documents_touched"], 12)
        self.assertEqual(result["bytes_touched"], sum(item.byte_length for item in selected))
        self.assertEqual(result["token_checksum"], expected_checksum)


if __name__ == "__main__":
    unittest.main()
