from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.t64_quality.build_q16_root_select_export_v1 as builder
import experiments.t64_quality.build_q16_tuning_split_v1 as tuning_builder
import experiments.t64_quality.stage_q16_train_dir_v1 as stager
from experiments.t64_quality.test_build_q16_root_select_export_v1 import _build, _fixture
from experiments.t64_quality import train_t64cs as trainer


ARCH = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
            n_physical_layers=1, loops=1, shared_ffn_hidden=16,
            num_experts=2, expert_ffn_hidden=8, top_k=1,
            use_moe=False, use_engram=False)


def _exports(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(builder, "_rank", lambda ordinal, _sha: ordinal.to_bytes(8, "little"))
    monkeypatch.setattr(builder, "PREFIX_BYTES", (1, 5, 10, 20))
    train = tmp_path / "train_export"
    _build(paths, train, target=1)
    return paths, train


def _tuning(paths, train, output, target=4):
    return tuning_builder.build_tuning_split(paths["root"], paths["view"], paths["candidate"],
        paths["t8"], paths["t16"], train, output, target_bytes=target,
        q16_sha256=paths["q16_sha"])


def test_tuning_split_disjoint_deterministic_target_and_create_only(tmp_path, monkeypatch):
    paths, train = _exports(tmp_path, monkeypatch)
    a, b = tmp_path / "tune_a", tmp_path / "tune_b"
    receipt = _tuning(paths, train, a)
    _tuning(paths, train, b)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    train_hashes = set((train / "selected_doc_hashes.txt").read_text().splitlines())
    tune_hashes = set((a / "tuning_doc_hashes.txt").read_text().splitlines())
    heldout = {r["doc_sha256"] for r in json.loads(paths["candidate"].read_text())["rows"]}
    assert tune_hashes.isdisjoint(train_hashes | heldout)
    assert receipt["selected_utf8_bytes"] >= receipt["target_bytes"]
    ids = np.fromfile(a / "val.bin", dtype="<u2")
    assert len(ids) == receipt["selected_tokens_including_eos"]
    assert np.count_nonzero(ids == 0) == receipt["selected_documents"]
    assert receipt["skipped"]["train_export_hit"] >= 1
    with pytest.raises(FileExistsError):
        _tuning(paths, train, a)


def test_staging_rejects_tampered_shard_and_wrong_manifest(tmp_path, monkeypatch):
    paths, train = _exports(tmp_path, monkeypatch)
    tune = tmp_path / "tune"
    _tuning(paths, train, tune)
    shard = next(train.glob("train_*.bin"))
    original = shard.read_bytes()
    shard.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="train shard"):
        stager.stage(train, tune, tmp_path / "bad_shard")
    shard.write_bytes(original)
    mp = train / "export_manifest.json"
    data = json.loads(mp.read_text())
    data["tokenizer"]["vocab_size"] = 8192
    mp.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        stager.stage(train, tune, tmp_path / "bad_manifest")


def test_staged_directory_trains_three_steps_and_reads_q16_val(tmp_path, monkeypatch):
    paths, train = _exports(tmp_path, monkeypatch)
    tune = tmp_path / "tune"
    _tuning(paths, train, tune)
    # Expand the tiny shared fixture payloads to supply valid CPU trainer windows.
    # Keep their synthetic provenance receipts self-consistent for staging checks.
    val_file = tune / "val.bin"
    val = np.fromfile(val_file, dtype="<u2")
    val = np.tile(val, 4)
    val.tofile(val_file)
    tune_receipt_path = tune / "tuning_receipt.json"
    tune_receipt = json.loads(tune_receipt_path.read_text())
    tune_receipt["output_file_sha256"]["val.bin"] = {"bytes": val_file.stat().st_size,
        "sha256": tuning_builder.builder.sha256_file(val_file)}
    tune_receipt_path.write_text(json.dumps(tune_receipt))
    train_shard = next(train.glob("train_*.bin"))
    with train_shard.open("ab") as stream:
        stream.write(np.tile(np.arange(1, 32, dtype="<u2"), 4).tobytes())
    manifest_path = train / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_file_sha256"][train_shard.name] = {"bytes": train_shard.stat().st_size,
        "sha256": builder.sha256_file(train_shard)}
    manifest_path.write_text(json.dumps(manifest))
    tune_receipt["train_export_manifest_sha256"] = builder.sha256_file(manifest_path)
    tune_receipt_path.write_text(json.dumps(tune_receipt))
    staged = tmp_path / "staged"
    stager.stage(train, tune, staged)
    assert (staged / "val.bin").is_symlink()
    sampler = trainer.MixtureSampler(staged, None, {"fineweb": 1.0, "tinystories": 0.0,
        "instruct": 0.0}, 8, 0, 3, vocab_size=16384)
    assert np.array_equal(sampler.val["fineweb"], np.fromfile(tune / "val.bin", dtype="<u2"))
    # Sampling validation batches proves the trainer's validation stream accepts Q16 IDs.
    vx, vy, _ = next(sampler.val_batches("fineweb", 1, 1, torch.device("cpu")))
    assert int(max(vx.max(), vy.max())) < 16384

    save = tmp_path / "run"
    argv = ["train_t64cs.py", "--data-dir", str(staged), "--save-dir", str(save),
            "--tokenizer", str(paths["t16"]),
            "--batch-size", "1", "--seq-len", "8", "--mix", "fineweb=1.0",
            "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "1",
            "--val-seqs", "1", "--ckpt-every", "100", "--warmup", "0",
            "--qat-start-frac", "1.0", "--seed", "7", "--arch", json.dumps(ARCH), "--steps", "3"]
    previous, old_threads = sys.argv, torch.get_num_threads()
    sys.argv = argv
    torch.set_num_threads(1)
    try:
        trainer.main()
    finally:
        torch.set_num_threads(old_threads)
        sys.argv = previous
    progress = [json.loads(line) for line in (save / "progress.jsonl").read_text().splitlines()]
    assert [row.get("step", row.get("step_idx")) for row in progress] == [1, 2, 3]
