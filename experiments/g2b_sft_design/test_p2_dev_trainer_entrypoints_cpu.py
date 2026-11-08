"""Bounded P2 replay + original DEV + stop/resume across both trainer entrypoints.

Runs a tiny model only on CPU, with explicitly SYNTHETIC chat. This test cannot
authorize production G2-B, whose source-qualified chat phases are not frozen.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments.g2b_sft_design.admitted_trainer_canary import build as build_fixture
from experiments.g2b_sft_design.p2_general_store import build as build_p2_store


P1 = Path("/Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1")
P2 = Path("/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1")
P1_SHA = "6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0"
P2_SHA = "1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d"
TOK = Path("experiments/g2b_tokenizer/p1_v1/tokenizer.json").resolve()
TOK_SHA = "21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c"
DEV_SHA = "d4110072779f5d012dc03a423f6931706f8a508fcd1f1ea36a079590f98a113c"


def test_p2_original_dev_replay_and_cross_entrypoint_resume(tmp_path):
    if not P1.is_dir() or not P2.is_dir() or not TOK.is_file():
        pytest.skip("receipt-pinned P1/P2 and tokenizer inputs unavailable")
    fixture = tmp_path / "synthetic-mixed"
    hashes = build_fixture(P1, P1_SHA, fixture)
    store = tmp_path / "bounded-p2.sqlite"
    meta = build_p2_store(P2, P2_SHA, TOK, TOK_SHA, store, limit=4)
    assert meta["bounded"] is True and meta["documents"] == 4
    assert meta["production_qualified"] is False

    arch = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                num_experts=2, expert_ffn_hidden=8, top_k=1,
                use_moe=False, use_engram=False)
    arch_file = tmp_path / "arch.json"
    arch_file.write_text(json.dumps(arch))
    common = [
        "--data-dir", str(tmp_path), "--tokenizer", str(TOK),
        "--g2b-cpu-fixture-train", str(fixture / "TRAIN.json"),
        "--g2b-cpu-fixture-train-sha", hashes["TRAIN"],
        "--g2b-cpu-fixture-dev", str(fixture / "DEV.json"),
        "--g2b-cpu-fixture-dev-sha", hashes["DEV"],
        "--g2b-cpu-fixture-tokenizer-sha", TOK_SHA,
        "--g2b-cpu-fixture-p2-store", str(store),
        "--g2b-cpu-fixture-p2-store-sha", meta["store_sha256"],
        "--g2b-cpu-fixture-p2-receipt", str(P2 / "receipt.json"),
        "--g2b-cpu-fixture-p2-receipt-sha", P2_SHA,
        "--g2b-cpu-fixture-admitted-dev-root", str(P2),
        "--g2b-cpu-fixture-admitted-receipt-sha", P2_SHA,
        "--g2b-cpu-fixture-p2-original-dev",
        "--device", "cpu", "--no-persona-eval", "--mix", "general=1",
        "--steps", "3", "--batch-size", "2", "--seq-len", "32",
        "--grad-accum", "1", "--warmup", "1", "--arch-file", str(arch_file),
        "--log-every", "1", "--val-every", "3", "--val-seqs", "2",
        "--ckpt-every", "1", "--qat-start-frac", "1", "--finite-guard", "abort",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(module, save, *additional, expect_success=True):
        process = subprocess.run(
            [sys.executable, "-m", module, *common, "--save-dir", str(save), *additional],
            text=True, capture_output=True, env=env, timeout=180,
        )
        if expect_success:
            assert process.returncode == 0, process.stdout + process.stderr
        else:
            assert process.returncode != 0, process.stdout + process.stderr
        return process.stdout + process.stderr

    quality = "experiments.t64_quality.train_t64cs"
    cloud = "experiments.cloud_probe.train_t64cs"
    full, resumed = tmp_path / "quality-full", tmp_path / "cross-entry-resume"
    run(quality, full)
    pause = tmp_path / "PAUSE"
    pause.write_text("stop after first completed optimizer update")
    run(cloud, resumed, "--pause-file", str(pause))
    assert json.loads((resumed / "PAUSED").read_text())["step"] == 1
    pause.unlink()
    run(quality, resumed, "--pause-file", str(pause))

    a = torch.load(full / "latest.pt", map_location="cpu", weights_only=False)
    b = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 3
    assert a["sampler_state"] == b["sampler_state"]
    assert "p2_general" in a["sampler_state"]
    assert any(a["sampler_state"]["p2_general"]["pool"]["exposures"])
    assert all(torch.equal(value, b["model_state_dict"][key])
               for key, value in a["model_state_dict"].items())
    assert a["g2b_cpu_fixture_update_contract"]["p2_original_dev"] is True
    rows_a = [json.loads(line) for line in (full / "progress.jsonl").read_text().splitlines()]
    rows_b = [json.loads(line) for line in (resumed / "progress.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in rows_a] == [r["loss"] for r in rows_b]
    assert rows_a[-1]["val_nll_general"] > 0
    assert "val_nll_fineweb" not in rows_a[-1]
    assert all(r["grad_norm"] > 0 for r in rows_a)

    changed = run(quality, resumed, "--lr", "0.007", expect_success=False)
    assert "fixture checkpoint update contract differs" in changed
    wrong_source = run(cloud, resumed, "--g2b-cpu-fixture-admitted-receipt-sha",
                       "0" * 64, expect_success=False)
    assert "original P2 DEV must bind" in wrong_source or "update contract differs" in wrong_source

    # Without an explicit CPU fixture, the production G2-B launch gate stays shut.
    # Use a fresh empty save directory and no synthetic source manifest options.
    naked = [sys.executable, "-m", cloud, "--data-dir", str(tmp_path),
             "--tokenizer", str(TOK), "--save-dir", str(tmp_path / "unqualified"),
             "--device", "cpu", "--no-persona-eval"]
    refusal = subprocess.run(naked, text=True, capture_output=True, env=env, timeout=40)
    assert refusal.returncode != 0
    assert "missing stable-chat admission binding; production replay, DEV and resume path is not yet wired; refusing training" in refusal.stderr
    print(json.dumps({
        "scope": "CPU_ONLY_SYNTHETIC_CHAT_UNCLEAN_NOT_PRODUCTION",
        "train_store_sha256": meta["store_sha256"],
        "dev_manifest_sha256": DEV_SHA,
        "tokenizer_sha256": TOK_SHA,
        "checks": ["P2 bounded replay", "P2 original DEV", "cloud entrypoint pause",
                   "quality entrypoint exact resume", "config mismatch refused",
                   "wrong P2 binding refused", "production G2-B guard preserved"],
        "steps": a["step"], "losses": [r["loss"] for r in rows_a],
        "dev_nll": rows_a[-1]["val_nll_general"],
        "resumed_steps_bit_identical": 2,
    }, sort_keys=True))


def test_p2_dev_rechecks_original_bytes_without_eval(tmp_path):
    """Refuse a mutated DEV byte stream before returning any validation batch."""
    if not P2.is_dir() or not TOK.is_file():
        pytest.skip("receipt-pinned P2 and tokenizer unavailable")
    import shutil
    from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
    from experiments.g2b_sft_design.templates import load_tokenizer

    copied = tmp_path / "dev-only"
    copied.mkdir()
    for name in ("receipt.json", "DEV.jsonl", "DEV.utf8.bin"):
        shutil.copyfile(P2 / name, copied / name)
    dev = P2AdmittedDev(copied, P2_SHA, TOK_SHA, load_tokenizer(TOK),
                        seq_len=32, left_len=2)
    assert dev.dev_sha == DEV_SHA
    x, y, left = next(dev.val_batches("general", 2, 2, torch.device("cpu")))
    assert x.shape == y.shape == (2, 32) and left.shape == (2, 2)
    assert torch.any(y != -100)
    assert not dev.complete_dev  # two windows are not a full DEV BPB pass
    # Trajectory gate requests the complete original DEV, not a misleading
    # partially scored byte denominator.
    targets = sum(int((y != -100).sum()) for _, y, _ in
                  dev.val_batches("general", 2**31 - 1, 64, torch.device("cpu")))
    assert targets > 0 and dev.complete_dev
    assert dev.scored_utf8_bytes == (copied / "DEV.utf8.bin").stat().st_size

    with (copied / "DEV.utf8.bin").open("r+b") as raw:
        raw.seek(0)
        initial = raw.read(1)
        raw.seek(0)
        raw.write(bytes([initial[0] ^ 1]))
    with pytest.raises(ValueError, match="original bytes changed"):
        next(dev.val_batches("general", 2, 2, torch.device("cpu")))
