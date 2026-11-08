"""CPU-only regression for 4090 OOM geometry and exact replay ordering.

Uses the production sampler's actual batch/draw path with a synthetic P2
window store. Never touches CUDA or a production dataset.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.g2b_sft_design.p2_general_replay import P2GeneralReplay
from experiments.g2b_sft_design.production_bundle import SCHEDULE
from experiments.g2b_sft_design.production_replay import ProductionReplay, MICRO_BATCH_NOTE
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.t64_quality.train_t64cs import validate_g2b_production_schedule


class SyntheticStore:
    sha256 = "a" * 64

    def __init__(self):
        # 640 unique windows across 8 documents; enough for two full updates.
        self.docs = [np.arange(256 * 80 + 1, dtype=np.int64) + i * 30000
                     for i in range(8)]

    def lengths(self):
        return np.asarray([len(tokens) for tokens in self.docs], dtype=np.int64)

    def document(self, doc):
        return {"tokens": self.docs[doc], "doc_id": f"cpu-doc-{doc}",
                "source": "synthetic-cpu", "original_sha256": f"{doc + 1:064x}"}


def sampler(seed=1996):
    manifest = "d" * 64
    replay = ProductionReplay.__new__(ProductionReplay)
    replay.seq_len, replay.left_len, replay.phase = 256, 2, "stable"
    replay.general_only_stable = True
    replay.reduced_chat_draws = 0
    replay.ledger = ReplayLedger(manifest)
    replay.ledger.bind_phase("stable", manifest)
    replay.p2 = P2GeneralReplay(SyntheticStore(), 256, manifest, seed=seed, left_len=2)
    return replay


def test_same_real_sampler_windows_in_each_optimizer_update():
    assert SCHEDULE["micro_batch"] == SCHEDULE["batch_size"] == 16
    assert SCHEDULE["grad_accum"] == 32
    assert SCHEDULE["memory_note"] == MICRO_BATCH_NOTE
    assert SCHEDULE["micro_batch"] * SCHEDULE["grad_accum"] * SCHEDULE["seq_len"] == 131072

    original, reduced = sampler(), sampler()
    device = torch.device("cpu")
    for _ in range(2):
        windows_32x16 = [original.batch(32, device) for _ in range(16)]
        windows_16x32 = [reduced.batch(16, device) for _ in range(32)]
        for part in range(3):  # inputs, targets, previous-token context
            before = torch.cat([batch[part] for batch in windows_32x16])
            after = torch.cat([batch[part] for batch in windows_16x32])
            assert before.shape[0] == after.shape[0] == 512
            assert torch.equal(before, after)
        # The replay ledger and per-window exposure/RNG states match at the
        # optimizer boundary, not merely the count of sample requests.
        assert original.ledger.state() == reduced.ledger.state()
        a, b = original.p2.pool.state(), reduced.p2.pool.state()
        for field in ("exposures", "active"):
            assert np.array_equal(a[field], b[field])
        assert a["rng"] == b["rng"]


def test_trainer_exact_schedule_accepts_only_approved_512_window_geometries():
    s = dict(SCHEDULE)
    args = SimpleNamespace(
        g2b_sft_from=None, seed=s["seeds"][0], steps=s["updates"],
        batch_size=16, seq_len=256, grad_accum=32, warmup=100,
        lr=0.002, lr_schedule="wsd", wsd_cooldown_frac=0.15,
        min_lr_frac=0.1, qat_bits=4, qat_scale="q15",
        optimizer="adamw", weight_decay=0.1, engram_lr_mult=5.0,
        aux_coef=0.01,
    )

    class Parser:
        def error(self, message):
            raise ValueError(message)

    validate_g2b_production_schedule(args, Parser(), s["seeds"], s)
    args.batch_size, args.grad_accum = 32, 16
    with pytest.raises(ValueError, match="frozen PREREG"):
        validate_g2b_production_schedule(args, Parser(), s["seeds"], s)
    legacy = dict(s)
    del legacy["micro_batch"], legacy["memory_note"]
    legacy["batch_size"], legacy["grad_accum"] = 32, 16
    validate_g2b_production_schedule(args, Parser(), legacy["seeds"], legacy)
    args.batch_size, args.grad_accum = 8, 64
    with pytest.raises(ValueError, match="frozen PREREG"):
        validate_g2b_production_schedule(args, Parser(), s["seeds"], s)
    invalid = dict(s, micro_batch=8)
    with pytest.raises(ValueError, match="approved micro-batch"):
        validate_g2b_production_schedule(args, Parser(), s["seeds"], invalid)


def test_gpu0_canary_preflight_fails_closed_without_touching_cuda(tmp_path, monkeypatch):
    import hashlib
    import json
    from experiments.g2b_sft_design.run_wrx80_canary import run

    original = json.loads((Path(__file__).parent / "wrx80/pending-gpu0-16x32.json").read_text())
    path = tmp_path / "pending.json"
    path.write_text(json.dumps(original))
    sha = lambda: hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA mismatch"):
        run(path, "0" * 64, tmp_path / "canary")

    bad = dict(original, schedule=dict(original["schedule"], batch_size=32))
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="16x32"):
        run(path, sha(), tmp_path / "canary")

    path.write_text(json.dumps(original))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "not-gpu0")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES=0"):
        run(path, sha(), tmp_path / "canary")
    assert not (tmp_path / "canary").exists()
