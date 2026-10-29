"""HOST / UNCLEAN fabricated targets: serialization, loss and exact CPU resume only."""
import json
import sys
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss, micro_sha
from experiments.t64_quality.kd_shards_v1 import KDShardCache, SCHEMA, sha256_file, main
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import run, BATCH, SEQ
from experiments.t64_quality.test_train_t64cs_kd_resume_v1 import record_windows


def fixture(root, x, tokenizer=None):
    root.mkdir(exist_ok=True)
    n, b, s = x.shape
    rec = {"B": b, "S": s, "n_micro": n, "start_step": 0, "grad_accum": 1}
    (root / "record_meta.json").write_text(json.dumps(rec))
    np.save(root / "sha.npy", np.array([list(micro_sha(row)) for row in x], np.uint8))
    def pin(path):
        return {"path": path.name, "sha256": sha256_file(path)}
    teacher = {"projection_policy": "fabricated", "projection_sha256": "a" * 64,
               "weights_sha256": "b" * 64, "tokenizer_sha256": "c" * 64,
               "student_tokenizer_sha256": sha256_file(tokenizer) if tokenizer else "d" * 64,
               "engine": {"runtime": "HOST-fabricated"}}
    entries = []
    # Two nonadjacent shards, with a whole uncovered draw between them.
    for lo, hi in ((0, 1), (2, n)):
        path = root / f"chunk-{lo}.npz"
        micros = np.arange(lo, hi, dtype=np.int32)
        count = len(micros)
        np.savez(path, micro=micros, b=np.zeros(count, np.int16), s=np.zeros(count, np.int16),
                 ids=np.tile(np.array([[2, 3]], np.uint16), (count, 1)),
                 vals=np.tile(np.array([[0.5, 0.25]], np.float32), (count, 1)),
                 tail=np.full(count, 0.25, np.float32), mass=np.ones(count, np.float32))
        meta = {"schema": "t64-cache-chunk-v1", "kind": "chunk", "micro_lo": lo, "micro_hi": hi,
                "chunk_id": path.stem, "rows": count,
                "top_k": 2, "npz_sha256": sha256_file(path), **teacher,
                "verify": {"rows_checked": count, "top1_mismatch": 0, "id_set_mismatch": 0,
                           "max_abs_value_diff": 0, "max_mass_rel_diff": 0, "value_tol": 1e-6, "mass_rtol": 1e-6}}
        mp = path.with_suffix(".meta.json")
        mp.write_text(json.dumps(meta))
        entries.append({"micro_lo": lo, "micro_hi": hi, "payload": pin(path), "meta": pin(mp)})
    m = {"schema": SCHEMA, "role": "train", "label": "UNCLEAN", "residuals": ["fabricated targets"],
         "B": b, "S": s, "K": 2, "n_micro": n, "student_vocab": 64,
         "record_meta": rec, "record_meta_pin": pin(root / "record_meta.json"), "mass_floor": 1e-3,
         "replay_sha": pin(root / "sha.npy"), "teacher": teacher, "shards": entries}
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(m))
    return manifest


def test_sparse_tail_ce_fallback_hashes_and_cursor(tmp_path):
    x = np.arange(32, dtype=np.uint16).reshape(4, 1, 8)
    manifest = fixture(tmp_path, x)
    cache = KDShardCache(manifest, 1, 8)
    assert cache.validate_all() == {"stored_rows": 3, "valid_rows": 3, "stream_positions": 32}
    assert cache.state_at(1)["shard"] is None
    assert cache.state_at(3)["draw_in_shard"] == 1
    assert cache.state_at(4)["shard"] is None
    logits = torch.randn(1, 8, 64, requires_grad=True)
    y = torch.ones(1, 8, dtype=torch.long)
    args = cache.get(1, torch.from_numpy(x[1].astype(np.int64)))
    loss, kd, coverage = kd_mixed_loss(logits, y, *args, 0.5)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), y.reshape(-1))
    torch.testing.assert_close(loss, ce)
    assert coverage == kd == 0
    args = cache.get(2, torch.from_numpy(x[2].astype(np.int64)))
    _, q, tail, valid = args
    assert valid.sum() == 1 and q.sum() == 0.75 and tail.sum() == 0.25
    with pytest.raises(ValueError, match="replay mismatch"):
        cache.get(0, torch.zeros(1, 8, dtype=torch.long))
    with pytest.raises(IndexError):
        cache.get(-1, torch.zeros(1, 8, dtype=torch.long))
    (tmp_path / "chunk-2.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        KDShardCache(manifest, 1, 8)


@pytest.mark.parametrize("mutation", ["lockbox", "overlap", "closure", "duplicates", "smoke", "mass_floor"])
def test_rejects_bad_contracts(tmp_path, mutation):
    manifest = fixture(tmp_path, np.ones((4, 1, 8), np.uint16))
    m = json.loads(manifest.read_text())
    if mutation == "lockbox":
        m["role"] = "lockbox"
    elif mutation == "mass_floor":
        m["mass_floor"] = float("nan")
    elif mutation == "overlap":
        m["shards"][1]["micro_lo"] = 0
    else:
        entry = m["shards"][0]
        mp = tmp_path / entry["meta"]["path"]
        meta = json.loads(mp.read_text())
        if mutation == "smoke":
            meta["run"] = {"smoke": True}
        else:
            path = tmp_path / entry["payload"]["path"]
            with np.load(path) as z:
                a = {key: z[key] for key in z.files}
            if mutation == "closure":
                a["tail"][:] = 0.9
            else:
                a["ids"][:, 1] = a["ids"][:, 0]
            np.savez(path, **a)
            entry["payload"]["sha256"] = meta["npz_sha256"] = sha256_file(path)
        mp.write_text(json.dumps(meta))
        entry["meta"]["sha256"] = sha256_file(mp)
    manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        KDShardCache(manifest, 1, 8).validate_all()


def test_tail_gradient_survives_confident_student():
    logits = torch.tensor([[[80., 0., -1., -2.]]], requires_grad=True)
    y = torch.tensor([[0]])
    ids = torch.tensor([[[0]]])
    q, tail, valid = torch.tensor([[[0.5]]]), torch.tensor([[0.5]]), torch.tensor([[True]])
    loss, _, _ = kd_mixed_loss(logits, y, ids, q, tail, valid, 0.5)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 0] > 0.24
    assert logits.grad[0, 0, 1] < -0.1


def test_tiny_trainer_partial_shards_pause_resume_and_manifest_change(tmp_path):
    run(tmp_path, "seed", ["--steps", "1"])
    rec = record_windows(tmp_path, 4)
    manifest = fixture(tmp_path / "cache", np.load(rec / "x.npy"), tmp_path / "data/tokenizer/tokenizer.json")
    kd = ["--steps", "4", "--kd-cache", str(manifest), "--kd-semantics", "per-position",
          "--kd-lambda", "0.5", "--kd-lambda-schedule", "ramp-10-90-v1"]
    ref = run(tmp_path, "reference", kd)
    pause = tmp_path / "PAUSE"
    original_get = KDShardCache.get
    def get_and_pause(self, idx, x):
        if idx == 2:
            pause.write_text("pause inside second shard")
        return original_get(self, idx, x)
    with patch.object(KDShardCache, "get", get_and_pause):
        first = run(tmp_path, "resumed", [*kd, "--pause-file", str(pause)])
    assert first[-1]["step"] == 3
    ck = torch.load(tmp_path / "resumed/latest.pt", weights_only=False)
    assert ck["kd_cache_state"]["draw_in_shard"] == 1
    assert ck["label"] == "UNCLEAN" and ck["evidence"] == "HOST" and ck["residuals"]
    assert all(r["label"] == "UNCLEAN" and r["residuals"] for r in first)
    assert json.loads((tmp_path / "resumed/run_meta.json").read_text())["label"] == "UNCLEAN"
    assert json.loads((tmp_path / "resumed/PAUSED").read_text())["label"] == "UNCLEAN"
    pause.unlink()
    resumed = run(tmp_path, "resumed", kd)
    assert [r["mixed_loss"] for r in resumed] == [r["mixed_loss"] for r in ref]
    assert ref[1]["kd_valid_targets"] == 0
    assert ref[2]["kd_valid_targets"] == 1
    assert ref[2]["kd_mask_cov"] == 1 / SEQ
    for row in ref:
        assert row["mixed_loss"] == pytest.approx(row["ce_contribution"] + row["kd_contribution"])
    a = torch.load(tmp_path / "reference" / "final.pt", weights_only=False)["model_state_dict"]
    b = torch.load(tmp_path / "resumed" / "final.pt", weights_only=False)["model_state_dict"]
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    # Even an otherwise harmless manifest edit changes the frozen target treatment.
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest/cursor"):
        run(tmp_path, "resumed", kd)


def test_microbatch_coverage_is_aggregated(tmp_path):
    run(tmp_path, "seed", ["--steps", "1"])
    rec = record_windows(tmp_path, 4)
    manifest = fixture(tmp_path / "cache", np.load(rec / "x.npy"), tmp_path / "data/tokenizer/tokenizer.json")
    m = json.loads(manifest.read_text())
    m["record_meta"]["grad_accum"] = 2
    rp = manifest.parent / "record_meta.json"
    rp.write_text(json.dumps(m["record_meta"]))
    m["record_meta_pin"]["sha256"] = sha256_file(rp)
    manifest.write_text(json.dumps(m))
    rows = run(tmp_path, "accum", ["--steps", "2", "--grad-accum", "2", "--window-replay", str(rec),
               "--kd-cache", str(manifest), "--kd-semantics", "per-position"])
    assert rows[0]["kd_valid_targets"] == 1
    assert rows[1]["kd_valid_targets"] == 2
    assert rows[0]["kd_labelled_positions"] > SEQ


def test_builder_atomic_snapshot_and_no_overwrite(tmp_path):
    manifest = fixture(tmp_path, np.ones((4, 1, 8), np.uint16))
    m = json.loads(manifest.read_text())
    teacher, residuals = tmp_path / "teacher.json", tmp_path / "residuals.json"
    teacher.write_text(json.dumps(m["teacher"]))
    residuals.write_text(json.dumps(m["residuals"]))
    out = tmp_path / "built.json"
    argv = ["kd_shards_v1", "--record", str(tmp_path), "--chunks",
            *[str(tmp_path / e["meta"]["path"]) for e in m["shards"]],
            "--teacher", str(teacher), "--residuals", str(residuals), "--student-vocab", "64", "--out", str(out)]
    with patch.object(sys, "argv", argv):
        main()
        with pytest.raises(FileExistsError):
            main()
    assert KDShardCache(out, 1, 8).validate_all()["valid_rows"] == 3
    assert not out.with_suffix(".json.validating").exists()


def test_zero_lambda_shards_preserve_matched_ce_trajectory(tmp_path):
    ce = run(tmp_path, "ce", ["--steps", "4"])
    rec = record_windows(tmp_path, 4)
    manifest = fixture(tmp_path / "cache", np.load(rec / "x.npy"), tmp_path / "data/tokenizer/tokenizer.json")
    kd = run(tmp_path, "zero_lambda", ["--steps", "4", "--kd-cache", str(manifest),
             "--kd-semantics", "per-position", "--kd-lambda", "0"])
    assert [r["loss"] for r in ce] == [r["loss"] for r in kd]
    a = torch.load(tmp_path / "ce/final.pt", weights_only=False)["model_state_dict"]
    b = torch.load(tmp_path / "zero_lambda/final.pt", weights_only=False)["model_state_dict"]
    for key, value in a.items():
        torch.testing.assert_close(value, b[key], rtol=0, atol=1e-8)
