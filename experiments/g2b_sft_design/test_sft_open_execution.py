"""Drive the real sft_open.main (--smoke tiny CPU model, public toy text) with the execution record on and off."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

from experiments.g2b_sft_design import sft_open, sft_exec_record as ser

from experiments.g2b_sft_design.templates import NAMES

ORIG_BATCHES = sft_open.batches


def toy_tokenizer(path):
    """Public toy byte-level BPE with the G2-B control ABI (ids 0-8), so no private tokenizer is needed."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train_from_iterator(["toy question about the number answer word " * 3],
                          trainers.BpeTrainer(vocab_size=400, special_tokens=[f"<|t64_{n}|>" for n in NAMES],
                                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.add_special_tokens([f"<|fill{i}|>" for i in range((-t.get_vocab_size()) % 64)])  # model tiles need vocab % 8 == 0
    t.save(str(path))
    return path


def write(path, prefix, n):
    rows = [{"record_id": f"{prefix}{i}", "pair_id": f"{prefix}p{i}",
             "turns": [["user", f"toy question {i} about the number {i * 7}"], ["assistant", f"toy answer {i}: " + "word " * (i % 5 + 1)]]}
            for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf8")
    return path


def run(tmp, out, record, monkeypatch, extra=True, hook=None, epochs=2):
    TOKENIZER = toy_tokenizer(tmp / "tok.json")
    rec, ext = write(tmp / "rec.jsonl", "m", 23), write(tmp / "ext.jsonl", "x", 7)
    argv = ["sft_open.py", "--base", "none", "--base-sha", "0" * 64, "--tokenizer", str(TOKENIZER), "--records", str(rec),
            "--out", str(out), "--epochs", str(epochs), "--batch", "4", "--micro", "2", "--device", "cpu", "--smoke",
            "--holdout-frac", "0.1"] + (["--extra-records", str(ext)] if extra else []) + (["--execution-record"] if record else [])
    monkeypatch.setattr(sys, "argv", argv)
    seen = []
    orig = ORIG_BATCHES

    def spy(ws, bs, rng):
        for b in orig(ws, bs, rng):
            seen.append([w["id"] for w in b])
            yield b
    monkeypatch.setattr(sft_open, "batches", spy)
    if hook:
        hook(monkeypatch)
    monkeypatch.setattr(sft_open, "_REC", None)
    try:
        sft_open.main()
    except BaseException as e:
        if sft_open._REC is not None:
            sft_open._REC.fail(e)
        raise
    return seen


def test_order_and_weights_unchanged_and_accounting(tmp_path, monkeypatch):
    a = run(tmp_path, tmp_path / "off", False, monkeypatch)
    b = run(tmp_path, tmp_path / "on", True, monkeypatch)
    assert a == b and len(a) > 4
    sa, sb = (torch.load(tmp_path / d / "final.pt", weights_only=False) for d in ("off", "on"))
    assert all(torch.equal(sa["model_state_dict"][k], sb["model_state_dict"][k]) for k in sa["model_state_dict"])
    assert not (tmp_path / "off" / ser.FINAL).exists() and "execution_run_id" not in sa
    r = json.loads((tmp_path / "on" / ser.FINAL).read_text())
    start = json.loads((tmp_path / "on" / ser.START).read_text())
    assert r["success"] and r["completed_updates"] == r["attempted_updates"] == len(b) == r["nominal_updates"]
    nominal = start["nominal_train_rows"]
    rows = sum(map(len, b))
    assert nominal % 4 != 0 and r["main"]["rows"] + r["extra"]["rows"] == rows
    assert r["extra"]["rows"] == sum(i.startswith("x") for bb in b for i in bb) and r["extra"]["rows"] > 0
    for e in ("1", "2"):
        assert r["epochs"][e]["dropped_rows"] == nominal - r["epochs"][e]["rows_yielded"] == nominal % 4
    mult = {}
    for bb in b:
        for i in bb:
            mult[i] = mult.get(i, 0) + 1
    assert r["unique_record_ids_trained"] == len(mult)
    assert sum(int(k) * v for k, v in r["multiplicity_hist"].items()) == rows
    assert sorted(r["multiplicity_hist"]) == ["1", "2"]  # tail rows trained once, rest twice
    blob = "".join(p.read_text() for p in (tmp_path / "on").glob("execution_*"))
    assert "toy question" not in blob and '"m0"' not in blob
    # final.pt binding
    s = torch.load(tmp_path / "on" / "final.pt", weights_only=False)
    assert s["execution_run_id"] == r["run_id"]
    assert s["execution_start_sha256"] == hashlib.sha256((tmp_path / "on" / ser.START).read_bytes()).hexdigest() == r["start_sha256"]
    assert r["final_pt_sha256"] == ser.file_sha(tmp_path / "on" / "final.pt")
    assert "torch" in start["runtime"] and start["runtime"]["unbound_external"] and "env" in start["runtime"]


def test_failure_after_partial_completion_is_not_success(tmp_path, monkeypatch):
    calls = []
    real = sft_open.lr_at

    def boom(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected")
        return real(*args)
    with pytest.raises(RuntimeError):
        run(tmp_path, tmp_path / "o", True, monkeypatch, hook=lambda m: m.setattr(sft_open, "lr_at", boom))
    out = tmp_path / "o"
    f = json.loads((out / ser.FAILED).read_text())
    assert not (out / ser.FINAL).exists() and not (out / "final.pt").exists()
    assert f["success"] is False and f["completed_updates"] == 2 and f["attempted_updates"] == 3 and f["attempted_not_completed"] == 1
    # stale collision: success-less dir and a finished dir both refuse reuse
    with pytest.raises(FileExistsError):
        run(tmp_path, out, True, monkeypatch)
    run(tmp_path, tmp_path / "ok", True, monkeypatch)
    before = (tmp_path / "ok" / ser.FINAL).read_bytes()
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path / "ok", True, monkeypatch)
    assert (tmp_path / "ok" / ser.FINAL).read_bytes() == before


def test_final_save_failure_leaves_no_success(tmp_path, monkeypatch):
    real = torch.save

    def save(obj, path, *a, **k):
        if Path(path).name == "final.pt":
            raise OSError("disk full")
        return real(obj, path, *a, **k)
    with pytest.raises(OSError):
        run(tmp_path, tmp_path / "o", True, monkeypatch, hook=lambda m: m.setattr(torch, "save", save))
    assert not (tmp_path / "o" / ser.FINAL).exists() and (tmp_path / "o" / ser.FAILED).exists()
