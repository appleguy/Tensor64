import json
import math

import numpy as np
import pytest

from conftest import TEXT
import teacher_bakeoff_v1 as bo
import teacher_bpb as tb


def _windows():
    return tb.byte_windows(TEXT[:1500], 1024) + [TEXT[2000:2900], "short", "Wörld ünïcode ✓ naïve café 日本語."]


def test_bpb_equals_teacher_bpb_scorer(toks, tiny_lm):
    teacher, _, _, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    ws = _windows()
    per, _ = bo.score(tiny_lm, teacher, ws, bos, "cpu", 1)
    res = bo.aggregate(per, ws)
    ref = tb.score_windows(tiny_lm, teacher, ws, bos, "cpu", 1)
    bits = sum(r["nll_nats"] for r in ref) / math.log(2)
    # reference sums per-window NLL in fp32 (cross_entropy reduction='sum'); ours sums float64 per-token NLL,
    # so they agree to fp32 reduction noise (~1e-8 relative here), not 1e-9
    assert res["total_bits"] == pytest.approx(bits, rel=1e-6)
    assert res["bytes_scored"] == sum(len(w.encode()) for w in ws)
    assert res["bits_per_byte"] == pytest.approx(res["total_bits"] / res["bytes_scored"], rel=1e-12)
    assert res["bits_per_byte"] == pytest.approx(bits / res["bytes_scored"], rel=1e-6)


def test_per_window_rows_pair_and_sum(toks, tiny_lm):
    teacher, _, _, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    ws = _windows()
    per, _ = bo.score(tiny_lm, teacher, ws, bos, "cpu", 2)
    res = bo.aggregate(per, ws)
    pw = res["per_window"]
    assert len(pw) == len(ws) and [p["bytes"] for p in pw] == [len(w.encode()) for w in ws]
    assert sum(p["bits"] for p in pw) == pytest.approx(res["total_bits"], rel=1e-9)
    assert sum(p["tokens"] for p in pw) == res["scored_tokens"]
    # row identity is a hash of the window, so two models' rows are comparable only if the windows match
    assert len({p["sha16"] for p in pw}) == len(set(ws))
    assert bo.aggregate(per, ws)["per_window"] == pw


def test_mass_and_groups(toks, tiny_lm):
    teacher, _, _, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    ws = _windows()
    per, timing = bo.score(tiny_lm, teacher, ws, bos, "cpu", 2)
    res = bo.aggregate(per, ws)
    for r in per:
        assert (r["m64"] >= r["m32"] - 1e-12).all() and (r["m32"] > 0).all() and (r["m64"] <= 1 + 1e-6).all()
    g = res["by_position_group"]
    assert sum(v["top32"]["n"] for v in g.values()) == res["scored_tokens"]
    assert res["raw_top64_mass"]["mean"] >= res["raw_top32_mass"]["mean"]
    assert timing["forward_seconds"] > 0 and timing["tokens_fed"] >= res["scored_tokens"]
    # batching does not change the numbers
    per1, _ = bo.score(tiny_lm, teacher, ws, bos, "cpu", 1)
    assert bo.aggregate(per1, ws)["total_bits"] == pytest.approx(res["total_bits"], rel=1e-5)


def test_topk_dump_cannot_change_bpb_and_cli_has_no_text(toks, tiny_lm, tmp_path, monkeypatch):
    teacher, _, tpath, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    ws = _windows()
    p0, _ = bo.score(tiny_lm, teacher, ws, bos, "cpu", 1, 0)
    p1, _ = bo.score(tiny_lm, teacher, ws, bos, "cpu", 1, 16)
    assert bo.aggregate(p0, ws)["total_bits"] == bo.aggregate(p1, ws)["total_bits"]
    r = p1[0]
    assert r["ids"].shape == (len(r["nll"]), 16) and (np.diff(r["lp"], axis=1) <= 1e-6).all()
    # full CLI with the tiny model injected
    jl = tmp_path / "s.jsonl"
    jl.write_text("\n".join(json.dumps({"text": w}) for w in ws))
    monkeypatch.setattr(tb, "load_hf_causal_lm", lambda *a, **k: tiny_lm)
    out, npz = tmp_path / "o.json", tmp_path / "t.npz"
    monkeypatch.setattr("sys.argv", ["x", "--model-dir", str(tmp_path), "--tokenizer", str(tpath), "--revision-hash", "abc",
                                     "--set", str(jl), "--out", str(out), "--dump-topk", "8", str(npz), "--dtype", "fp32"])
    bo.main()
    txt = out.read_text()
    assert "quick brown fox" not in txt and "short" not in txt.replace("scored", "")
    d = json.loads(txt)
    assert d["revision_hash"] == "abc" and d["bytes_scored"] == sum(len(w.encode()) for w in ws)
    z = np.load(npz)
    assert z["ids"].shape[1] == 8 and z["ids"].shape[0] == d["scored_tokens"]


def test_projection_flag_is_todo(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["x", "--model-dir", "m", "--revision-hash", "r", "--set", "s", "--out", "o", "--projection", "p"])
    with pytest.raises(SystemExit):
        bo.main()
