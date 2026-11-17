import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import decontam13 as d  # noqa: E402

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

WORDS = [f"w{i}" for i in range(60)] + ["é", "日本", "😀"]


@pytest.fixture(scope="module")
def tok():
    vocab = {"[UNK]": 0}
    for w in WORDS:
        vocab[w] = len(vocab)
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return t


@pytest.fixture()
def tokfile(tmp_path, tok):
    p = tmp_path / "tokenizer.json"
    tok.save(str(p))
    return p


def seq(a, n):
    return " ".join(WORDS[(a + i) % len(WORDS)] for i in range(n))


def jl(path, rows):
    with open(path, "wb") as f:
        for r in rows:
            f.write((r if isinstance(r, bytes) else json.dumps(r, ensure_ascii=False).encode()) + b"\n")
    return path


def evalfile(tmp_path):
    return jl(tmp_path / "ev.jsonl", [
        {"prompt": seq(0, 14), "answer": seq(20, 14)},
        {"question": seq(40, 5), "neutral_reference": seq(50, 13), "id": "x"},
    ])


def test_pieces_semantics():
    row = {"question": "q", "answer": "a", "junk": "z", "reference": " "}
    assert d.labeled_pieces(row) == [("question", "q"), ("answer", "a"), ("question+answer", "q a")]


def test_variant_count_and_labels(tmp_path):
    v = d.read_eval_variants([evalfile(tmp_path)])
    assert [x[0].split(":", 1)[1] for x in v] == [
        "0:prompt", "0:answer", "0:question+answer", "1:question", "1:neutral_reference", "1:question+answer"]


def test_tokenization_consistency(tok, tmp_path):
    v = d.read_eval_variants([evalfile(tmp_path)])
    idx = d.EvalIndex(tok, v)
    ids = tok.encode(seq(0, 14), add_special_tokens=False).ids
    assert tuple(ids[:13]) in idx.exact and tuple(ids[1:14]) in idx.exact
    assert idx.n_short_variants >= 1  # question of 5 tokens


def run(tmp_path, tokfile, rows, name="a.jsonl", workers=1, batch=2, out="out"):
    src = jl(tmp_path / name, rows)
    m = d.run([src], [evalfile(tmp_path)], tokfile, tmp_path / out, workers, batch, argv=["t"])
    stem = name[:-6]
    kept = (tmp_path / out / f"{stem}.kept.jsonl").read_bytes()
    drops = [json.loads(x) for x in (tmp_path / out / f"{stem}.drops.jsonl").read_text().splitlines()]
    return m, kept, drops


def test_drop_keep_metadata_and_order(tmp_path, tokfile):
    rows = [
        {"id": "k1", "text": seq(30, 20), "meta": {"a": 1}},
        {"id": "d1", "text": "w1 " + seq(0, 14) + " w2", "meta": 2},   # prompt-side
        {"id": "d2", "text": seq(21, 13)},                              # answer-side (window of answer)
        {"id": "k2", "text": "日本 😀 é " + seq(2, 5)},
        {"id": "k3", "text": seq(0, 12)},                               # short of full window
    ]
    m, kept, drops = run(tmp_path, tokfile, rows)
    kept_rows = [json.loads(x) for x in kept.splitlines()]
    assert [r["id"] for r in kept_rows] == ["k1", "k2", "k3"]
    assert kept_rows[0] == rows[0]
    assert [x["id"] for x in drops] == ["d1", "d2"]
    assert drops[0]["eval_labels"][0].endswith(":0:prompt")
    assert any(l.endswith(":answer") for l in drops[1]["eval_labels"])
    assert m["totals"]["rows_dropped_overlap"] == 2 and m["totals"]["rows_kept"] == 3


def test_doc_id_alias_is_reported_for_answer_hit(tmp_path, tokfile):
    rows = [{"doc_id": "answer-row-1", "text": seq(21, 13)}]
    m, kept, drops = run(tmp_path, tokfile, rows, name="doc-id.jsonl")
    assert kept == b""
    assert len(drops) == 1
    assert drops[0]["id"] == "answer-row-1"
    assert any(label.endswith(":answer") for label in drops[0]["eval_labels"])
    assert m["totals"]["rows_dropped_overlap"] == 1


def test_doc_boundary_not_matched(tmp_path, tokfile):
    full = seq(0, 13).split()
    rows = [{"id": "a", "text": " ".join(full[:7])}, {"id": "b", "text": " ".join(full[7:])}]
    m, kept, drops = run(tmp_path, tokfile, rows)
    assert drops == [] and m["totals"]["rows_kept"] == 2


def test_duplicate_windows_drop_once(tmp_path, tokfile):
    rows = [{"id": "r", "text": " ".join([seq(0, 14)] * 3)}]
    m, kept, drops = run(tmp_path, tokfile, rows)
    assert len(drops) == 1 and drops[0]["n_matching_windows"] >= 6 and kept == b""


def test_short_empty_malformed(tmp_path, tokfile):
    rows = [{"id": "e", "text": ""}, {"id": "n", "text": None}, {"id": "s", "text": "w1"}, {"id": "nt"},
            b"{not json", b"[1,2]", b"", {"id": "d", "text": seq(0, 13)}]
    m, kept, drops = run(tmp_path, tokfile, rows)
    s = m["sources"][0]
    assert s["malformed_dropped"] == 2 and s["blank_lines_skipped"] == 1
    assert s["rows_kept"] == 1 and s["no_text_dropped"] == 3 and s["rows_dropped_overlap"] == 1
    assert [json.loads(x)["id"] for x in kept.splitlines()] == ["s"]
    assert sorted(x["reason"] for x in drops) == ["eval_13gram_exact", "malformed", "malformed",
                                                  "no_text", "no_text", "no_text"]


def test_hash_collision_not_dropped(tmp_path, tok):
    class Const(d.EvalIndex):
        hasher = staticmethod(lambda view: np.zeros(len(view), dtype=np.uint64))
    idx = Const(tok, d.read_eval_variants([evalfile(tmp_path)]))
    # a 13-token window that is NOT in the eval set but collides on hash
    decoy = tok.encode(seq(10, 13), add_special_tokens=False).ids
    assert tuple(decoy) not in idx.exact
    out, coll = idx.match_batch([decoy])
    assert out == [None] and coll >= 1
    real = tok.encode(seq(0, 13), add_special_tokens=False).ids
    out, _ = idx.match_batch([real])
    assert out[0] is not None


def test_deterministic_across_workers_and_final_partial_batch(tmp_path, tokfile):
    rows = []
    for i in range(23):  # 23 with batch 4 -> final partial batch
        rows.append({"id": f"r{i}", "text": (seq(0, 14) if i % 5 == 0 else seq(i % 7 + 30, 15))})
    outs = {}
    for w in (1, 2, 4):
        m, kept, drops = run(tmp_path, tokfile, rows, workers=w, batch=4, out=f"o{w}")
        outs[w] = (kept, drops, m["sources"][0]["kept_sha256"], m["sources"][0]["rows_dropped_overlap"])
    assert outs[1] == outs[2] == outs[4]
    assert outs[1][3] == 5 and len(outs[1][0].splitlines()) == 18


def test_refuses_existing_and_no_clobber(tmp_path, tokfile):
    rows = [{"id": "a", "text": "w1"}]
    run(tmp_path, tokfile, rows)
    before = (tmp_path / "out" / "a.kept.jsonl").read_bytes()
    with pytest.raises(SystemExit):
        d.run([tmp_path / "a.jsonl"], [evalfile(tmp_path)], tokfile, tmp_path / "out", 1, 2)
    assert (tmp_path / "out" / "a.kept.jsonl").read_bytes() == before
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".")]


def test_refuses_in_place_and_dup_names(tmp_path, tokfile):
    src = jl(tmp_path / "a.jsonl", [{"text": "w1"}])
    with pytest.raises(SystemExit):
        d.run([src], [evalfile(tmp_path)], tokfile, tmp_path, 1, 2)
    (tmp_path / "x").mkdir()
    s2 = jl(tmp_path / "x" / "a.jsonl", [{"text": "w1"}])
    with pytest.raises(SystemExit):
        d.run([src, s2], [evalfile(tmp_path)], tokfile, tmp_path / "o", 1, 2)


def test_worker_cap(tmp_path, tokfile):
    src = jl(tmp_path / "a.jsonl", [{"text": "w1"}])
    with pytest.raises(SystemExit):
        d.run([src], [evalfile(tmp_path)], tokfile, tmp_path / "o", 5, 2)
    assert not (tmp_path / "o").exists()


def test_no_raw_text_in_logs_and_manifest(tmp_path, tokfile):
    secret = seq(0, 14)
    m, kept, drops = run(tmp_path, tokfile, [{"id": "d", "text": secret}])
    for p in (tmp_path / "out").iterdir():
        if "kept" not in p.name:
            assert secret.split()[3] + " " + secret.split()[4] not in p.read_text()
    assert m["eval"]["variants"] == 6 and len(m["tokenizer"]["sha256"]) == 64


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        d.main(["--help"])
    assert e.value.code == 0


# ---- b-0gvf8 independent review matrix ------------------------------------
def _fresh(tok):
    return Tokenizer.from_str(tok.to_str())


def test_exact_13_boundaries(tmp_path, tokfile):
    ev = seq(0, 13).split()
    cases = [
        ("pre", " ".join(["w50"] + ev), True),               # at end
        ("post", " ".join(ev + ["w50"]), True),              # at start
        ("exact", " ".join(ev), True),
        ("short12", " ".join(ev[:12]), False),
        ("off_by_one_mid", " ".join(ev[:6] + ["w59"] + ev[7:]), False),
        ("split_by_extra", " ".join(ev[:6] + ["w59"] + ev[6:]), False),
        ("reordered", " ".join(reversed(ev)), False),
    ]
    rows = [{"id": n, "text": t} for n, t, _ in cases]
    m, kept, drops = run(tmp_path, tokfile, rows, batch=3)
    assert sorted(x["id"] for x in drops) == sorted(n for n, _, hit in cases if hit)
    assert len(kept.splitlines()) == sum(1 for *_, hit in cases if not hit)


def test_truncating_tokenizer_cannot_hide_overlap(tmp_path, tok):
    t = _fresh(tok)
    t.enable_truncation(max_length=20)
    idx = d.EvalIndex(t, d.read_eval_variants([evalfile(tmp_path)]))
    late = " ".join([seq(30, 25), seq(0, 14)])  # eval 13-gram starts after token 20
    res, _ = d.process_lines(idx, [json.dumps({"id": "late", "text": late}).encode()])
    assert res[0][0] == "drop"


def test_padding_tokenizer_does_not_create_pad_windows(tmp_path, tok):
    t = _fresh(tok)
    t.enable_padding(length=64)  # pad windows would be indexed and drop every short doc
    idx = d.EvalIndex(t, d.read_eval_variants([evalfile(tmp_path)]))
    res, _ = d.process_lines(idx, [json.dumps({"id": "k", "text": "w1 w2 w3"}).encode()])
    assert res[0][0] == "keep" and res[0][3] == 3


def test_malformed_eval_line_fails_loudly(tmp_path, tokfile):
    ev = tmp_path / "ev.jsonl"
    jl(ev, [{"prompt": seq(0, 14)}, b"{broken", {"prompt": seq(20, 14)}])
    src = jl(tmp_path / "a.jsonl", [{"id": "d", "text": seq(20, 14)}])
    with pytest.raises(SystemExit):
        d.run([src], [ev], tokfile, tmp_path / "o", 1, 2)


def test_eval_without_any_window_refused(tmp_path, tokfile):
    ev = jl(tmp_path / "ev.jsonl", [{"prompt": "w1 w2"}])  # all variants short
    src = jl(tmp_path / "a.jsonl", [{"id": "d", "text": seq(0, 14)}])
    with pytest.raises(SystemExit):
        d.run([src], [ev], tokfile, tmp_path / "o", 1, 2)
    assert not (tmp_path / "o").exists() or not list((tmp_path / "o").iterdir())


def test_separator_span_and_collision_across_docs(tmp_path, tok):
    class Const(d.EvalIndex):
        hasher = staticmethod(lambda view: np.zeros(len(view), dtype=np.uint64))
    idx = Const(tok, d.read_eval_variants([evalfile(tmp_path)]))
    ev = tok.encode(seq(0, 13), add_special_tokens=False).ids
    out, coll = idx.match_batch([ev[:6], ev[6:], ev, ev[:12] + [1]])
    assert [o is not None for o in out] == [False, False, True, False]


# ---- b-1k26p hardening: unscanned rows, crash recovery, atomic publication --------------------------------
import signal  # noqa: E402
import subprocess  # noqa: E402
import textwrap  # noqa: E402


def test_no_text_rows_never_kept_unscanned(tmp_path, tokfile):
    secret = "PRIVATE-SECRET"
    rows = [{"id": "abs"}, {"id": "int", "text": 5}, {"id": "lst", "text": [secret]}, {"id": "nul", "text": None},
            {"id": "ws", "text": "  \n\t "}, {"id": "empty", "text": ""},
            {"id": "ok", "text": "  w1 w2  "}]  # valid text with surrounding whitespace is kept unchanged
    m, kept, drops = run(tmp_path, tokfile, rows)
    s = m["sources"][0]
    assert s["no_text_dropped"] == 6 and s["rows_kept"] == 1 and m["totals"]["no_text_dropped"] == 6
    assert [json.loads(x) for x in kept.splitlines()] == [{"id": "ok", "text": "  w1 w2  "}]
    kinds = {x["id"]: x["text_kind"] for x in drops if x["reason"] == "no_text"}
    assert kinds == {"abs": "absent", "int": "non_string", "lst": "non_string", "nul": "non_string",
                     "ws": "blank", "empty": "blank"}
    assert all(x["line"] >= 1 for x in drops)
    assert secret not in (tmp_path / "out" / "a.drops.jsonl").read_text()


CRASH = textwrap.dedent("""
    import os, signal, sys
    sys.path.insert(0, sys.argv[1])
    import decontam13 as d
    def b(name):
        if name == sys.argv[2]:
            os.kill(os.getpid(), signal.SIGKILL)
    d._boundary = b
    d.run([sys.argv[3]], [sys.argv[4]], sys.argv[5], sys.argv[6], 1, 2, argv=["t"])
""")


def _crash(tmp_path, tokfile, at, out="out"):
    src = jl(tmp_path / "a.jsonl", [{"id": "a", "text": seq(0, 14)}, {"id": "b", "text": "w1"}])
    script = tmp_path / "crash_script.py"
    script.write_text(CRASH)
    r = subprocess.run([sys.executable, str(script), str(Path(d.__file__).parent), at, str(src),
                        str(evalfile(tmp_path)), str(tokfile), str(tmp_path / out)], timeout=120)
    assert r.returncode == -signal.SIGKILL
    return src


@pytest.mark.parametrize("at", ["stage_created", "source_staged", "before_publish"])
def test_sigkill_midstage_leaves_no_output_and_rerun_recovers(tmp_path, tokfile, at):
    _crash(tmp_path, tokfile, at)
    assert not (tmp_path / "out").exists()  # nothing visible to readers
    stale = [p.name for p in tmp_path.iterdir() if ".staging-" in p.name]
    assert len(stale) == 2  # staging dir + owner marker
    unrelated = tmp_path / ".out.staging-other"
    unrelated.write_text("user data")
    m, kept, drops = run(tmp_path, tokfile, [{"id": "a", "text": seq(0, 14)}, {"id": "b", "text": "w1"}])
    assert len(drops) == 1 and m["totals"]["rows_kept"] == 1
    assert unrelated.read_text() == "user data"
    assert [p.name for p in tmp_path.iterdir() if ".staging-" in p.name] == [".out.staging-other"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "a.drops.jsonl", "a.kept.jsonl", "a.summary.json", "manifest.json"]


def _fake_stale(tmp_path, pid, extra=None, host=None):
    import socket
    token = f"{pid}-deadbeef0000"
    stage = tmp_path / f".out.staging-{token}"
    stage.mkdir()
    (stage / "a.kept.jsonl").write_text("x")
    if extra:
        (stage / extra).write_text("user")
    marker = tmp_path / f".out.staging-{token}.owner"
    marker.write_text(json.dumps({"magic": d.MARKER_MAGIC, "token": token, "pid": pid,
                                  "host": host or socket.gethostname(), "created": 0, "target": "out"}))
    return stage, marker


def test_sweep_never_touches_live_pid_foreign_host_or_foreign_files(tmp_path, tokfile):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()  # reaped: pid is dead
    live_stage, live_marker = _fake_stale(tmp_path, os.getpid())  # recycled/live pid: must survive
    foreign = tmp_path / "f"; foreign.mkdir()
    fh_stage, fh_marker = _fake_stale(foreign, dead.pid + 1, host="other-host")
    user_stage, user_marker = _fake_stale(tmp_path, dead.pid, extra="precious.txt")
    out = tmp_path / "out"
    assert d.sweep_stale_stages(out) == []
    assert live_stage.exists() and user_stage.exists() and (user_stage / "precious.txt").read_text() == "user"
    assert d.sweep_stale_stages(foreign / "out") == []
    assert fh_stage.exists()
    (user_stage / "precious.txt").unlink()
    assert d.sweep_stale_stages(out) == [user_stage.name]
    assert not user_stage.exists() and not user_marker.exists() and live_stage.exists() and live_marker.exists()


def test_failed_publish_rolls_back_and_retry_works(tmp_path, tokfile, monkeypatch):
    src = jl(tmp_path / "a.jsonl", [{"id": "a", "text": seq(0, 14)}, {"id": "b", "text": "w1"}])
    ev = evalfile(tmp_path)

    def boom(stage, outdir):
        assert not outdir.exists()
        raise OSError("injected publish failure")
    monkeypatch.setattr(d, "_publish_dir", boom)
    with pytest.raises(OSError):
        d.run([src], [ev], tokfile, tmp_path / "out", 1, 2, argv=["t"])
    assert not (tmp_path / "out").exists()
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    monkeypatch.undo()
    m = d.run([src], [ev], tokfile, tmp_path / "out", 1, 2, argv=["t"])
    assert m["totals"]["rows_kept"] == 1 and len(list((tmp_path / "out").iterdir())) == 4


def test_publish_is_all_or_nothing_for_existing_and_multi_source(tmp_path, tokfile):
    a = jl(tmp_path / "a.jsonl", [{"id": "a", "text": "w1"}])
    b = jl(tmp_path / "b.jsonl", [{"id": "b", "text": "w2"}])
    ev = evalfile(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "user.txt").write_text("mine")
    with pytest.raises(SystemExit):
        d.run([a, b], [ev], tokfile, out, 1, 2, argv=["t"])
    assert [p.name for p in out.iterdir()] == ["user.txt"]
    (out / "user.txt").unlink()  # empty pre-existing dir is fine
    m = d.run([a, b], [ev], tokfile, out, 2, 2, argv=["t"])
    assert len(m["sources"]) == 2 and len(list(out.iterdir())) == 7
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
