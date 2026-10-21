from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import score_x5v6_predictions_v1 as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
V5_TRACE = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/20261020-230533_s1_f1344/trace/p5_steady.csv")
H = "p5_sd8_hold_steady"
END_OFF = int(450 * S.TPS / 1000)  # token ends 450 ms after it begins


def case_dict(b, c, off=0.0, strict_periods=True):
    pt, _, _, wp, _, _ = S.CASE_PRED[(b, c)]
    toks = S.TOKENS_J[(b, c)]
    st = {"steady_ms": pt + off, "gap_max_ms": 2.5, **{f"tok{j}_ms": toks[j] + off for j in range(4)}}
    if strict_periods:
        st["period1_ms"] = wp + off
        st["period2_ms"] = wp + off
    out = {"rdram_highwater_bytes": S.RDRAM_POINTS[(b, c)], "steady": st}
    if c == H:
        out["steady_sd"] = {"tokens": [{"j": j, "deadline_hits": h} for j, h in enumerate(S.DEADLINE_HITS_PRED[(b, c)])]}
    return out


def trace_rows(begs, fences=()):
    """begs: TOKEN_BEG ticks; fences: (token_index, beg_tick, end_tick, arg)."""
    rows = [(t, "TOKEN_BEG", 0) for t in begs] + [(t + END_OFF, "TOKEN_END", 0) for t in begs]
    for _, a, e, arg in fences:
        rows += [(a, "FENCE_BEG", arg), (e, "FENCE_END", arg)]
    rows.sort(key=lambda r: (r[0], r[1] != "TOKEN_BEG"))
    return "t_ticks,engine_src,type,arg,detail\n" + "".join(f"{t},main,{ty},{a},\n" for t, ty, a in rows)


def write_session(root, ts, n, b, off=0.0, passed=True, errors=(), telem="X" * 18_000, strict_periods=True, mutate=None, trace=None):
    d = root / f"{ts}_s{n}_{b}"
    (d / "trace").mkdir(parents=True, exist_ok=True)
    cases = {c: case_dict(b, c, off, strict_periods) for c in S.CASES}
    if mutate:
        mutate(cases)
    (d / "strict.json").write_text(json.dumps({"passed": passed, "errors": list(errors), "cases": cases}))
    (d / "telemetry.txt").write_text(telem)
    for c, text in (trace or {}).items():
        (d / "trace" / f"{c}.csv").write_text(text)
    return d


def write_all(root, off=0.0):
    for b in S.BUILDS:
        for n in (1, 2, 3):
            write_session(root, f"20261021-10{n}000", n, b, off)


def row(res, name):
    return next(r for r in res["rows"] if r["name"] == name)


def run(root, since="20261021-095600"):
    return S.score(S.load_sessions(root, since))


def test_inclusive_edges(tmp_path):
    def mut(cases):
        cases["p5_steady"]["steady"]["steady_ms"] = 549.7
        cases["p5_steady"]["steady"]["period1_ms"] = cases["p5_steady"]["steady"]["period2_ms"] = 569.0
        cases[H]["steady"]["steady_ms"] = 585.9
        cases[H]["steady"]["period1_ms"] = cases[H]["steady"]["period2_ms"] = 571.1
    write_session(tmp_path, "20261021-100000", 1, "g3l2", mutate=mut)
    res = run(tmp_path)
    assert row(res, "g3l2 p5_steady timed steady_ms")["verdict"] == "HIT"
    assert row(res, "g3l2 p5_steady wall period")["verdict"] == "HIT"
    assert row(res, f"g3l2 {H} timed steady_ms")["verdict"] == "HIT"
    assert row(res, f"g3l2 {H} wall period")["verdict"] == "HIT"

    def mut2(cases):
        cases["p5_steady"]["steady"]["steady_ms"] = 549.69
        cases["p5_steady"]["steady"]["period1_ms"] = cases["p5_steady"]["steady"]["period2_ms"] = 569.01
    d = tmp_path / "2"
    write_session(d, "20261021-100000", 1, "g3l2", mutate=mut2)
    res = run(d)
    assert row(res, "g3l2 p5_steady timed steady_ms")["verdict"] == "MISS"
    assert row(res, "g3l2 p5_steady wall period")["verdict"] == "MISS"
    assert abs(row(res, "g3l2 p5_steady wall period")["resid_pct"] - (569.01 - 560.6) / 560.6 * 100) < 1e-9


def test_failed_session_excluded(tmp_path):
    write_session(tmp_path, "20261021-100000", 1, "g4l2")
    write_session(tmp_path, "20261021-100100", 2, "g4l2", off=200.0, passed=False, errors=["pi_dma_timeout"])
    res = run(tmp_path)
    assert row(res, "g4l2 p5_steady timed steady_ms")["n"] == 1
    assert row(res, "g4l2 p5_steady timed steady_ms")["verdict"] == "HIT"
    assert res["failed_sessions"] == [{"build": "g4l2", "session": 2, "errors": ["pi_dma_timeout"]}]
    assert {b["item"]: b for b in res["binary"]}["7"]["outcome"] == 0


def test_zero_sessions_pending(tmp_path):
    write_session(tmp_path, "20261021-090000", 1, "g3l2")
    res = run(tmp_path)
    assert all(r["verdict"] == "PENDING" for r in res["rows"])
    assert all(b["outcome"] is None for b in res["binary"])
    assert "PENDING" in S.render_text(res)


def test_deadline_hits_mismatch(tmp_path):
    def mut(cases):
        cases[H]["steady_sd"]["tokens"][2]["deadline_hits"] = 0
    write_session(tmp_path, "20261021-100000", 1, "g3l3", mutate=mut)
    res = run(tmp_path)
    r = row(res, f"g3l3 {H} deadline_hits")
    assert r["verdict"] == "MISS" and r["measured"] == [0, 1, 0, 1]
    assert row(res, "g3l3 p5_steady deadline_hits")["verdict"] == "HIT"  # no SD job: absent field = 0 0 0 0
    assert {b["item"]: b for b in res["binary"]}["6"]["outcome"] == 0


def test_truncated(tmp_path):
    write_session(tmp_path, "20261021-100000", 1, "g3l2", telem="a\nT64HW,TRUNCATED\n")
    assert {b["item"]: b for b in run(tmp_path)["binary"]}["8"]["outcome"] == 0
    d = tmp_path / "2"
    write_session(d, "20261021-100000", 1, "g3l2")
    assert {b["item"]: b for b in run(d)["binary"]}["8"]["outcome"] == 1


def test_fence_wait_metric_hand_trace():
    tps = S.TPS
    ms = lambda x: int(round(x * tps / 1000))  # noqa: E731
    begs = [0, ms(500), ms(1000), ms(1500)]
    # token 1: two fences 10 ms + 20 ms (interleaved args); token 2: 40 ms; token 0 and 3 ignored by metric
    fences = [(1, ms(510), ms(520), "a"), (1, ms(530), ms(550), "b"), (2, ms(1010), ms(1050), "c"), (0, ms(10), ms(300), "z")]
    rows = list(S.csv.DictReader(trace_rows(begs, fences).splitlines()))
    per = S.fence_per_token(rows)
    assert [round(x, 3) for x in per] == [290.0, 30.0, 40.0, 0.0]
    assert abs(S.fence_wait_ms(rows) - 35.0) < 0.001


def test_wall_period_from_strict_and_trace(tmp_path):
    ms = lambda x: int(round(x * S.TPS / 1000))  # noqa: E731
    begs = [0, ms(500), ms(1060), ms(1630)]  # period1 = 560, period2 = 570 -> 565
    tr = trace_rows(begs)
    write_session(tmp_path, "20261021-100000", 1, "g3l2", strict_periods=False, trace={"p5_steady": tr})
    s = S.load_sessions(tmp_path, "20261021-095600")["g3l2"][0]
    assert abs(s["wall"]["p5_steady"] - 565.0) < 0.001 and s["wall_src"]["p5_steady"] == "trace"
    assert H not in s["wall"]  # no trace, no strict periods -> missing, not guessed
    d = tmp_path / "2"

    def mut(cases):
        cases["p5_steady"]["steady"]["period1_ms"] = 560.0
        cases["p5_steady"]["steady"]["period2_ms"] = 570.0
    write_session(d, "20261021-100000", 1, "g3l2", mutate=mut, trace={"p5_steady": tr})
    s = S.load_sessions(d, "20261021-095600")["g3l2"][0]
    assert s["wall"]["p5_steady"] == 565.0 and s["wall_src"]["p5_steady"] == "strict"


def test_full_scoring_and_derived(tmp_path):
    write_all(tmp_path)
    res = run(tmp_path)
    for (b, c) in S.CASE_PRED:
        assert row(res, f"{b} {c} timed steady_ms")["verdict"] == "HIT"
        assert row(res, f"{b} {c} wall period")["verdict"] == "HIT"
        assert row(res, f"{b} {c} rdram high-water")["verdict"] == "HIT"
        assert row(res, f"{b} {c} deadline_hits")["verdict"] == "HIT"
    for k in S.DERIVED_PRED:
        assert row(res, k)["verdict"] == "HIT", k
    assert row(res, "g4l2 minus g3l2 hold_steady")["measured"] == pytest.approx(767.1 - 579.8)
    assert row(res, "(g5l2 minus g3l2)/2 p5_steady")["measured"] == pytest.approx((934.3 - 560.6) / 2)
    b = {x["item"]: x for x in res["binary"]}
    # no traces -> fence missing -> item 3 pending; everything else decidable
    assert b["3"]["outcome"] is None
    assert b["10"]["outcome"] == 1 and b["12"]["outcome"] == 1 and b["7"]["outcome"] == 1
    assert b["1"]["outcome"] == 1 and b["2"]["outcome"] == 1 and b["4"]["outcome"] == 1
    assert b["5a"]["outcome"] == 1 and b["5b"]["outcome"] == 1 and b["6"]["outcome"] == 1
    assert b["9"]["outcome"] == 1 and b["11"]["outcome"] == 1
    assert b["1"]["brier"] == pytest.approx((0.9 - 1) ** 2)
    assert "mean Brier" in S.render_text(res)
    md = S.render_md(res)
    assert md.startswith("| verdict") and "C4 control" in md and "CDB3" in md
    sm = {s["build"]: s for s in res["summary"]}
    assert sm["g5l2"]["tok_s"] == pytest.approx(1000 / 954.0)


def test_binary_edges(tmp_path):
    def mut(cases):
        cases[H]["steady"]["period1_ms"] = cases[H]["steady"]["period2_ms"] = 1000.0
        cases[H]["steady"]["gap_max_ms"] = 3.21
    write_session(tmp_path, "20261021-100000", 1, "g5l2", mutate=mut, telem="X" * 18_265)
    b = {x["item"]: x for x in run(tmp_path)["binary"]}
    assert b["5b"]["outcome"] == 0  # strictly under 1000
    assert b["10"]["outcome"] == 0
    assert b["12"]["outcome"] == 0


@pytest.mark.skipif(not V5_TRACE.is_file(), reason="v5 capture not readable")
def test_fence_metric_reproduces_v5():
    rows = S.read_trace(V5_TRACE)
    per = S.fence_per_token(rows)
    assert per[1] == pytest.approx(45.0, abs=0.1) and per[2] == pytest.approx(44.7, abs=0.1)


def test_constants_match_frozen_md():
    md = subprocess.run(["git", "show", "2ef3997:docs/research_notes/2026-10-21_x5v6_predictions_v1.md"], cwd=REPO,
                        capture_output=True, text=True, check=True).stdout
    num = lambda x: float(x.replace(",", "").replace("+", ""))  # noqa: E731
    for (b, c), (p, lo, hi, wp, wlo, whi) in S.CASE_PRED.items():
        m = re.search(rf"\|\s*{b}\s*\|\s*`{c}`\s*\|\s*([\d.]+)\s*\|\s*\[([\d.]+),\s*([\d.]+)\]\s*\|\s*([\d.]+)\s*\|\s*\[([\d.]+),\s*([\d.]+)\]"
                      rf"\s*\|\s*([\d. /]+)\|\s*([\d ]+)\|", md)
        assert m, (b, c)
        assert (p, lo, hi, wp, wlo, whi) == tuple(float(x) for x in m.groups()[:6]), (b, c)
        assert S.TOKENS_J[(b, c)] == tuple(float(x) for x in m.group(7).split("/")), (b, c)
        assert S.DEADLINE_HITS_PRED[(b, c)] == [int(x) for x in m.group(8).split()], (b, c)
    for (b, c), (p, lo, hi) in S.FENCE_PRED.items():
        m = re.search(rf"\|\s*{b}\s*\|\s*`{c}`\s*\|\s*([\d.]+)\s*\|\s*\[([\d.]+),\s*([\d.]+)\]\s*\|\s*[\d.]+ / [\d.]+ \(", md)
        assert m, (b, c)
        assert (p, lo, hi) == tuple(float(x) for x in m.groups()), (b, c)

    def tri(label_re, key):
        m = re.search(label_re + r"[^|\n]*\|\s*([+\d.]+)\s*\|\s*\[([+\d.]+),\s*([+\d.]+)\]", md)
        assert m, label_re
        assert S.DERIVED_PRED[key] == tuple(num(x) for x in m.groups()), key
    tri(r"steady SD cost \(hold_steady - p5_steady, wall\), g3l2 \(v5 measured \+19\.4\)", "g3l2 hold_steady minus p5_steady")
    tri(r"same, g4l2 ", "g4l2 hold_steady minus p5_steady")
    tri(r"same, g5l2 ", "g5l2 hold_steady minus p5_steady")
    tri(r"same, g3l3 \(compute-bound", "g3l3 hold_steady minus p5_steady")
    tri(r"CDB1 cost over the C4 shape", "g4l2 minus g3l2 hold_steady")
    tri(r"CDB2 over C4", "g3l3 minus g3l2 hold_steady")
    tri(r"CDB3 over C4", "g5l2 minus g3l2 hold_steady")
    tri(r"marginal cost of one group", "(g5l2 minus g3l2)/2 p5_steady")

    # RDRAM: g3l2 row is "RDRAM high-water ... , g3l2 | a / b B | [-4,096, +16,384]"; others are "same, <b> | a / b B | same rule"
    for b in S.BUILDS:
        pat = (r"RDRAM high-water[^|]*, g3l2 " if b == "g3l2" else rf"same, {b} ") + r"[^|]*\|\s*([\d,]+) / ([\d,]+) B"
        m = re.search(pat, md)
        assert m, b
        assert S.RDRAM_POINTS[(b, "p5_steady")] == int(m.group(1).replace(",", ""))
        assert S.RDRAM_POINTS[(b, H)] == int(m.group(2).replace(",", ""))
    assert f"[-{S.RDRAM_DELTA_LO:,}, +{S.RDRAM_DELTA_HI:,}]" in md
    for v in (S.RDRAM_LIMIT, S.RDRAM_STRICT, S.SRAM_MAX):
        assert f"{v:,}" in md
    for v in S.V5_WALL:
        assert f"{v:.2f}" in md
    for v in (S.G3L3_FLOOR, *S.PI_FLOOR.values()):
        assert f"{v}" in md
    assert "667-1000" in md

    ps = re.findall(r"(?m)^(\d+[ab]?)\.\s.*?P = (0\.\d+)", md, flags=re.S)
    got = {}
    for item, p in re.findall(r"(?m)^(\d+[ab]?)\.\s(?:(?!^\d+[ab]?\.\s).)*?P = (0\.\d+)", md, flags=re.S):
        got[item] = float(p)
    assert got == S.BINARY_P
