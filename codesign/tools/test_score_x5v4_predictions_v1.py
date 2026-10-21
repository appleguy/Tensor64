import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import score_x5v4_predictions_v1 as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TPS = S.TPS


def case(ms, hw=6_800_000, sd=None):
    c = {"ms_per_decoded_token": ms, "rdram_highwater_bytes": hw}
    if sd:
        c["sd"] = sd
    return c


def sdrec(job=7.2, rd=0.89, eng=3.0, wait=10.0, hits=1):
    return {"job_ms": job, "read_p50_ms": rd, "engram_ms": eng, "sd_pi_wait_ms": wait, "deadline_hits": hits}


def write_session(root, ts, n, rom, cases, passed=True, errors=(), trace=None):
    d = root / f"{ts}_s{n}_{rom}"
    d.mkdir(parents=True)
    stubs = [{"case": "p5_sd8_async"}]
    cases = dict(cases)
    cases.setdefault("p5_sd8_async", {})
    (d / "strict.json").write_text(json.dumps({"passed": passed, "errors": list(errors), "cases": cases, "stubs": stubs}))
    if trace:
        (d / "trace").mkdir()
        rows = ["t_ticks,engine_src,type,arg,detail"] + [f"{int(t * TPS / 1000)},main,{ty},{a}," for t, ty, a in trace]
        (d / "trace" / "p5.csv").write_text("\n".join(rows) + "\n")
    return d


def full_cases(rom, offset=0.0):
    pts = {k[1]: v[0] for k, v in S.CASE_PRED.items() if k[0] == rom}
    out = {}
    for c, p in pts.items():
        sd = sdrec() if c in S.SD_CASES else None
        out[c] = case(p + offset, 6_810_000 if rom == "f1024" else 7_553_040, sd)
    return out


GATED = [(0, "TOKEN_BEG", 0), (50, "PASS_END", 2), (49, "PI_COMPLETE", 764), (50.5, "PI_ISSUE", 765)]
UNGATED = [(0, "TOKEN_BEG", 0), (50, "PASS_END", 2), (51, "PI_COMPLETE", 764), (52, "PI_ISSUE", 765)]


def row(res, name):
    return next(r for r in res["rows"] if r["name"] == name)


def test_hit_miss_edges_and_stub(tmp_path):
    write_session(tmp_path, "20261020-220000", 1, "f1024", {**full_cases("f1024"), "p5": case(473.5), "ring_cr": case(497.01)},
                  trace=GATED)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert row(res, "f1024 p5")["verdict"] == "HIT"  # upper edge inclusive
    assert row(res, "f1024 ring_cr")["verdict"] == "MISS"
    assert row(res, "f1024 p5_notrace")["verdict"] == "HIT"
    assert row(res, "f1024 p5_sd8_async")["verdict"] == "HIT"
    assert row(res, "f1344 p5")["verdict"] == "PENDING" and row(res, "f1344 p5_sd8_async")["verdict"] == "PENDING"
    assert abs(row(res, "f1024 ring_cr")["resid_pct"] - (497.01 - 493.5) / 493.5 * 100) < 1e-9
    assert [b for b in res["binary"] if b["item"] == 8][0]["outcome"] == 1


def test_failed_session_excluded_from_timing(tmp_path):
    write_session(tmp_path, "20261020-220000", 1, "f1024", full_cases("f1024"))
    write_session(tmp_path, "20261020-220100", 2, "f1024", full_cases("f1024", 50.0), passed=False, errors=["boom"])
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert row(res, "f1024 p5")["n"] == 1 and row(res, "f1024 p5")["verdict"] == "HIT"
    assert res["failed_sessions"] == [{"rom": "f1024", "session": 2, "errors": ["boom"]}]
    b = {x["item"]: x for x in res["binary"]}
    assert b[4]["outcome"] == 0 and b[3]["outcome"] is None  # f1344 s1 missing; any failure decides item 4


def test_since_and_missing_strict_filter(tmp_path):
    write_session(tmp_path, "20261020-200000", 1, "f1024", full_cases("f1024"))
    (tmp_path / "20261020-230000_s1_f1024").mkdir()
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert res["n_sessions"] == {"f1024": 0, "f1344": 0}
    assert all(r["verdict"] == "PENDING" for r in res["rows"] if r["group"] != "stub")
    assert all(b["outcome"] is None for b in res["binary"])


def test_slot_gating_false(tmp_path):
    write_session(tmp_path, "20261020-220000", 1, "f1024", full_cases("f1024"), trace=UNGATED)
    b = {x["item"]: x for x in S.score(S.load_sessions(tmp_path, "20261020-210000"))["binary"]}
    assert b[8]["outcome"] == 0 and "C764=" in b[8]["detail"]


def test_binary_and_derived(tmp_path):
    for rom in S.ROMS:
        for n in (1, 2, 3):
            write_session(tmp_path, f"20261020-22{n}000", n, rom, full_cases(rom), trace=GATED if rom == "f1024" else None)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    b = {x["item"]: x for x in res["binary"]}
    assert [b[i]["outcome"] for i in range(1, 9)] == [1] * 8
    assert abs(b[1]["brier"] - 0.15**2) < 1e-12
    assert abs(row(res, "trace_overhead_ms")["measured"] - 0.7) < 1e-9
    assert row(res, "f1344_p5_minus_f1024_p5")["measured"] == 571.0 - 470.7
    assert row(res, "f1344 p5 minus f1024 p5 high-water")["measured"] == 743_040
    assert row(res, "sd.job_ms (pooled)")["verdict"] == "HIT"
    assert "mean Brier" in S.render_text(res) and S.render_md(res).startswith("| verdict")


def test_constants_match_frozen_md():
    md = subprocess.run(["git", "show", "705634f:docs/research_notes/2026-10-20_x5v4_predictions_v1.md"], cwd=REPO,
                        capture_output=True, text=True, check=True).stdout
    num = lambda x: float(x.replace(",", "").replace("+", "").replace("−", "-"))
    for (rom, case_), (p, lo, hi) in S.CASE_PRED.items():
        m = re.search(rf"\| {rom.upper()} \| `{case_}`[^|]*\| ([\d.]+) \| \[([\d.]+), ([\d.]+)\]", md)
        assert m, (rom, case_)
        assert (p, lo, hi) == tuple(num(x) for x in m.groups()), (rom, case_)
    for rom, c in S.STUB_CASES:
        assert re.search(rf"\| {rom.upper()} \| `{c}` \| stub", md)

    def tri(pattern, pred):
        m = re.search(pattern, md)
        assert m, pattern
        assert pred == tuple(num(x) for x in m.groups()), pattern
    P = r"([+\d.,]+)"
    tri(rf"trace_overhead_ms`[^|]*\| {P} \| \[{P}, {P}\]", S.DERIVED_PRED["trace_overhead_ms"])
    tri(rf"F1024 tokstart - p5 \| {P} \| \[{P}, {P}\]", S.DERIVED_PRED["f1024_tokstart_minus_p5"])
    tri(rf"F1024 deferred - p5 \| {P} \| \[{P}, {P}\]", S.DERIVED_PRED["f1024_deferred_minus_p5"])
    tri(rf"F1344 p5 - F1024 p5 \| {P} \| \[{P}, {P}\]", S.DERIVED_PRED["f1344_p5_minus_f1024_p5"])
    tri(rf"SD job per token[^|]*\| {P} ms \| \[{P}, {P}\]", S.SD_POOLED_PRED["job_ms"])
    tri(rf"SD read p50 within the job \| {P} ms \| \[{P}, {P}\]", S.SD_POOLED_PRED["read_p50_ms"])
    tri(rf"Engram stand-in[^|]*\| {P} ms \| \[{P}, {P}\]", S.SD_POOLED_PRED["engram_ms"])
    tri(rf"tokstart `sd_pi_wait`[^|]*F1024 \| {P} ms \| \[{P}, {P}\]", S.SD_WAIT_PRED[("f1024", "p5_sd8_tokstart")])
    tri(rf"tokstart `sd_pi_wait`, F1344 \| {P} ms \| \[{P}, {P}\]", S.SD_WAIT_PRED[("f1344", "p5_sd8_tokstart")])
    m = re.search(r"deferred `sd_pi_wait`, F1024 / F1344 \| (\d+) / (\d+) ms \| \[(\d+), (\d+)\] / \[(\d+), (\d+)\]", md)
    a, b_, lo1, hi1, lo2, hi2 = (float(x) for x in m.groups())
    assert S.SD_WAIT_PRED[("f1024", "p5_sd8_deferred")] == (a, lo1, hi1)
    assert S.SD_WAIT_PRED[("f1344", "p5_sd8_deferred")] == (b_, lo2, hi2)
    tri(rf"RDRAM high-water F1024[^|]*\| {P} B \| \[{P}, {P}\]", S.RDRAM_PRED["f1024_highwater"])
    tri(rf"RDRAM high-water F1344 minus F1024[^|]*\| {P} B \| \[{P}, {P}\]", S.RDRAM_PRED["f1344_minus_f1024"])
    assert f"({S.RDRAM_LIMIT['f1024']:,} / {S.RDRAM_LIMIT['f1344']:,} B)" in md
    for text, p in (("`deadline_hits` = 1", 0.85), ("deferred < tokstart", 0.85), ("first\n  session: P = 0.75", 0.75),
                    ("All 3 sessions of both ROMs pass: P = 0.65", 0.65), ("every case of both ROMs", None),
                    ("non-SD cases: P = 0.85", 0.85), ("SD cases <= 2.0 ms: P = 0.7", 0.7),
                    ("`p5`: P = 0.7", 0.7)):
        if p is not None:
            assert text in md or text.replace("\n  ", " ") in md.replace("\n  ", " "), text
    assert "P = 0.95" in md
    assert sorted(S.BINARY_P.values()) == sorted([0.85, 0.85, 0.75, 0.65, 0.95, 0.85, 0.7, 0.7])
