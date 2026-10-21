from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import score_x5v5_predictions_v1 as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def make_case(name: str, ms: float | None = None, hw: int = 6_900_000, sd: dict | None = None,
              steady: dict | None = None, steady_sd: dict | None = None) -> dict:
    c: dict = {"rdram_highwater_bytes": hw}
    if ms is not None:
        c["ms_per_decoded_token"] = ms
    if sd:
        c["sd"] = sd
    if steady:
        c["steady"] = steady
    if steady_sd:
        c["steady_sd"] = steady_sd
    return c


def sdrec(wait: float = 0.0, hits: int = 0) -> dict:
    return {"sd_pi_wait_ms": wait, "deadline_hits": hits}


def steady_rec(toks=(470.0, 471.0, 471.0, 470.0), steady_ms: float = 471.0, gap: float = 0.05) -> dict:
    return {
        "tok0_ms": toks[0], "tok1_ms": toks[1], "tok2_ms": toks[2], "tok3_ms": toks[3],
        "steady_ms": steady_ms, "gap_max_ms": gap
    }


def steady_sdrec(hits=(0, 1, 1, 1), waits=(0.0, 0.0, 0.0, 0.0)) -> dict:
    return {
        "tokens": [
            {"j": j, "deadline_hits": hits[j], "sd_pi_wait_ms": waits[j]}
            for j in range(4)
        ]
    }


def full_cases(rom: str, offset: float = 0.0) -> dict:
    out = {}
    for c in S.SINGLE_CASES:
        pt = S.CASE_PRED[(rom, c)][0]
        hw = S.RDRAM_POINTS[(rom, "single")]
        sd = sdrec(hits=S.DEADLINE_HITS_PRED[(rom, c)][0]) if c in S.SD_CASES else None
        out[c] = make_case(c, ms=pt + offset, hw=hw, sd=sd)

    for c in S.STEADY_CASES:
        pt = S.CASE_PRED[(rom, c)][0]
        toks = [t + offset for t in S.TOKENS_J[(rom, c)]]
        hw = S.RDRAM_POINTS[(rom, "steady")]
        st = steady_rec(toks=toks, steady_ms=pt + offset, gap=0.05)
        st_sd = steady_sdrec(hits=S.DEADLINE_HITS_PRED[(rom, c)]) if c in S.SD_CASES else None
        out[c] = make_case(c, hw=hw, steady=st, steady_sd=st_sd)
    return out


def write_session(root: Path, ts: str, n: int, rom: str, cases: dict, passed: bool = True,
                  errors: tuple[str, ...] = (), telem_bytes: int = 18_500, telem_text: str = "") -> Path:
    d = root / f"{ts}_s{n}_{rom}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "strict.json").write_text(json.dumps({"passed": passed, "errors": list(errors), "cases": cases}))
    text = telem_text or ("X" * telem_bytes)
    (d / "telemetry.txt").write_text(text)
    return d


def row(res: dict, name: str) -> dict:
    return next(r for r in res["rows"] if r["name"] == name)


def test_hit_miss_edges_inclusive_bounds(tmp_path: Path):
    # F1024 p5 point=471.8, interval=[464.7, 478.8]
    # Set p5 to exact upper bound 478.8 -> HIT
    cases_hit = full_cases("f1024")
    cases_hit["p5"]["ms_per_decoded_token"] = 478.8
    # F1024 p5_steady point=471.6, interval=[464.5, 478.6]
    # Set p5_steady to exact lower bound 464.5 -> HIT
    cases_hit["p5_steady"]["steady"]["steady_ms"] = 464.5
    write_session(tmp_path, "20261020-220000", 1, "f1024", cases_hit)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert row(res, "f1024 p5")["verdict"] == "HIT"
    assert row(res, "f1024 p5_steady")["verdict"] == "HIT"

    # Now test just outside: 478.81 for p5 and 464.49 for p5_steady -> MISS
    cases_miss = full_cases("f1024")
    cases_miss["p5"]["ms_per_decoded_token"] = 478.81
    cases_miss["p5_steady"]["steady"]["steady_ms"] = 464.49
    write_session(tmp_path, "20261020-220100", 2, "f1024", cases_miss)
    res2 = S.score(S.load_sessions(tmp_path, "20261020-220030"))
    assert row(res2, "f1024 p5")["verdict"] == "MISS"
    assert row(res2, "f1024 p5_steady")["verdict"] == "MISS"
    assert abs(row(res2, "f1024 p5")["resid_pct"] - (478.81 - 471.8) / 471.8 * 100) < 1e-9


def test_failed_session_excluded_from_timing(tmp_path: Path):
    write_session(tmp_path, "20261020-220000", 1, "f1024", full_cases("f1024"))
    # Session 2 failed, timing wildly off
    write_session(tmp_path, "20261020-220100", 2, "f1024", full_cases("f1024", 200.0), passed=False, errors=["pi_dma_timeout"])
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert row(res, "f1024 p5")["n"] == 1
    assert row(res, "f1024 p5")["verdict"] == "HIT"
    assert res["failed_sessions"] == [{"rom": "f1024", "session": 2, "errors": ["pi_dma_timeout"]}]
    b = {x["item"]: x for x in res["binary"]}
    # Item 6: all 3 sessions of both ROMs passed -> must be 0 because session 2 failed
    assert b[6]["outcome"] == 0


def test_zero_sessions_pending(tmp_path: Path):
    write_session(tmp_path, "20261020-200000", 1, "f1024", full_cases("f1024"))
    # Filter since 210000
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    assert res["n_sessions"] == {"f1024": 0, "f1344": 0}
    assert all(r["verdict"] == "PENDING" for r in res["rows"])
    assert all(b["outcome"] is None for b in res["binary"])


def test_deadline_hits_list_mismatch_on_one_token(tmp_path: Path):
    # F1024 p5_sd8_deferred_steady expects [1, 1, 1, 1]
    # Provide [1, 1, 0, 1] (mismatch on token 2)
    bad_cases = full_cases("f1024")
    bad_cases["p5_sd8_deferred_steady"]["steady_sd"]["tokens"][2]["deadline_hits"] = 0
    write_session(tmp_path, "20261020-220000", 1, "f1024", bad_cases)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    r = row(res, "f1024 p5_sd8_deferred_steady deadline_hits")
    assert r["verdict"] == "MISS"
    assert r["measured"] == [1, 1, 0, 1]

    # Good cases [1, 1, 1, 1] -> HIT
    good_cases = full_cases("f1024")
    write_session(tmp_path, "20261020-220200", 2, "f1024", good_cases)
    res2 = S.score(S.load_sessions(tmp_path, "20261020-220100"))
    r2 = row(res2, "f1024 p5_sd8_deferred_steady deadline_hits")
    assert r2["verdict"] == "HIT"
    assert r2["measured"] == [1, 1, 1, 1]


def test_truncated_telemetry_triggers_binary_item_7(tmp_path: Path):
    # Case with T64HW,TRUNCATED in telemetry.txt
    cases = full_cases("f1024")
    write_session(tmp_path, "20261020-220000", 1, "f1024", cases, telem_text="header\nT64HW,TRUNCATED\nfooter")
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    b = {x["item"]: x for x in res["binary"]}
    assert b[7]["outcome"] == 0

    # Clean session
    write_session(tmp_path, "20261020-220200", 1, "f1344", full_cases("f1344"), telem_text="header\nall good\nfooter")
    res2 = S.score(S.load_sessions(tmp_path, "20261020-220100"))
    b2 = {x["item"]: x for x in res2["binary"]}
    assert b2[7]["outcome"] == 1


def test_rdram_model_relevant_edge(tmp_path: Path):
    # Item 9: every F1344 case measured > 7,597,480 AND model-relevant < 7,597,480
    # Single case sub is 147,456. Steady case sub is 147,456 + 98,304 = 245,760.
    cases = full_cases("f1344")
    # Set single cases to 7,700,000 ( > 7,597,480; model-rel = 7,552,544 < 7,597,480 )
    for c in S.SINGLE_CASES:
        cases[c]["rdram_highwater_bytes"] = 7_700_000
    # Set steady cases to 7,800,000 ( > 7,597,480; model-rel = 7,554,240 < 7,597,480 )
    for c in S.STEADY_CASES:
        cases[c]["rdram_highwater_bytes"] = 7_800_000
    write_session(tmp_path, "20261020-220000", 1, "f1344", cases)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    b = {x["item"]: x for x in res["binary"]}
    assert b[9]["outcome"] == 1

    # Now make one single case fail condition 1: measured <= 7,597,480
    bad_c1 = full_cases("f1344")
    for c in S.SINGLE_CASES:
        bad_c1[c]["rdram_highwater_bytes"] = 7_700_000
    for c in S.STEADY_CASES:
        bad_c1[c]["rdram_highwater_bytes"] = 7_800_000
    bad_c1["p5"]["rdram_highwater_bytes"] = 7_500_000
    write_session(tmp_path, "20261020-220100", 2, "f1344", bad_c1)
    res2 = S.score(S.load_sessions(tmp_path, "20261020-220030"))
    b2 = {x["item"]: x for x in res2["binary"]}
    assert b2[9]["outcome"] == 0

    # Now make one steady case fail condition 2: model-relevant >= 7,597,480
    # 7,597,480 + 245,760 = 7,843,240. Set to 7,850,000 -> model-rel 7,604,240 >= 7,597,480
    bad_c2 = full_cases("f1344")
    for c in S.SINGLE_CASES:
        bad_c2[c]["rdram_highwater_bytes"] = 7_700_000
    for c in S.STEADY_CASES:
        bad_c2[c]["rdram_highwater_bytes"] = 7_800_000
    bad_c2["p5_steady"]["rdram_highwater_bytes"] = 7_850_000
    write_session(tmp_path, "20261020-220200", 3, "f1344", bad_c2)
    res3 = S.score(S.load_sessions(tmp_path, "20261020-220130"))
    b3 = {x["item"]: x for x in res3["binary"]}
    assert b3[9]["outcome"] == 0


def test_full_scoring_all_items_pass(tmp_path: Path):
    for rom in S.ROMS:
        for n in (1, 2, 3):
            write_session(tmp_path, f"20261020-22{n}000", n, rom, full_cases(rom), telem_bytes=18_500)
    res = S.score(S.load_sessions(tmp_path, "20261020-210000"))
    b = {x["item"]: x for x in res["binary"]}
    assert [b[i]["outcome"] for i in range(1, 10)] == [1] * 9
    assert abs(b[1]["brier"] - (0.95 - 1.0) ** 2) < 1e-12
    # Check all cases are HIT
    for (rom, c) in S.CASE_PRED:
        assert row(res, f"{rom} {c}")["verdict"] == "HIT"
    # Check all deadline hits are HIT
    for (rom, c) in S.DEADLINE_HITS_PRED:
        assert row(res, f"{rom} {c} deadline_hits")["verdict"] == "HIT"
    # Check derived
    assert row(res, "f1024 hold minus p5")["verdict"] == "HIT"
    assert row(res, "f1024 hold_steady minus p5_steady")["verdict"] == "HIT"
    # Check rdram
    assert row(res, "f1024 single-token max high-water")["verdict"] == "HIT"
    assert row(res, "f1024 steady max high-water")["verdict"] == "HIT"
    # Check sram
    assert row(res, "sram telemetry payload per session")["verdict"] == "HIT"

    txt = S.render_text(res)
    assert "mean Brier" in txt
    md_out = S.render_md(res)
    assert md_out.startswith("| verdict")


def test_constants_match_frozen_md():
    md = subprocess.run(["git", "show", "39153f8:docs/research_notes/2026-10-20_x5v5_predictions_v1.md"], cwd=REPO,
                        capture_output=True, text=True, check=True).stdout
    num = lambda x: float(x.replace(",", "").replace("+", "").replace("−", "-"))

    # 1. Per-case predictions table
    for (rom, case_), (p, lo, hi) in S.CASE_PRED.items():
        m = re.search(rf"\|\s*{rom.upper()}\s*\|\s*`{case_}`\s*\|\s*([\d.]+)\s*\|\s*\[([\d.]+),\s*([\d.]+)\]", md)
        assert m, (rom, case_)
        assert (p, lo, hi) == tuple(num(x) for x in m.groups()), (rom, case_)

    # 2. Tokens j0-j3
    for (rom, case_), toks in S.TOKENS_J.items():
        m = re.search(rf"\|\s*{rom.upper()}\s*\|\s*`{case_}`\s*\|\s*[\d.]+\s*\|\s*\[[\d.,\s]+\]\s*\|\s*([\d.\s/]+)\s*\|", md)
        assert m, (rom, case_)
        got_toks = tuple(float(x.strip()) for x in m.group(1).split("/"))
        assert toks == got_toks, (rom, case_)

    # 3. deadline_hits lists
    for (rom, case_), hits in S.DEADLINE_HITS_PRED.items():
        m = re.search(rf"\|\s*{rom.upper()}\s*\|\s*`{case_}`\s*\|\s*[\d.]+\s*\|\s*\[[\d.,\s]+\]\s*\|\s*[^|]+\|\s*([^|]+)\|", md)
        assert m, (rom, case_)
        got_hits = [int(x.strip()) for x in m.group(1).split()]
        assert hits == got_hits, (rom, case_)

    # 4. Derived quantities
    def tri(pattern, pred):
        m = re.search(pattern, md)
        assert m, pattern
        assert pred == tuple(num(x) for x in m.groups()), pattern

    P = r"([+\d.,]+)"
    tri(rf"hold - p5, F1024[^|]*\| {P} \| \[{P}, {P}\]", S.DERIVED_PRED[("f1024", "hold_minus_p5")])
    tri(rf"same, F1344[^|]*\| {P} \| \[{P}, {P}\]", S.DERIVED_PRED[("f1344", "hold_minus_p5")])
    tri(rf"hold_steady - p5_steady, F1024[^|]*\| {P} \| \[{P}, {P}\]", S.DERIVED_PRED[("f1024", "hold_steady_minus_p5_steady")])
    tri(rf"hold_steady - p5_steady, F1024[^|]*\|[^\n]+\n\|\s*same, F1344\s*\|\s*{P}\s*\|\s*\[{P},\s*{P}\]", S.DERIVED_PRED[("f1344", "hold_steady_minus_p5_steady")])
    tri(rf"hold window `sd_pi_wait` both widths \| {P} ms \| \[{P}, {P}\]", S.DERIVED_PRED[("f1024", "hold_sd_pi_wait")])

    # 5. RDRAM points
    m_f1024 = re.search(r"RDRAM high-water F1024[^|]*\|\s*([\d,]+)\s*single\s*/\s*([\d,]+)\s*steady\s*\|\s*\[-([\d,]+),\s*\+([\d,]+)\]", md)
    assert m_f1024
    assert S.RDRAM_POINTS[("f1024", "single")] == int(m_f1024.group(1).replace(",", ""))
    assert S.RDRAM_POINTS[("f1024", "steady")] == int(m_f1024.group(2).replace(",", ""))
    assert S.RDRAM_DELTA_LO == int(m_f1024.group(3).replace(",", ""))
    assert S.RDRAM_DELTA_HI == int(m_f1024.group(4).replace(",", ""))

    m_f1344 = re.search(r"RDRAM high-water F1344[^|]*\|\s*([\d,]+)\s*single\s*/\s*([\d,]+)\s*steady\s*\|\s*\[-([\d,]+),\s*\+([\d,]+)\]", md)
    assert m_f1344
    assert S.RDRAM_POINTS[("f1344", "single")] == int(m_f1344.group(1).replace(",", ""))
    assert S.RDRAM_POINTS[("f1344", "steady")] == int(m_f1344.group(2).replace(",", ""))

    # 6. SRAM payload
    m_sram = re.search(r"SRAM telemetry payload per session\s*\|\s*~([\d.]+)\s*KB\s*\|\s*\[(\d+),\s*(\d+)\]\s*KB", md)
    assert m_sram
    assert S.SRAM_PRED == (int(float(m_sram.group(1)) * 1000), int(m_sram.group(2)) * 1000, int(m_sram.group(3)) * 1000)

    # 7. RDRAM limits
    assert f"{S.RDRAM_LIMIT['f1024']:,}" in md
    assert f"{S.RDRAM_LIMIT['f1344']:,}" in md

    # 8. Binary P values
    p_vals = [float(x) for x in re.findall(r"P\s*=\s*(0\.\d+)", md)]
    assert [S.BINARY_P[i] for i in range(1, 10)] == p_vals
