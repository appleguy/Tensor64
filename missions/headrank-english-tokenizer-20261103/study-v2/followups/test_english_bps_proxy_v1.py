"""Tests for english_bps_proxy_v1 (SCO-633). CPU only, stdlib + pytest.

Run: uv run --offline --no-project --with numpy --with pytest python -B -m pytest -q \
       -p no:cacheprovider missions/headrank-english-tokenizer-20261103/study-v2/followups/test_english_bps_proxy_v1.py
"""
import copy
import csv
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import english_bps_proxy_v1 as bps  # noqa: E402

DOC = Path(__file__).resolve().parent / "ENGLISH_BPS_PROXY_v1.md"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(scope="module")
def tick():
    return bps.load_tick()


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("sco633") / "out"
    return {"out": out, **bps.run(out)}


def by_arm(rows):
    return {(r["candidate"], r["rank"]): r for r in rows}


# ----------------------------------------------------------------- pin and refusal

def test_tick_csv_sha_is_the_pinned_one():
    assert bps.sha256_file(bps.TICK_CSV) == bps.EXPECTED_TICK_SHA == (
        "f416e87113cbc710f536e8434c367e0c6a0d6ef8c9e93a84ccdf812d0589942e")


def test_refuses_mismatched_tick_csv_before_parsing(tmp_path, monkeypatch):
    bad = tmp_path / "tick_30_arms.csv"
    data = bytearray(bps.TICK_CSV.read_bytes())
    data[-3] ^= 0x01                                   # one flipped bit
    bad.write_bytes(bytes(data))

    def must_not_parse(_data):
        raise AssertionError("parsed bytes whose SHA-256 was never verified")

    monkeypatch.setattr(bps, "parse_tick", must_not_parse)
    with pytest.raises(bps.PinError):
        bps.load_tick(bad)


def test_main_refuses_and_writes_nothing_on_mismatch(tmp_path, capsys):
    bad = tmp_path / "tick.csv"
    bad.write_bytes(bps.TICK_CSV.read_bytes() + b"\n")
    out = tmp_path / "out"
    assert bps.main(["--out", str(out), "--tick-csv", str(bad)]) == 2
    assert not out.exists()
    assert "REFUSED" in capsys.readouterr().err


def test_run_is_write_once(result):
    before = {p.name: p.read_bytes() for p in result["out"].iterdir()}
    with pytest.raises(FileExistsError):
        bps.run(result["out"])
    assert {p.name: p.read_bytes() for p in result["out"].iterdir()} == before


# ----------------------------------------------------------------- SIM anchors

def test_r128_v16k_anchor_is_827_127(tick):
    assert round(tick[bps.ANCHOR].padded_ms, 3) == 827.127


def test_break_even_reproduces_decision_md_to_three_decimals(tick):
    assert round(bps.break_even_pct(tick, 24576, 128), 3) == 1.695
    assert round(bps.break_even_pct(tick, 32768, 128), 3) == 3.385
    assert bps.break_even_pct(tick, 16384, 128) == 0.0


def test_values_match_the_text_of_decision_md(tick):
    text = bps.DECISION.read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines():                     # section 2 table, bold or plain cells
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0] in ("16K", "24K", "32K") and cells[1] in ("128", "192"):
            rows[(cells[0], cells[1])] = (cells[3], cells[4])
    assert rows[("16K", "128")][0] == "827.127"
    assert rows[("24K", "128")] == ("841.146", "+1.695%")
    assert rows[("32K", "128")] == ("855.123", "+3.385%")
    assert rows[("16K", "192")] == ("835.381", "+0.998%")
    for (vocab, rank), (ms, pct) in ((( 24576, 128), ("841.146", "+1.695%")),
                                     ((32768, 128), ("855.123", "+3.385%")),
                                     ((16384, 192), ("835.381", "+0.998%"))):
        assert f"{tick[(vocab, rank)].padded_ms:.3f}" == ms
        assert f"{bps.break_even_pct(tick, vocab, rank):+.3f}%" == pct
    m = re.search(r"V24K/r128 needs more than ([\d.]+)% additional bytes/token and "
                  r"V32K/r128 more than ([\d.]+)%", text)
    assert m and (float(m.group(1)), float(m.group(2))) == (1.695, 3.385)


def test_break_even_agrees_with_csv_column_for_all_30_arms(tick):
    assert len(tick) == 30
    for key, row in tick.items():
        assert abs(bps.break_even_pct(tick, *key) - row.csv_required_gain_pct) < 1e-9


def test_check_tick_rejects_a_moved_anchor(tick):
    moved = dict(tick)
    moved[bps.ANCHOR] = replace(tick[bps.ANCHOR], padded_ms=827.2)
    with pytest.raises(bps.ConsistencyError):
        bps.check_tick(moved)


# ----------------------------------------------------------------- HOST inputs

def test_panel1_matches_decision_md_section5_table(result):
    text = bps.DECISION.read_text(encoding="utf-8")
    pat = re.compile(r"^\| (Native English(\d+)K|Historical Lightning subset16K|Current Mellum selected16K)"
                     r" \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \|", re.M)
    keys = {"Historical Lightning subset16K": "Lightning16K", "Current Mellum selected16K": "Mellum16K"}
    arms, seen = by_arm(result["rows"]), 0
    for m in pat.finditer(text):
        key = keys.get(m.group(1)) or f"native{m.group(2)}K"
        row = arms[(key, 128)]
        assert row["p1_asst_tokens__HOST"] == int(m.group(3).replace(",", ""))
        assert f"{row['p1_asst_bytes_per_token__HOST']:.6f}" == m.group(4)
        assert f"{row['p1_user_bytes_per_token__HOST']:.6f}" == m.group(5)
        seen += 1
    assert seen == 7


def test_panel_bytes_are_identical_for_every_candidate(result):
    for r in result["rows"]:
        assert (r["p1_asst_bytes__HOST"], r["p1_user_bytes__HOST"]) == (153850, 101662)
        assert (r["p2_asst_bytes__HOST"], r["p2_user_bytes__HOST"], r["p2_pooled_bytes__HOST"]) == (
            7118, 4333, 11451)


@pytest.mark.skipif(not bps.SCO827_RESULTS.exists(), reason="SCO-827 private results not present")
def test_both_panels_match_sco827_reproduction(result):
    data = bps.read_pinned(bps.SCO827_RESULTS, bps.PIN_SCO827)
    pooled = json.loads(data)["pooled"]
    arms = by_arm(result["rows"])
    names = {"Lightning": "Lightning16K", "Mellum": "Mellum16K", "native16K": "native16K"}
    cols = {"panel1_assistant": "p1_asst_bytes_per_token__HOST", "panel1_user": "p1_user_bytes_per_token__HOST",
            "panel2_reference": "p2_asst_bytes_per_token__HOST", "panel2_prompt": "p2_user_bytes_per_token__HOST",
            "panel2_pooled": "p2_pooled_bytes_per_token__HOST"}
    for panel, col in cols.items():
        for name, key in names.items():
            assert abs(pooled[panel]["bytes_per_token"][name] - arms[(key, 128)][col]) < 1e-12, (panel, name)


# ----------------------------------------------------------------- table shape and labels

def test_fourteen_rows_cover_the_requested_grid(result):
    rows = result["rows"]
    assert len(rows) == 14
    grid = {(r["candidate"], r["rank"]) for r in rows}
    want = {(f"native{k}K", rk) for k in (8, 12, 16, 24, 32) for rk in (128, 192)}
    want |= {(b, rk) for b in ("Lightning16K", "Mellum16K") for rk in (128, 192)}
    assert grid == want
    assert all(r["vocab"] == 16384 for r in rows if r["family"] == "baseline")


def test_every_row_carries_label_and_source_shas(result):
    pins = {c.p1_sha for c in bps.CANDIDATES}
    for r in result["rows"]:
        assert r["label"] == "SIM×HOST proxy"
        assert r["source_sha256_tick_csv"] == bps.EXPECTED_TICK_SHA
        assert r["source_sha256_tokenizer_panel1_result"] in pins
        assert r["source_sha256_tokenizer_aggregate"] == bps.PIN_AGGREGATE
        assert r["source_sha256_tokenizer_panel2_results"] == bps.PIN_PANEL2
        for k in r:
            if k.startswith("source_sha256_"):
                assert HEX64.match(r[k])


def test_written_csv_rows_all_carry_the_label_and_shas(result):
    with open(result["out"] / "english_bps_proxy_v1.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 14
    for r in rows:
        assert r["label"] == "SIM×HOST proxy"
        assert r["source_sha256_tick_csv"] == bps.EXPECTED_TICK_SHA
        assert HEX64.match(r["source_sha256_tokenizer_panel1_result"])


def test_every_numeric_column_names_its_evidence_class(result):
    for k, v in result["rows"][0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("vocab", "rank") \
                and not k.endswith(("_of_14",)):
            assert k.endswith(("__SIM", "__HOST", "__ANALYTIC", "__PROXY")), k


def test_native_rows_flag_panel1_bias_and_baselines_do_not(result):
    for r in result["rows"]:
        assert ("PANEL-1 BIAS" in r["panel1_bias_flag"]) == (r["family"] == "native")
    assert "native16K only" in bps.BIAS_NATIVE


def test_extrapolation_flags(result):
    for r in result["rows"]:
        assert r["sim_vocab_extrapolated__SIM"] == (r["vocab"] > 16384)
        assert r["sim_rank_extrapolated__SIM"] == (r["rank"] == 192)


# ----------------------------------------------------------------- the proxy itself

def test_proxy_formula_on_the_incumbent_from_independent_numbers(result):
    row = by_arm(result["rows"])[("native16K", 128)]
    assert row["p1_asst_bytes_per_s__PROXY"] == pytest.approx(4.674161 / 0.827127, rel=1e-6)
    assert row["p1_asst_bytes_per_s__PROXY"] == pytest.approx(153850 / 32915 / 0.827127, rel=1e-6)
    assert row["p1_asst_proxy_vs_incumbent_pct__PROXY"] == 0.0


def test_proxy_uses_assistant_bytes_and_user_is_separate(tick):
    p1 = {c.key: bps.parse_panel1(bps.read_pinned(bps.TOK_DIR / c.p1_file, c.p1_sha), c)
          for c in bps.CANDIDATES}
    p2 = bps.parse_panel2(bps.read_pinned(bps.PANEL2_RESULTS, bps.PIN_PANEL2))
    shas = {c.key: {"source_sha256_tick_csv": "x"} for c in bps.CANDIDATES}
    base = by_arm(bps.build_rows(tick, p1, p2, shas))
    altered = copy.deepcopy(p1)
    for key in altered:
        altered[key]["user"]["tokens"] *= 2            # change only the user side
        altered[key]["user"]["bpt"] /= 2
    new = by_arm(bps.build_rows(tick, altered, p2, shas))
    for arm, row in base.items():
        assert new[arm]["p1_asst_bytes_per_s__PROXY"] == row["p1_asst_bytes_per_s__PROXY"]
        assert new[arm]["p1_user_bytes_per_token__HOST"] == pytest.approx(row["p1_user_bytes_per_token__HOST"] / 2)
        assert "p1_user_bytes_per_s__PROXY" not in row


def test_r192_always_ranks_below_its_r128_twin(result):
    arms = by_arm(result["rows"])
    for cand in bps.CANDIDATES:
        for col in ("p1_asst", "p2_asst", "p2_pooled"):
            assert arms[(cand.key, 192)][f"{col}_bytes_per_s__PROXY"] < arms[(cand.key, 128)][f"{col}_bytes_per_s__PROXY"]
            assert arms[(cand.key, 192)][f"{col}_proxy_rank_of_14"] > arms[(cand.key, 128)][f"{col}_proxy_rank_of_14"]


def test_larger_native_vocab_clears_its_break_even_on_both_panels(result):
    arms = by_arm(result["rows"])
    for tag in ("p1_asst", "p2_asst", "p2_pooled"):
        for small, big in (("native16K", "native24K"), ("native24K", "native32K")):
            assert arms[(big, 128)][f"{tag}_bytes_per_s__PROXY"] > arms[(small, 128)][f"{tag}_bytes_per_s__PROXY"]
        for key in ("native24K", "native32K"):
            gain = arms[(key, 128)][f"{tag}_bpt_gain_vs_native16K_pct__ANALYTIC"]
            assert gain > arms[(key, 128)]["required_gain_vs_incumbent_pct__ANALYTIC"] > 0


def test_panel_flip_between_native16k_and_the_16k_baselines(result):
    arms = by_arm(result["rows"])
    nat = arms[("native16K", 128)]
    for base in ("Lightning16K", "Mellum16K"):
        b = arms[(base, 128)]
        assert b["p1_asst_bytes_per_s__PROXY"] < nat["p1_asst_bytes_per_s__PROXY"]       # panel 1 favours native
        assert b["p2_asst_bytes_per_s__PROXY"] > nat["p2_asst_bytes_per_s__PROXY"]       # panel 2 reverses it
        assert b["p2_pooled_bytes_per_s__PROXY"] > nat["p2_pooled_bytes_per_s__PROXY"]
    assert arms[("Mellum16K", 128)]["p2_pooled_bpt_gain_vs_native16K_pct__ANALYTIC"] == pytest.approx(4.8832, abs=1e-3)
    assert arms[("Lightning16K", 128)]["p2_pooled_bpt_gain_vs_native16K_pct__ANALYTIC"] == pytest.approx(4.2928, abs=1e-3)


def test_competition_ranks_share_ties_and_sort_descending():
    assert bps.competition_ranks([3.0, 5.0, 5.0, 1.0]) == [3, 1, 1, 4]
    assert bps.competition_ranks([1.0]) == [1]


def test_rankings_are_consistent_with_values(result):
    rows = result["rows"]
    for tag in ("p1_asst", "p2_asst", "p2_pooled"):
        ordered = sorted(rows, key=lambda r: -r[f"{tag}_bytes_per_s__PROXY"])
        ranks = [r[f"{tag}_proxy_rank_of_14"] for r in ordered]
        assert ranks == sorted(ranks) and ranks[0] == 1 and max(ranks) == 14


def test_user_bytes_per_token_ranking_is_separate_and_rank_independent(result):
    users = result["doc"]["user_bytes_per_token_rankings__HOST"]
    assert set(users) == {"p1_user", "p2_user"}
    assert [e["candidate"] for e in users["p1_user"]][0] == "native32K"
    assert len(users["p1_user"]) == len(bps.CANDIDATES) == 7


def test_legacy_tick_column_does_not_change_any_ordering(result):
    assert result["doc"]["legacy_tick_rank_order_unchanged__ANALYTIC"] == {
        "p1_asst": True, "p2_asst": True, "p2_pooled": True}


# ----------------------------------------------------------------- outputs and manifest

def test_manifest_hashes_match_files(result):
    out = result["out"]
    manifest = json.loads((out / "SHA256_MANIFEST.json").read_text())
    assert set(manifest["files"]) == {"english_bps_proxy_v1.csv", "english_bps_proxy_v1.json",
                                      "english_bps_proxy_v1_tables.md"}
    for name, rec in manifest["files"].items():
        assert bps.sha256_file(out / name) == rec["sha256"]
        assert (out / name).stat().st_size == rec["bytes"]
    assert manifest["inputs"]["tick_csv"]["sha256"] == bps.EXPECTED_TICK_SHA


def test_include_copies_and_hashes_extra_file(tmp_path):
    note = tmp_path / "pytest.log"
    note.write_text("ok\n")
    res = bps.run(tmp_path / "o", include=[note])
    assert res["manifest"]["files"]["pytest.log"]["sha256"] == bps.sha256_file(note)


# ----------------------------------------------------------------- the written report

def test_markdown_embeds_the_exact_computed_tables(result):
    text = DOC.read_text(encoding="utf-8")
    assert bps.render_tables(result["rows"]).strip() in text


def test_markdown_states_the_limits_plainly_and_ranks(result):
    text = DOC.read_text(encoding="utf-8")
    low = text.lower()
    for phrase in ("encoder cost", "memory fit", "trained quality", "SIM×HOST proxy",
                   "panel 1", "panel 2", "bias"):
        assert phrase.lower() in low, phrase
    first = result["doc"]["rankings"]["p1_assistant"][0]
    assert first in text
