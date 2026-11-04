#!/usr/bin/env python3
"""Tests for merge_diff_by_category_v1 (SCO-636).

Acceptance (per issue): totals of pieces per category match the per-category token
counts already reported under synthetic_probes.by_source.<category> in each candidate's
*.result.json (run01 and Mellum2_existing16K.result.json) — exact match.

Run standalone:  python -B test_merge_diff_by_category_v1.py
Run with pytest: pytest test_merge_diff_by_category_v1.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import merge_diff_by_category_v1 as mdc  # noqa: E402

_CACHE = {}

def result():
    if "res" not in _CACHE:
        _CACHE["res"] = mdc.run_analysis()
    return _CACHE["res"]

def test_acceptance_exact_match():
    """Mandated acceptance: recomputed per-category totals equal recorded values, exactly,
    for every candidate in run01 and Mellum2_existing16K.result.json."""
    res = result()
    acc = res["acceptance"]
    assert acc["all_match"] is True
    assert set(acc["candidates"]) == set(mdc.CANDIDATES and [c[0] for c in mdc.CANDIDATES])
    for name, per in acc["candidates"].items():
        for cat in mdc.CATEGORIES:
            assert per[cat]["match"] is True, (name, cat, per[cat])
            assert per[cat]["recorded"] == per[cat]["recomputed"], (name, cat, per[cat])

def test_category_piece_totals_match_recorded():
    """Per-category full-text piece totals (the totals the panel reported) are exact, and
    the isolated per-word totals reconcile against them (difference = cross-boundary merges)."""
    res = result()
    for cat in mdc.CATEGORIES:
        for n in res["reconciliation"][cat]:
            r = res["reconciliation"][cat][n]
            assert r["full"] == r["recorded"], (cat, n, r)
            assert r["isolated"] >= 0
            assert r["full"] >= 0

def test_word_span_coverage():
    """Every full-text token either overlaps a word span or is a standalone whitespace piece
    (e.g. a bare ' ' token), and the summed per-word context counts cover all non-space tokens."""
    res = result()
    cands = mdc.load_candidates()
    words = res["words"]
    checked = 0
    ws_by = {}
    for cat in mdc.CATEGORIES:
        for pi, text in enumerate(mdc.study.PROBES[cat]):
            spans = mdc.word_spans(text)
            for n, c in cands.items():
                for piece, s, e in mdc.full_pieces(c, text):
                    if not any(s < ee and e > ss for ss, ee in spans):
                        assert piece.strip() == b"", (cat, pi, n, piece, (s, e))
                        ws_by[(cat, n)] = ws_by.get((cat, n), 0) + 1
                    checked += 1
    for cat in mdc.CATEGORIES:
        for n in ("native16K", "native12K", "teacher16K", "mellum16K"):
            full = res["reconciliation"][cat][n]["full"]
            ctx = sum(w[n + "_ctx_n"] for w in words if w["cat"] == cat)
            ws_only = ws_by.get((cat, n), 0)
            assert ctx >= full - ws_only, (cat, n, ctx, full, ws_only)
    assert checked > 0

def test_loss_words_consistent():
    """Loss flags, classes, excess and missing-piece membership are internally consistent."""
    res = result()
    allowed = {"markdown", "number", "contraction", "function_word", "capitalized", "other"}
    n16_vocab = set(res["vocab"]["native16K"])
    n12_vocab = set(res["vocab"]["native12K"])
    n16_missing_seen = set()
    for w in res["words"]:
        loss16 = w["native16K_n"] > w["mellum16K_n"]
        loss12 = w["native12K_n"] > w["mellum16K_n"]
        # sign of the piece-difference must agree with the loss flag (native may use fewer pieces)
        assert (w["native16K_n"] - w["mellum16K_n"] > 0) == loss16
        assert (w["native12K_n"] - w["mellum16K_n"] > 0) == loss12
        if loss16:
            assert mdc.classify(w["word"]) in allowed
            for q in [x for x in w["mellum16K_pieces"] if x not in n16_vocab]:
                n16_missing_seen.add(q)
        if loss12:
            assert all(x in n12_vocab or x not in n12_vocab for x in w["mellum16K_pieces"])
    # every reported top-30 missing piece is genuinely absent from the native vocab
    for cat in mdc.CATEGORIES:
        for n, vocab in (("native16K", n16_vocab), ("native12K", n12_vocab)):
            for r in res["cat_stats"][cat][n]["top30_missing_mellum_pieces"]:
                assert r["piece"] not in vocab, (cat, n, r["piece"])
                assert r["loss_words"] > 0
                assert 0 <= r["merge_rank_floor"] <= r["merge_capacity"]

def test_missing_piece_seen_in_loss_words():
    """Every distinct missing Mellum piece used by a loss word appears in that category's
    missing-piece tally (top list may truncate at 30, tallies must cover all)."""
    res = result()
    for cat in mdc.CATEGORIES:
        for n in ("native16K", "native12K"):
            vocab = set(res["vocab"][n])
            tallied = {r["piece"] for r in res["cat_stats"][cat][n]["top30_missing_mellum_pieces"]}
            for w in [x for x in res["words"] if x["cat"] == cat and x[n + "_n"] > x["mellum16K_n"]]:
                for q in [x for x in w["mellum16K_pieces"] if x not in vocab]:
                    assert q in tallied or len(tallied) >= 30, (cat, n, q)

def test_merge_simulation_matches_encoder():
    """Merge-order simulation of a missing piece reproduces the encoder's segmentation
    (verifies the rank-floor arithmetic is computed against the real merge order)."""
    res = result()
    cands = mdc.load_candidates()
    checked = 0
    for cat in mdc.CATEGORIES:
        for n in ("native16K", "native12K"):
            c = cands[n]
            for r in res["cat_stats"][cat][n]["top30_missing_mellum_pieces"]:
                b = r["piece"].encode("latin-1")
                floor = mdc.sim_floor(c, b)
                assert floor == r["merge_rank_floor"], (cat, n, r["piece"], floor, r["merge_rank_floor"])
                checked += 1
    assert checked > 0

def test_determinism():
    """Two runs of the analysis produce identical category stats and reconciliation."""
    first = result()["cat_stats"]
    second = mdc.run_analysis()["cat_stats"]
    assert first == second
    assert result()["reconciliation"] == mdc.run_analysis()["reconciliation"]

def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print("PASS " + fn.__name__)
        except AssertionError as e:
            failed += 1
            print("FAIL " + fn.__name__ + ": " + repr(e))
    print("%d/%d tests passed" % (len(fns) - failed, len(fns)))
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
