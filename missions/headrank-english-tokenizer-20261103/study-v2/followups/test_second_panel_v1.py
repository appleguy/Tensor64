#!/usr/bin/env python3
"""Tests for second_panel_v1 (SCO-637). CPU-only, no GPU, no training.

Pytest-compatible (plain assert test functions) with a standalone __main__
runner so it also works without pytest installed:

    python -B test_second_panel_v1.py

Covers the pure admission/quantile/identity/ranking logic plus a small
in-memory BPE end-to-end encode/decode/measure roundtrip.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import second_panel_v1 as p  # noqa: E402

ALLOWED = set(range(32, 127)) | {9, 10, 13}
CONTROLS = tuple("<|t64_" + n + "|>" for n in ("assistant", "bos", "eos", "eot", "pad", "system", "think_end", "think_start", "user"))


def test_q_matches_study_convention():
    assert p.q([], 0.95) is None
    assert p.q([10], 0.95) == 10
    assert p.q([1, 2, 3, 4], 0.5) == 2.5
    assert p.q([1, 2, 3, 4], 0.0) == 1
    assert p.q([1, 2, 3, 4], 1.0) == 4
    assert p.q([5, 1, 4], 0.5) == 4


def test_validate_text_fail_closed():
    assert p.validate_text("plain ascii text\t\n\r 32..126 ~", ALLOWED, CONTROLS) == []
    probs = p.validate_text("caf\u00e9", ALLOWED, CONTROLS)
    assert len(probs) == 1 and probs[0]["codepoint"] == 0xE9 and probs[0]["reason"] == "byte_not_in_abi_allowed_set"
    probs = p.validate_text("a \U0001F3AE glyph", ALLOWED, CONTROLS)
    assert any(x["codepoint"] == 0x1F3AE for x in probs)
    probs = p.validate_text("hi <|t64_user|> there", ALLOWED, CONTROLS)
    assert any(x["reason"] == "reserved_native_control_spelling" for x in probs)
    assert p.validate_text("ok", ALLOWED, ()) == []


def _row(rid, fam, prompt, ref):
    return {"id": rid, "family": fam, "prompt": prompt, "illustrative_reference": ref}


def test_admission_rejects_row_if_either_part_bad():
    rows = [
        _row("a-01", "f1", "clean prompt.", "clean reference."),
        _row("b-01", "f2", "bad \u00e9 byte", "clean reference."),
        _row("c-01", "f3", "clean prompt.", "reserved <|t64_eos|> spelling"),
        _row("d-01", "f4", "also bad \x00 byte", "and bad \u4e2d here"),
    ]
    included, rejected = p.admit_rows(rows, ALLOWED, CONTROLS)
    assert [r["id"] for r in included] == ["a-01"]
    assert sorted(r["id"] for r in rejected) == ["b-01", "c-01", "d-01"]
    by = {r["id"]: r for r in rejected}
    assert set(by["b-01"]["problems"]) == {"prompt"}
    assert set(by["c-01"]["problems"]) == {"illustrative_reference"}
    assert set(by["d-01"]["problems"]) == {"prompt", "illustrative_reference"}
    adm = p.admission_summary(included)
    assert adm["included_rows"] == 1 and adm["totals"]["prompt"]["bytes"] == len("clean prompt.".encode())
    assert adm["totals"]["prompt"]["words"] == 2


def test_identity_check_catches_mismatch():
    included = [_row("a-01", "f1", "one two", "three four")]
    adm = p.admission_summary(included)
    good = {
        "name": "c1", "included_rows": 1, "exact_roundtrip_failures": 0,
        "prompt": {"bytes": len("one two"), "tokens": 3},
        "reference": {"bytes": len("three four"), "tokens": 4},
    }
    assert p.check_identity([good], adm) == []
    bad = dict(good, name="c2", prompt={"bytes": len("one two") + 1, "tokens": 3})
    assert any("bytes/rows differ" in s for s in p.check_identity([bad], adm))
    badrt = dict(good, name="c3", exact_roundtrip_failures=2)
    assert any("roundtrip" in s for s in p.check_identity([badrt], adm))


def _results(vals):
    # vals: name -> (ref_bpt, prompt_bpt, pooled_bpt)
    out = []
    for n, (r, pr, po) in vals.items():
        out.append({"name": n, "reference": {"bytes_per_token": r}, "prompt": {"bytes_per_token": pr}, "pooled": {"bytes_per_token": po}})
    return out


def test_section5_ranking_detects_order():
    res = _results({
        "english_ascii_16384_uncapped": (5.0, 4.5, 4.8),
        "teacher_subset_16384": (4.5, 4.0, 4.3),
        "Mellum2_OPTIMIZED_ASCII16K": (4.0, 3.9, 4.1),
    })
    r = p.section5_ranking(res)
    assert r["reference"]["section5_order_holds"] is True
    assert r["reference"]["observed_order"] == list(p.SECTION5_ORDER)
    assert r["reference"]["delta_vs_native16K_pct"]["Mellum2_OPTIMIZED_ASCII16K"] < 0
    flipped = _results({
        "english_ascii_16384_uncapped": (4.0, 4.5, 4.2),
        "teacher_subset_16384": (5.0, 4.0, 4.6),
        "Mellum2_OPTIMIZED_ASCII16K": (4.5, 3.9, 4.4),
    })
    r2 = p.section5_ranking(flipped)
    assert r2["reference"]["section5_order_holds"] is False
    assert r2["reference"]["observed_order"][0] == "teacher_subset_16384"


def test_small_bpe_roundtrip_and_measure():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, AddedToken
    rows = [
        _row("x-01", "fam_a", "The small library opened at nine.", "Rain tapped against the windows as a reader turned the page."),
        _row("x-02", "fam_b", "What is the capital of France?", "Paris is the capital of France."),
    ]
    texts = [r["prompt"] + " " + r["illustrative_reference"] for r in rows] * 20
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=200, min_frequency=1, show_progress=False, special_tokens=[]))
    d = p.measure_candidate("tiny", tok, rows, native=False)
    assert d["exact_roundtrip_failures"] == 0
    assert d["pooled"]["bytes"] == d["prompt"]["bytes"] + d["reference"]["bytes"]
    assert d["pooled"]["tokens"] == d["prompt"]["tokens"] + d["reference"]["tokens"]
    fam_bytes = sum(c["prompt"]["bytes"] + c["illustrative_reference"]["bytes"] for c in d["by_family"].values())
    assert fam_bytes == d["pooled"]["bytes"]
    assert d["word_stats"]["pooled"]["p95_isolated_pieces_per_word"] is not None
    assert d["word_stats"]["pooled"]["pooled_tokens_per_word"] > 0
    assert d["word_stats"]["prompt"]["words"] == 12  # 6 words per prompt, two rows


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    t0 = time.monotonic()
    for t in tests:
        ts = time.monotonic()
        try:
            t()
            print("PASS", t.__name__, "%.2fs" % (time.monotonic() - ts), flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(exc), flush=True)
    total = time.monotonic() - t0
    print("TOTAL %.2fs (%d tests, %d failed)" % (total, len(tests), failed), flush=True)
    assert total < 300, "suite exceeded the 5-minute acceptance budget"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
