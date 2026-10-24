#!/usr/bin/env python3
"""Tests for retro_screen_v2.py."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

import retro_screen_v2 as RS


def test_screen_1000_rows(tmp_path):
    input_file = Path("/Volumes/NVM/Tensor64-Data/retro_work/inputs/gamefaqs/normalized.jsonl")
    if not input_file.is_file():
        pytest.skip(f"Input file not found: {input_file}")

    dest, cj, counts_doc = RS.screen_file(
        input_path=input_file,
        out_dir=tmp_path,
        stem="gamefaqs_test1000",
        workers=4,
        limit=1000,
        chunk_size=100,
    )

    assert dest.exists()
    assert cj.exists()
    assert counts_doc["rows_in"] == 1000
    assert counts_doc["rows_out"] > 0
    assert counts_doc["keep_rate"] > 0.5
    assert counts_doc["policy_version"] == "policy-screen-pretrain-v1"
    assert counts_doc["screen_variant"] == "persona-flag-v2"

    # Check output jsonl lines
    kept_count = 0
    with dest.open("r", encoding="utf-8") as f:
        for line in f:
            kept_count += 1
            row = json.loads(line)
            assert set(row.keys()) == {"text", "id", "source_group", "sig", "n_chars", "meta"}
            assert row["id"].startswith("normalized_g1_v1:gamefaqs:")
            assert row["source_group"] == "retro_gamefaqs"
            assert isinstance(row["sig"], list) and len(row["sig"]) == 14
            assert row["n_chars"] == len(row["text"])
            meta = row["meta"]
            assert meta["shard"] == "gamefaqs_test1000.jsonl"
            assert meta["policy_version"] == "policy-screen-pretrain-v1"
            assert meta["screen_variant"] == "persona-flag-v2"
            assert "origin" in meta and meta["origin"]
            assert "rights_note" in meta and meta["rights_note"]
            assert "license" in meta and meta["license"]

    assert kept_count == counts_doc["rows_out"]


def test_screen_row_rejection_rules():
    # 1. Structure rejection
    rec, reasons = RS.screen_row(1, {"text": "", "id": "foo", "source_group": "bar"}, "test.jsonl")
    assert rec is None and "rejected_structure_quality" in reasons

    # 2. Refusal rejection
    refusal_text = "I am sorry, but I cannot fulfill this request because it violates safety guidelines." * 5
    rec, reasons = RS.screen_row(2, {"text": refusal_text, "id": "foo", "source_group": "bar"}, "test.jsonl")
    assert rec is None and "refusal_marker" in reasons

    # 3. Math rejection
    math_text = (
        "Let us calculate the quadratic equation:\n"
        "$$\\frac{a + b}{c} = \\int_0^\\infty e^{-x^2} dx$$\n"
        "The eigenvalues and standard deviation of matrix A are computed as follows:\n"
        "1 + 2 = 3, 4 + 5 = 9, 6 + 7 = 13, 8 + 9 = 17, 10 + 11 = 21, 12 + 13 = 25.\n"
    ) * 4
    rec, reasons = RS.screen_row(3, {"text": math_text, "id": "foo", "source_group": "bar"}, "test.jsonl")
    assert rec is None and any("math" in r for r in reasons)

    # 4. Short text rejection
    short_text = "one two three four"
    rec, reasons = RS.screen_row(4, {"text": short_text, "id": "foo", "source_group": "bar"}, "test.jsonl")
    assert rec is None and "too_short_for_sig" in reasons

    # 5. Persona marker flagged but kept
    valid_text = (
        "As an AI language model enthusiast, I love playing retro games on the Super Nintendo.\n"
        "Mario jumps across the platforms and reaches the flagpole at the end of the castle level.\n"
        "The player must collect coins, avoid goombas, and defeat Bowser in world eight.\n"
        "Each level presents unique challenges with moving platforms and hidden warp pipes.\n"
    ) * 4
    rec, reasons = RS.screen_row(
        5,
        {
            "text": valid_text,
            "id": "test:001",
            "source_group": "retro_gamefaqs",
            "origin": "https://example.com/source",
            "rights_note": "Public guide",
            "meta": {"license": "CC-BY", "title": "Mario Walkthrough"},
        },
        "test.jsonl",
    )
    assert rec is not None
    assert reasons == []
    assert rec["meta"]["persona_marker"] is True
    assert rec["meta"]["origin"] == "https://example.com/source"
    assert rec["meta"]["rights_note"] == "Public guide"
    assert rec["meta"]["license"] == "CC-BY"
    assert rec["meta"]["title"] == "Mario Walkthrough"
    assert rec["id"] == "normalized_g1_v1:test:001"
