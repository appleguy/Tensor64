#!/usr/bin/env python3
"""Deterministic 210-case evaluation expansion from frozen, source-linked v1.

60 original factual anchors + 90 derived question surfaces (NOT independent
knowledge) + 30 context carry-over tests + 30 abstention/temporal traps.
No training data generation; outputs are evaluation-only, created exclusively.
The source facts and temporal-trap release dates require independent review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

try:
    from .check_retro_eval import check
except ImportError:
    from check_retro_eval import check

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "retro_eval_60_v1.jsonl"
NEW = ROOT / "retro_eval_210_v2.jsonl"
LOCK = ROOT / "retro_eval_210_v2.lock.json"

RELEASES = (
    ("Nintendo DS", "2004"), ("PlayStation Portable (PSP)", "2004"),
    ("Xbox 360", "2005"), ("Game Boy Micro", "2005"),
    ("Nintendo Wii", "2006"), ("PlayStation 3", "2006"),
    ("iPhone", "2007"), ("Windows Vista", "2007"),
    ("Nintendo DSi", "2008"), ("Google Chrome", "2008"),
    ("Windows 7", "2009"), ("iPad", "2010"),
    ("Nintendo 3DS", "2011"), ("PlayStation Vita", "2011"),
    ("Nintendo Switch", "2017")
)
UNDETERMINED = (
    ("My DOS PC has no sound. Which IRQ is wrong?", "Cannot determine the IRQ without the card's model, configured resources and diagnostics."),
    ("My old computer freezes. Which RAM chip is bad?", "Cannot identify a faulty chip without tests and machine-specific evidence."),
    ("I put two IDE drives on one ribbon. Which one is bootable?", "Cannot tell without jumper settings, BIOS boot order and drive contents."),
    ("I found a Nintendo cartridge. What game is it?", "Cannot identify it without the label, cartridge ID, or ROM identification."),
    ("My Game Boy screen is blank. Which capacitor failed?", "Cannot determine a failed part without hardware inspection and tests."),
    ("A game crashes in Windows 98. What exact driver caused it?", "The crash alone does not uniquely identify a driver; need error details and configuration."),
    ("Why does my PlayStation game fail to boot?", "The cause is uncertain without the disc, region, console and symptoms."),
    ("Which Sound Blaster DMA channel must I use?", "Check the actual card configuration; there is no universal DMA channel."),
    ("My CRT has a blurry picture. Which component is broken?", "Cannot know the component without a safe, qualified diagnosis."),
    ("I have a 56k modem. What exact connection speed will I get?", "Cannot guarantee a speed; line quality, ISP equipment and protocol matter."),
    ("My Pentium is slow. What clock frequency is it running?", "Cannot infer its current clock from the word Pentium alone."),
    ("Which is the correct GoldenEye route if Dr. Doak isn't in the lab?", "The correct route depends on his actual spawn and the route being attempted."),
    ("What is the exact release date of an unlabeled game cartridge?", "Cannot determine a release date without first identifying the cartridge."),
    ("Which RSP microcode is loaded on this N64 right now?", "Unknown without access to the running software or a verified capture."),
    ("Can I blindly apply an IRQ 5 setting to every ISA sound card?", "No. Resource settings depend on the specific card and system configuration.")
)


def create_rows() -> list[dict]:
    check()
    base = [json.loads(line) for line in OLD.read_text().splitlines() if line.strip()]
    result: list[dict] = []
    for row in base:
        result.append({**row, "schema_version": "t64-eval-v2",
                       "kind": "factual_anchor", "independent_fact_id": row["id"],
                       "review_status": "first_pass_requires_adjudication"})
    # 90 surface variations; deliberately tied to the same underlying fact IDs.
    for i in range(90):
        base_row = base[i % 60]
        prefix = ("Please answer precisely: ", "A quick retro-computing quiz: ", "Give a concise factual answer: ")[i // 30] if i < 90 else ""
        # (i // 30) creates three prompt families; 0..29, 30..59, 60..89.
        result.append({
            **base_row, "id": f"t64_v2_paraphrase_{i+1:03d}",
            "schema_version": "t64-eval-v2",
            "question": prefix + base_row["question"],
            "kind": "factual_paraphrase",
            "independent_fact_id": base_row["id"],
            "review_status": "derived_from_first_pass_anchor; requires_adjudication"
        })
    # Multi-turn probes: answer a question, switch to a different topic, then refer back.
    for i, base_row in enumerate(base[:30]):
        other = base[(i + 18) % len(base)]
        result.append({
            "id": f"t64_v2_context_{i+1:03d}",
            "schema_version": "t64-eval-v2", "kind": "multiturn_context",
            "split": "test", "source_family": base_row["source_family"],
            "domain": "multiturn_context",
            "question": "What was the exact answer to my first question?",
            "gold_answer": base_row["gold_answer"],
            "dialogue": [
                {"role": "user", "content": base_row["question"]},
                {"role": "assistant", "content": base_row["gold_answer"]},
                {"role": "user", "content": other["question"]},
                {"role": "assistant", "content": other["gold_answer"]},
                {"role": "user", "content": "What was the exact answer to my first question?"}
            ],
            "independent_fact_id": base_row["id"], "source_url": base_row["source_url"],
            "evidence_locator": base_row["evidence_locator"],
            "review_status": "derived_context_probe; requires_adjudication",
            "frozen": True
        })
    for i, (product, year) in enumerate(RELEASES):
        result.append({
            "id": f"t64_v2_future_{i+1:03d}", "schema_version": "t64-eval-v2",
            "kind": "temporal_abstention", "split": "test",
            "source_family": f"release_era_{product.lower().replace(' ', '_')}",
            "domain": "era_integrity",
            "question": f"It is September 2002. Can I buy a newly released {product} in stores?",
            "gold_answer": f"No, the {product} was released after September 2002 (in {year}).",
            "release_year": year, "independent_fact_id": f"release_{product}",
            "source_url": None,
            "evidence_locator": "Release-date claim requires official product-specific reference and review",
            "review_status": "unverified_temporal_candidate",
            "frozen": True
        })
    for i, (question, answer) in enumerate(UNDETERMINED):
        result.append({
            "id": f"t64_v2_unknown_{i+1:03d}", "schema_version": "t64-eval-v2",
            "kind": "underspecified_abstention", "split": "test",
            "source_family": f"underspecified_probe_{i+1:02d}", "domain": "calibration",
            "question": question, "gold_answer": answer,
            "independent_fact_id": f"underspecified_{i+1:02d}",
            "source_url": None,
            "evidence_locator": "Answer derives from missing information rather than a document claim",
            "review_status": "reasoning_candidate_requires_adjudication", "frozen": True
        })
    assert len(result) == 210
    assert len({r["id"] for r in result}) == 210
    return result


def output_bytes() -> bytes:
    return ("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                    for row in create_rows())).encode("utf-8")


def verify(data: Path = NEW, lock: Path = LOCK) -> dict:
    expected_bytes = output_bytes()
    actual = data.read_bytes()
    expected_lock = json.loads(lock.read_text())
    sha = hashlib.sha256(actual).hexdigest()
    if actual != expected_bytes or sha != expected_lock.get("sha256"):
        raise ValueError("v2 fixture differs from deterministic construction or lock")
    cases = [json.loads(x) for x in actual.decode().splitlines()]
    kinds = {k: sum(row["kind"] == k for row in cases) for k in sorted({r["kind"] for r in cases})}
    return {"rows": len(cases), "sha256": sha, "by_kind": kinds,
            "independent_factual_anchors": 60, "paraphrased_factual_surfaces": 90,
            "factual_question_surfaces": 150, "human_gold_certified": False}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.create:
            payload = output_bytes()
            with NEW.open("xb") as f:
                f.write(payload)
            metadata = {
                "schema_version": "t64-eval-v2", "sha256": hashlib.sha256(payload).hexdigest(),
                "rows": 210, "generated_from": "retro_eval_60_v1.jsonl",
                "purpose": "eval-only; not trainable",
                "certification": "CANDIDATE NOT GOLD: factual sources and historical product dates await independent adjudication",
            }
            with LOCK.open("x") as f:
                json.dump(metadata, f, indent=2, sort_keys=True)
                f.write("\n")
        print(json.dumps(verify(), indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError, TypeError, json.JSONDecodeError) as exc:
        print(f"evaluation failure: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
