#!/usr/bin/env python3
"""Private, exact OCR ground-truth metrics. Never substitutes model output for human gold.

Accept human-reviewed source/page transcriptions, compute CER/WER with explicit
edit counts, preserve all punctuation and controller glyphs for code checks.
Fail closed when source identity or reviewer evidence is incomplete.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import unicodedata

from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl

SCHEMA="t64-retro-human-ground-truth-metrics-v1"


def edit_distance(a, b):
    """Levenshtein distance with O(min(n,m)) scratch."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1]


def normalized_prose(text):
    """Unicode canonical NFC; collapse OCR line wrapping only. No spelling fixes."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def error_rates(reference, hypothesis):
    ref, hyp = normalized_prose(reference), normalized_prose(hypothesis)
    if not ref:
        raise ValueError("empty reference cannot establish OCR quality")
    edits_c = edit_distance(ref, hyp)
    ref_words, hyp_words = ref.split(), hyp.split()
    edits_w = edit_distance(ref_words, hyp_words)
    return {"reference_characters": len(ref), "hypothesis_characters": len(hyp),
            "character_errors": edits_c, "character_error_rate": edits_c / len(ref),
            "reference_words": len(ref_words), "hypothesis_words": len(hyp_words),
            "word_errors": edits_w, "word_error_rate": edits_w / len(ref_words)}


def validate_gold(gold, candidates):
    key = gold.get("page_id")
    source = candidates.get(key)
    if not source:
        raise ValueError("gold source/page not present in selected original")
    if gold.get("source_sha256") != source["source_sha256"]:
        raise ValueError("gold SHA-256 differs from original")
    if gold.get("status") != "human_verified" or not isinstance(gold.get("reviewer"), str) or not gold["reviewer"].strip():
        raise ValueError("gold must have named human reviewer and human_verified status")
    if not isinstance(gold.get("human_reference_text"), str) or not gold["human_reference_text"].strip():
        raise ValueError("gold transcription empty")
    if not isinstance(gold.get("reviewed_at"), str) or not re.match(r"^\d{4}-\d{2}-\d{2}T", gold["reviewed_at"]):
        raise ValueError("gold timestamp absent")
    if not isinstance(gold.get("reviewed_page_type"), str) or not gold["reviewed_page_type"]:
        raise ValueError("page type not classified by reviewer")
    if gold.get("right_to_train") is not False:
        raise ValueError("review does not license training")
    # Two-pass validator should review reader personal data but flag only.
    if gold.get("personal_data_checked") is not True:
        raise ValueError("reader personal data review pending")
    return source


def score(root, packet_run, gold_path, output):
    if output.exists():
        raise ValueError("metric output already exists")
    selected = load_jsonl(root / "derived_ocr" / "runs" / packet_run / "interior_packet.jsonl")
    candidate_by_id = {x["page_id"]: x for x in selected}
    if len(candidate_by_id) != len(selected):
        raise ValueError("ambiguous candidate page ID")
    gold = load_jsonl(gold_path)
    if not gold:
        raise ValueError("no human gold; metric run forbidden")
    detailed = []
    used=set()
    for g in gold:
        source = validate_gold(g, candidate_by_id)
        if g["page_id"] in used:
            raise ValueError("duplicate human gold page")
        used.add(g["page_id"])
        for engine in ("tesseract","rapidocr","tesseract1800","rapidocr1800"):
            artifact_path=root/"derived_ocr"/source["source_sha256"]/"ocr"/(
                "p"+str(source["ordinal_1based"]).zfill(4)+"-"+engine+".json"
            )
            if not artifact_path.exists():
                continue
            artifact=json.loads(artifact_path.read_text())
            if artifact.get("page_id") != source["page_id"]:
                raise ValueError("OCR attribution mismatch: "+str(artifact_path))
            if artifact.get("sha256",artifact.get("source_sha256")) != source["source_sha256"]:
                raise ValueError("OCR source mismatch: "+str(artifact_path))
            metrics=error_rates(g["human_reference_text"],artifact["text"])
            exact_codes=[]
            for entry in g.get("exact_cheat_codes",[]):
                if not isinstance(entry,str) or not entry:
                    raise ValueError("invalid gold cheat string")
                exact_codes.append(entry in artifact["text"])
            detailed.append({
                "source_id":source["source_id"], "page_id":source["page_id"],
                "source_sha256":source["source_sha256"], "publication":source["publication"],
                "page_type":g["reviewed_page_type"], "engine":engine,
                "reviewer":g["reviewer"], "reviewed_at":g["reviewed_at"],
                "scan_variant":source["source_sha256"],
                **metrics, "code_exact_total":len(exact_codes),
                "code_exact_matches":sum(exact_codes),
                "layout_reading_order_accuracy":None,
                "note":"reading order requires independently labeled regions",
                "training_rights":"not_cleared",
            })
    if not detailed:
        raise ValueError("no matching OCR artifacts to evaluate")
    by_group=collections.defaultdict(list)
    for d in detailed:
        by_group[(d["publication"], d["page_type"],d["engine"])].append(d)
    aggregates=[]
    for k,rows in sorted(by_group.items()):
        refchars=sum(x["reference_characters"] for x in rows)
        refwords=sum(x["reference_words"] for x in rows)
        aggregates.append({"publication":k[0], "page_type":k[1],"engine":k[2],
                           "pages":len(rows), "cer":sum(x["character_errors"] for x in rows)/refchars,
                           "wer":sum(x["word_errors"] for x in rows)/refwords,
                           "exact_code_cases":sum(x["code_exact_total"] for x in rows),
                           "exact_code_matches":sum(x["code_exact_matches"] for x in rows),
                           "layout_accuracy":None, "scan_variant_breakdown":"per-page details"})
    save_jsonl(output.with_suffix(".details.jsonl"),detailed)
    save_json(output,{"schema":SCHEMA,"human_gold_pages":len(used),
                      "engine_page_pairs":len(detailed),"aggregates":aggregates,
                      "training_rights":"not_cleared"})
    return aggregates


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--packet-run",required=True)
    ap.add_argument("--gold",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(score(args.private_root.resolve(),args.packet_run,args.gold,args.output),indent=2))


if __name__=="__main__":
    main()
