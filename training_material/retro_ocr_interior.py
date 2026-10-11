#!/usr/bin/env python3
"""Stratified interior-page OCR packet for verified private retro magazine scans.

Unlike the preliminary ten-cover pilot, this packet samples internal issue pages,
two engines and four publication families. Classifications are hypotheses, NOT
human gold. Originals stay read-only; output is per-source SHA-256 addressed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from retro_ocr_pipeline import load_jsonl, ocr_one, save_json, save_jsonl, sha256, extract_image

SCHEMA = "t64-retro-interior-packet-v1"
# Distinct titles/eras; one physical page per hypothesis. Exact magazine page
# content and displayed page numbers must be checked by a human later.
SELECTION = (
    ("electronic_gaming_monthly", "issue_039", 0.22, "editorial/review_candidate"),
    ("electronic_gaming_monthly", "issue_039", 0.68, "rivalry_candidate"),
    ("gamepro", "issue_086", 0.18, "review_candidate"),
    ("gamepro", "issue_086", 0.73, "advertising_or_cheat_candidate"),
    ("computer_gaming_world", "issue_131", 0.16, "technical_editorial_candidate"),
    ("computer_gaming_world", "issue_131", 0.71, "review_or_advertisement_candidate"),
    ("tips_and_tricks", "issue_023", 0.22, "small_print_cheat_candidate"),
    ("tips_and_tricks", "issue_023", 0.66, "small_print_cheat_candidate"),
    ("nintendo_power", "issue_001", 0.25, "early_nintendo_editorial_candidate"),
    ("nintendo_power", "issue_097", 0.38, "nintendo_64_review_candidate"),
    ("nintendo_power", "issue_115", 0.52, "nintendo_64_guide_candidate"),
    ("nintendo_power", "issue_160", 0.60, "gamecube_gba_2002_candidate"),
)


def packet(issues):
    lookup = {(r["publication"], r["issue_id"]): r for r in issues}
    selected = []
    for pub, issue_id, fraction, hypothesis in SELECTION:
        r = lookup.get((pub, issue_id))
        if r is None or r.get("page_count") is None or r["page_count"] < 10:
            raise ValueError("required completed original missing: " + pub + ":" + issue_id)
        # Avoid physical first/last page and accidental covers.
        page = max(3, min(r["page_count"]-2, round(r["page_count"]*fraction)))
        page_id = r["source_id"] + "@" + r["sha256"][:16] + ":p" + str(page).zfill(4)
        selected.append({
            "source_id": r["source_id"], "source_sha256": r["sha256"],
            "cover_date": r["cover_date"], "publication": pub, "issue_id": issue_id,
            "ordinal_1based": page, "page_id": page_id,
            "page_count": r["page_count"],
            "selection_fraction": fraction, "page_type_hypothesis": hypothesis,
            "page_type_human_verified": None, "printed_page_number": None,
            "training_rights": "not_cleared", "audit_run": "20261011T1644Z_audit3",
        })
    if len({r["page_id"] for r in selected}) != len(selected):
        raise ValueError("ambiguous selected page")
    return selected


def rapid_one(root, issue, page):
    """Small, CPU-only RapidOCR page pass with exact page geometry."""
    from PIL import Image, ImageOps
    from rapidocr_onnxruntime import RapidOCR
    from onnxruntime import get_available_providers
    import importlib.metadata
    import numpy as np

    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="t64-retro-rapid-") as temp:
        p = extract_image(root, issue, page, Path(temp))
        with Image.open(p) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            original_size = list(im.size)
            im.thumbnail((1800,1800))
            image_size = list(im.size)
            arr = np.asarray(im.convert("RGB"))
        # Do not enable CoreML provider while a GPU training job is running.
        engine = RapidOCR(det_use_cuda=False, cls_use_cuda=False,
                          rec_use_cuda=False)
        regions_raw, _ = engine(arr, use_det=True, use_cls=True, use_rec=True)
        regions = []
        for item in regions_raw or []:
            if len(item) >= 3:
                coords, word_text, confidence = item[:3]
                regions.append({
                    "quad_xy": [[float(x) for x in point] for point in coords],
                    "text": word_text, "confidence": float(confidence),
                })
    return {
        "schema_version": SCHEMA, "source_id": issue["source_id"],
        "source_sha256": issue["sha256"], "source_bytes": issue["byte_length"],
        "page_ordinal_1based": page,
        "page_id": issue["source_id"] + "@" + issue["sha256"][:16] + ":p" + str(page).zfill(4),
        "engine": "rapidocr-onnxruntime",
        "engine_version": importlib.metadata.version("rapidocr-onnxruntime"),
        "onnxruntime_version": importlib.metadata.version("onnxruntime"),
        "execution_requested": "CPU only", "available_providers": get_available_providers(),
        "original_geometry_px": original_size, "ocr_geometry_px": image_size,
        "regions": regions, "text": "\n".join(r["text"] for r in regions),
        "elapsed_wall_seconds": round(time.monotonic()-start, 3),
        "layout_human_verified": False, "ground_truth": False,
        "training_rights": "not_cleared",
    }


def batch(root, source_run, out_id, engines):
    audit = root / "derived_ocr" / "runs" / source_run
    issues = load_jsonl(audit / "issues.jsonl")
    lookup = {r["source_id"]: r for r in issues}
    selection = packet(issues)
    dest = root / "derived_ocr" / "runs" / out_id
    dest.mkdir(parents=True, exist_ok=False)
    save_jsonl(dest / "interior_packet.jsonl", selection)
    results = []
    hashes_verified = {}
    for item in selection:
        issue = lookup[item["source_id"]]
        original = root / "raw" / issue["raw_relative"]
        if original.is_symlink() or not original.is_file():
            raise ValueError("original disappeared or is symlink")
        # Hash each selected source once in this run, then verify stat on use.
        if item["source_sha256"] not in hashes_verified:
            start = original.stat()
            digest = sha256(original)
            after = original.stat()
            if start.st_mtime_ns != after.st_mtime_ns or start.st_size != after.st_size:
                raise ValueError("original changed during selection read")
            if digest != item["source_sha256"] or start.st_size != issue["byte_length"]:
                raise ValueError("original SHA-256 mismatch before OCR")
            hashes_verified[item["source_sha256"]] = (start.st_mtime_ns,start.st_size,start.st_ino)
        stats = original.stat()
        if (stats.st_mtime_ns,stats.st_size,stats.st_ino) != hashes_verified[item["source_sha256"]]:
            raise ValueError("source changed before extraction")
        page = item["ordinal_1based"]
        for engine in engines:
            path = root / "derived_ocr" / issue["sha256"] / "ocr" / ("p" + str(page).zfill(4) + "-" + engine + ".json")
            t0 = time.monotonic()
            entry = {"page_id": item["page_id"], "source_id": issue["source_id"],
                     "source_sha256": issue["sha256"], "engine": engine,
                     "output_relative": path.relative_to(root).as_posix()}
            try:
                if path.exists():
                    existing = json.loads(path.read_text(encoding="utf8"))
                    if existing.get("sha256", existing.get("source_sha256")) != issue["sha256"]:
                        raise ValueError("existing artifact source mismatch")
                    if existing.get("page_id") != item["page_id"]:
                        raise ValueError("existing artifact page mismatch")
                    artifact = existing
                    entry["status"] = "reused"
                else:
                    artifact = ocr_one(root, issue, page) if engine == "tesseract" else rapid_one(root, issue, page)
                    save_json(path, artifact)  # create-only; never overwrite competing OCR
                    entry["status"] = "created"
                entry["elapsed_wall_seconds"] = round(time.monotonic()-t0, 3)
                entry["extracted_characters"] = len(artifact["text"])
                entry["region_count"] = len(artifact.get("words", artifact.get("regions", [])))
                entry["human_reference_exists"] = False
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = type(e).__name__ + ": " + str(e)[:200]
            results.append(entry)
            print(json.dumps(entry, sort_keys=True), flush=True)
    save_jsonl(dest / "interior_ocr_results.jsonl", results)
    stats = {
        "schema_version": SCHEMA, "source_run": source_run, "new_run": out_id,
        "pages_selected": len(selection),
        "issues_selected": len({r["source_id"] for r in selection}),
        "publication_counts": dict(collections.Counter(r["publication"] for r in selection)),
        "engines": list(engines), "completed_artifacts": sum(r["status"] in ("created","reused") for r in results),
        "failed_artifacts": sum(r["status"] == "failed" for r in results),
        "source_hashes_reverified": len(hashes_verified),
        "manual_gold_count": 0, "accuracy": "unmeasured",
        "source_rights": "not_cleared", "model_training": "not_authorized",
    }
    save_json(dest / "interior_summary.json", stats)
    save_jsonl(dest / "manual_review_assignments.jsonl", [
        {**x, "human_reviewer": None, "gold_reference_text": None,
         "review_status": "pending_human_reference", "review_page_type": None,
         "review_reading_order": None, "review_exact_cheat_codes": None,
         "review_ad_editorial": None, "review_sensitive_material": None}
        for x in selection])
    print(json.dumps({"summary":stats,"path":str(dest/"interior_summary.json")},indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", required=True, type=Path)
    ap.add_argument("--source-run", default="20261011T1644Z_audit3")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--engines", default="tesseract,rapidocr", choices=("tesseract,rapidocr","tesseract","rapidocr"))
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()
    root = args.private_root.resolve()
    issues = load_jsonl(root / "derived_ocr" / "runs" / args.source_run / "issues.jsonl")
    if args.select_only:
        print(json.dumps(packet(issues), indent=2))
    else:
        batch(root, args.source_run, args.run_id, args.engines.split(","))


if __name__ == "__main__":
    main()
