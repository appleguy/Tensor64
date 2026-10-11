#!/usr/bin/env python3
"""CPU-only RapidOCR comparison against private Tesseract pilot, no accuracy claims."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import pathlib
import tempfile
import time

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, save_jsonl


def compare(root, audit, limit=4):
    from PIL import Image
    from rapidocr_onnxruntime import RapidOCR
    from onnxruntime import get_available_providers
    import numpy as np
    engine = RapidOCR(det_use_cuda=False, rec_use_cuda=False, cls_use_cuda=False)
    if limit < 1 or limit > 20:
        raise ValueError("bounded comparison limit must be 1..20")
    pilot = json.loads((audit / "pilot.json").read_text())["selected"]
    issues = {x["sha256"]: x for x in load_jsonl(audit / "issues.jsonl")}
    results = []
    for x in pilot[:limit]:
        issue = issues[x["sha256"]]
        t0 = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="t64-mag-rapid-") as directory:
                img_path = extract_image(root, issue, 1, pathlib.Path(directory))
                with Image.open(img_path) as im:
                    im.load()
                    im.thumbnail((1800, 1800))
                    arr = np.array(im.convert("RGB"))
                parsed, _ = engine(arr, use_det=True, use_cls=True, use_rec=True)
                elapsed = round(time.monotonic() - t0, 3)
            regions = []
            for group in parsed or []:
                if len(group) < 3:
                    continue
                quad, text, conf = group[:3]
                regions.append({"quad": [[float(c) for c in point] for point in quad],
                                "text": text, "confidence": float(conf)})
            result = {
                "schema_version": "t64-retro-ocr-1",
                "sha256": issue["sha256"], "source_id": issue["source_id"],
                "ordinal_1based": 1,
                "page_id": issue["source_id"] + "@" + issue["sha256"][:16] + ":p0001",
                "engine": "rapidocr-onnxruntime",
                "engine_package_version": importlib.metadata.version("rapidocr-onnxruntime"),
                "runtime_package_version": importlib.metadata.version("onnxruntime"),
                "execution": "CPU only, one image at a time",
                "available_providers": get_available_providers(),
                "elapsed_s": elapsed, "regions": regions,
                "text": "\n".join(r["text"] for r in regions),
                "human_reviewed": False,
                "rights": "not_cleared",
            }
            save_json(root / "derived_ocr" / issue["sha256"] / "ocr" / "p0001-rapidocr.json", result)
            baseline = root / "derived_ocr" / issue["sha256"] / "ocr" / "p0001-tesseract.json"
            tess = json.loads(baseline.read_text()) if baseline.exists() else {}
            rec = {
                "source_id": issue["source_id"], "sha256": issue["sha256"],
                "elapsed_seconds_rapidocr": elapsed,
                "rapidocr_regions": len(regions), "rapidocr_characters": len(result["text"]),
                "rapidocr_mean_confidence": sum(r["confidence"] for r in regions)/len(regions) if regions else None,
                "tesseract_word_count": tess.get("num_words"),
                "tesseract_characters": len(tess.get("text", "")),
                "word_error_rate": None, "character_error_rate": None,
                "accuracy_status": "unmeasured_no_human_ground_truth",
            }
        except Exception as e:
            rec = {"source_id": issue["source_id"], "sha256": issue["sha256"],
                   "error": type(e).__name__ + ": " + str(e)[:160]}
        results.append(rec)
        print(json.dumps(rec), flush=True)
    save_jsonl(audit / "rapidocr_benchmark.jsonl", results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", type=pathlib.Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()
    root = args.private_root.resolve()
    audit = root / "derived_ocr" / "runs" / args.run_id
    compare(root, audit, args.limit)


if __name__ == "__main__":
    main()
