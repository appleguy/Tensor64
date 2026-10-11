#!/usr/bin/env python3
"""Matched-raster CPU OCR comparison: same exact page pixels for both engines.

Tesseract and RapidOCR see one SHA-256-identified, 1800px-edge RGB image.
Private inputs are re-hashed; results retain page identity, coordinates and
version. Never overwrite earlier OCR or source scans.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import importlib.metadata
import json
import pathlib
import subprocess
import tempfile
import time

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, sha256


def normalize_page(root, issue, page, temp):
    from PIL import Image, ImageOps
    original = extract_image(root, issue, page, temp)
    with Image.open(original) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        source_geometry = list(im.size)
        im.thumbnail((1800, 1800))
        rgb = im.convert("RGB")
        rgb.save(temp / "matched.png")
        return {"source_geometry": source_geometry,
                "ocr_geometry": list(rgb.size),
                "render_sha256": sha256(temp / "matched.png"),
                "render_recipe": "PIL EXIF transpose, thumbnail 1800x1800 LANCZOS, RGB, PNG"}


def tess(matched, temp):
    out = subprocess.run(["tesseract", "matched.png", "stdout", "--psm", "3", "-l", "eng", "tsv"],
                         cwd=temp, capture_output=True, timeout=180, check=True)
    words = []
    for line in out.stdout.decode(errors="replace").splitlines()[1:]:
        parts=line.split("\t",11)
        if len(parts) != 12:
            continue
        try:
            if int(parts[0]) != 5 or not parts[11].strip():
                continue
            words.append({"block": int(parts[2]), "paragraph": int(parts[3]),
                          "line": int(parts[4]), "word": int(parts[5]),
                          "box_xywh": [int(v) for v in parts[6:10]],
                          "confidence": float(parts[10]), "text": parts[11]})
        except ValueError:
            continue
    return {"engine": "tesseract1800", "engine_version": "5.5.3",
            "psm": 3, "words": words, "text": " ".join(w["text"] for w in words),
            "geometry": matched, "reading_order_validated": False,
            "confidence_calibrated": False}


def rapid(matched, temp, engine):
    import numpy as np
    from PIL import Image
    with Image.open(temp/"matched.png") as im:
        arr=np.asarray(im.convert("RGB"))
    blocks, _=engine(arr, use_det=True, use_cls=True, use_rec=True)
    regions=[]
    for block in blocks or []:
        if len(block)<3:
            continue
        quad, text, confidence=block[:3]
        regions.append({"quad_xy": [[float(z) for z in point] for point in quad],
                        "text": text, "confidence": float(confidence)})
    return {"engine": "rapidocr1800", "engine_version": importlib.metadata.version("rapidocr-onnxruntime"),
            "onnxruntime_version": importlib.metadata.version("onnxruntime"),
            "regions": regions, "text": "\n".join(r["text"] for r in regions),
            "geometry": matched, "reading_order_validated": False,
            "confidence_calibrated": False}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=pathlib.Path,required=True)
    ap.add_argument("--packet-run",required=True)
    ap.add_argument("--audit-run",default="20261011T1644Z_audit3")
    args=ap.parse_args()
    root=args.private_root.resolve()
    packet=root/"derived_ocr"/"runs"/args.packet_run
    output=packet/"matched_raster_results.jsonl"
    if output.exists():
        raise ValueError("results already exist; use new run")
    entries=load_jsonl(packet/"interior_packet.jsonl")
    audit=root/"derived_ocr"/"runs"/args.audit_run
    source={i["sha256"]:i for i in load_jsonl(audit/"issues.jsonl")}
    from rapidocr_onnxruntime import RapidOCR
    engine=RapidOCR(det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False)
    verified=set()
    results=[]
    for row in entries:
        issue=source[row["source_sha256"]]
        filename=root/"raw"/issue["raw_relative"]
        if filename.is_symlink():
            raise ValueError("source symlink refused")
        if issue["sha256"] not in verified:
            before=filename.stat()
            h=sha256(filename)
            after=filename.stat()
            if h!=issue["sha256"] or before.st_mtime_ns!=after.st_mtime_ns or before.st_size!=after.st_size:
                raise ValueError("original scan content changed")
            verified.add(h)
        page=row["ordinal_1based"]
        record={"page_id":row["page_id"],"source_id":row["source_id"],
                "source_sha256":row["source_sha256"],"ordinal_1based":page,
                "rights":"not_cleared","human_gold_available":False}
        try:
            with tempfile.TemporaryDirectory(prefix="t64-retro-shared-raster-") as folder:
                temp=pathlib.Path(folder)
                geometry=normalize_page(root,issue,page,temp)
                for name,fn in (("tesseract1800",lambda: tess(geometry,temp)),
                                ("rapidocr1800",lambda: rapid(geometry,temp,engine))):
                    target=root/"derived_ocr"/issue["sha256"]/"ocr"/(
                        "p"+str(page).zfill(4)+"-"+name+".json")
                    t0=time.monotonic()
                    if target.exists():
                        obj=json.loads(target.read_text())
                        if obj["geometry"]["render_sha256"] != geometry["render_sha256"]:
                            raise ValueError("existing raster digest mismatch")
                        action="reused"
                    else:
                        obj=fn()
                        obj.update({"source_sha256":issue["sha256"],
                                    "source_id":issue["source_id"],
                                    "source_bytes":issue["byte_length"],
                                    "page_id":row["page_id"],
                                    "page_ordinal_1based":page,
                                    "training_rights":"not_cleared",
                                    "manual_gold":False})
                        save_json(target,obj)
                        action="created"
                    record[name]={"status":action,"chars":len(obj["text"]),
                                  "elapsed_seconds":round(time.monotonic()-t0,3),
                                  "render_sha256":geometry["render_sha256"],
                                  "relative_path":target.relative_to(root).as_posix()}
            record["matched_input_sha256_equal"]=(record["rapidocr1800"]["render_sha256"]==
                                                  record["tesseract1800"]["render_sha256"])
            record["status"]="ok"
        except Exception as e:
            record["status"]="failed"
            record["error"]=type(e).__name__+": "+str(e)[:200]
        results.append(record)
        print(json.dumps({"page_id":record["page_id"],"status":record["status"],
                          "matched":record.get("matched_input_sha256_equal")}),flush=True)
    output.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in results))
    summary={"schema":"t64-retro-matched-raster-v1","pages":len(results),
             "matched_pages":sum(r.get("matched_input_sha256_equal",False) for r in results),
             "failed_pages":sum(r["status"]!="ok" for r in results),
             "source_scans_reverified":len(verified),
             "accuracy":"not measured without human gold",
             "rights":"not_cleared"}
    save_json(packet/"matched_raster_summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
