#!/usr/bin/env python3
"""Read-only, sampled image quality and cover-resolution probe for retro magazines."""
from __future__ import annotations
import argparse
import collections
import io
import json
import pathlib
import re
import subprocess
import tempfile
import zipfile

from retro_ocr_pipeline import image_names, load_jsonl, save_jsonl, sha256


def pdf_cover_metrics(path):
    call = subprocess.run(["pdfimages", "-f", "1", "-l", "1", "-list", str(path)],
                          capture_output=True, timeout=75, check=True)
    images = []
    for l in call.stdout.decode(errors="replace").splitlines()[2:]:
        vals = l.split()
        if len(vals) < 16 or not vals[0].isdigit() or vals[2] != "image":
            continue
        try:
            images.append({"width": int(vals[3]), "height": int(vals[4]),
                           "x_ppi": int(vals[12]), "y_ppi": int(vals[13]),
                           "encoding": vals[8], "object_id": vals[10]})
        except (ValueError, IndexError):
            pass
    return max(images, key=lambda x: x["width"] * x["height"]) if images else None


def archive_cover_metrics(path):
    from PIL import Image
    names, members = image_names(path, path.suffix.lower())
    if not names:
        return None, []
    name = names[0][0]
    if path.suffix.lower() in (".cbz", ".zip"):
        with zipfile.ZipFile(path) as z:
            data = z.read(name)
            seen, duplicates = {}, []
            for m in z.infolist():
                if pathlib.PurePosixPath(m.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}:
                    continue
                key = (m.file_size, m.CRC)
                if key in seen:
                    duplicates.append([seen[key], m.filename])
                seen[key] = m.filename
    else:
        if name.startswith("-"):
            return None, []
        data = subprocess.run(["bsdtar", "-xOf", str(path), name], capture_output=True,
                              timeout=90, check=True).stdout
        duplicates = []
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        mode = im.mode
    return {"width": w, "height": h, "x_ppi": None, "y_ppi": None,
            "mode": mode, "first_member": name, "source_archive_members": members}, duplicates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", type=pathlib.Path, required=True)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    root = args.private_root.resolve()
    run_dir = root / "derived_ocr" / "runs" / args.run_id
    issues = load_jsonl(run_dir / "issues.jsonl")
    out = []
    for x in issues:
        try:
            p = root / "raw" / x["raw_relative"]
            if p.is_symlink() or p.stat().st_size != x["byte_length"]:
                raise ValueError("scan changed: source is not stable")
            if x["container"] == "pdf":
                m = pdf_cover_metrics(p)
                duplicate_candidates = []
            else:
                m, duplicate_candidates = archive_cover_metrics(p)
            shorter = min(m["width"], m["height"]) if m else 0
            rank = ("high_sampled_resolution" if shorter >= 1800 else
                    "medium_sampled_resolution" if shorter >= 1000 else
                    "low_sampled_resolution" if shorter else "unknown")
            out.append({"source_id": x["source_id"], "sha256": x["sha256"],
                        "sample_page_ordinal": 1, "largest_page1_raster": m,
                        "sampled_resolution_rank": rank,
                        "possible_duplicate_archive_entries": duplicate_candidates,
                        "verified_no_duplicate_pages": False,
                        "cover_confirmed_human": False,
                        "sampling_scope": "page 1 only; PDF embedded image objects or first CBZ/CBR member",
                        "rights": "not_cleared"})
        except Exception as e:
            out.append({"source_id": x["source_id"], "sha256": x["sha256"],
                        "error": type(e).__name__ + ": " + str(e)[:160],
                        "sampled_resolution_rank": "failed"})
    save_jsonl(run_dir / "resolution_sample_v2.jsonl", out)
    print(json.dumps({"issues_sampled": len(out), "failures": sum("error" in x for x in out),
                      "ranks": dict(collections.Counter(x["sampled_resolution_rank"] for x in out))}))


if __name__ == "__main__":
    main()
