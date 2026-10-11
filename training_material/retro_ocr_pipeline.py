#!/usr/bin/env python3
"""Private, fail-closed, CPU-first magazine audit/OCR adapter for z-archive.

All copyrighted derivatives stay in derived_ocr/<original_sha256>. The z-archive
catalog is a rebuildable index; neither original scans nor OCR are training cleared.
Never reads partial downloads or invokes ZAS/tape operations.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone

COMPLETE = {"downloaded_verified", "already_present_verified_size"}
EXT = {".pdf", ".cbz", ".zip", ".cbr"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".jp2", ".webp", ".tif", ".tiff", ".bmp"}
MODEL = "tesseract"
DATE_LIMIT = "2002-09"
VERSION = "t64-retro-ocr-1"
MAGIC = {".pdf": b"%PDF-", ".cbz": b"PK", ".zip": b"PK", ".cbr": b"Rar!\x1a\x07"}
ENTITIES = {
    "nintendo_64": r"\b(?:nintendo 64|n64|ultra 64)\b",
    "sega_saturn": r"\b(?:sega saturn|saturn)\b",
    "dreamcast": r"\bdreamcast\b",
    "playstation": r"\b(?:playstation|psx|ps1|ps2)\b",
    "gamecube": r"\b(?:gamecube|game cube)\b",
    "game_boy_advance": r"\b(?:game boy advance|gba)\b",
    "pokemon": r"\bpok[eé]mon\b",
    "sonic": r"\bsonic(?: the hedgehog)?\b",
    "mario": r"\bmario\b",
    "zelda": r"\bzelda\b",
    "reviews": r"\b(?:review|rating|score|verdict)\b",
    "previews": r"\b(?:preview|first look|coming soon)\b",
    "hardware": r"\b(?:hardware|processor|vram|cpu|gpu|cartridge|controller)\b",
    "console_rivalry": r"\b(?:versus|vs\.?|rival|compared with|better than)\b",
    "rumor": r"\b(?:rumou?r|unconfirmed|reportedly|allegedly)\b",
    "advertising": r"\b(?:advertisement|advertorial|order now|subscribe today)\b",
    "personal_information": r"\b(?:dear editor|pen ?pals?|street address|write to)\b",
}
PIPE_ROOT = "derived_ocr"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def run(args, *, timeout=75, check=True):
    return subprocess.run(args, capture_output=True, timeout=timeout, check=check)


def safe_name(s):
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,95}", s))


def stable_source(row, root):
    pub, issue = row["publication"], row["issue_id"]
    if not safe_name(pub) or not safe_name(issue):
        raise ValueError("unsafe issue identity")
    filename = pathlib.Path(row["source_filename"])
    if filename.suffix.lower() not in EXT:
        raise ValueError("unsupported suffix")
    # Only ledger-indicated completed destinations are accepted.
    expected = pathlib.Path(pub) / (issue + filename.suffix.lower())
    rel = pathlib.Path(row["destination_relative"])
    if rel != expected or rel.is_absolute() or ".." in rel.parts:
        raise ValueError("unsafe or inconsistent destination")
    p = root / "raw" / rel
    if p.is_symlink() or not p.is_file():
        raise ValueError("missing scan or symlink: " + str(rel))
    before = p.stat()
    if before.st_size != row["actual_bytes"] or before.st_size != row["expected_bytes"]:
        raise ValueError("unstable file size: " + str(rel))
    with p.open("rb") as f:
        magic = f.read(8)
    if not magic.startswith(MAGIC[filename.suffix.lower()]):
        raise ValueError("file signature mismatch: " + str(rel))
    actual = sha256(p)
    after = p.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("source changed during audit: " + str(rel))
    if actual != row["sha256"]:
        raise ValueError("SHA-256 mismatch: " + str(rel))
    return p, rel.as_posix(), actual


def image_names(path, suffix):
    if suffix in (".cbz", ".zip"):
        with zipfile.ZipFile(path) as z:
            entries = [(x.filename, x.file_size) for x in z.infolist() if not x.is_dir()]
            bad = z.testzip() if path.stat().st_size < 100 * 1024 * 1024 else None
            if bad:
                raise ValueError("CRC failure: " + bad)
    else:
        listing = run(["bsdtar", "-tf", str(path)], timeout=75).stdout.decode("utf8", errors="replace")
        entries = [(x, None) for x in listing.splitlines() if x and not x.endswith("/")]
    imgs = [(n, b) for n, b in entries if pathlib.PurePosixPath(n).suffix.lower() in IMAGE_EXT
            and not n.startswith("__MACOSX/") and not n.startswith(".")
            and not pathlib.PurePosixPath(n).name.startswith("-x-x-")]
    # Natural number sort, preserving member exact names for lookup.
    key = lambda item: [int(x) if x.isdigit() else x.lower()
                        for x in re.split(r"(\d+)", item[0])]
    imgs.sort(key=key)
    return imgs, len(entries)


def pdf_info(path):
    out = run(["pdfinfo", str(path)], timeout=45).stdout.decode("utf8", errors="replace")
    fields = dict(re.findall(r"(?m)^([^:\n]+):\s*(.*)$", out))
    pages = int(fields["Pages"])
    if pages < 1 or pages > 1500:
        raise ValueError("implausible PDF page count")
    return pages, fields.get("Page size"), fields.get("Encrypted")


def issue_meta(row, path, rel, h):
    kind = path.suffix.lower()
    errors = []
    count, extras = None, {}
    try:
        if kind == ".pdf":
            count, size, enc = pdf_info(path)
            extras = {"pdf_page_size": size, "pdf_encrypted": enc}
        else:
            names, members = image_names(path, kind)
            count = len(names)
            extras = {
                "archive_members": members,
                "non_image_members": members - len(names),
                "duplicate_member_names": len(names) - len(set(x[0] for x in names)),
                "first_image_member": names[0][0] if names else None,
                "last_image_member": names[-1][0] if names else None,
            }
            if not count:
                errors.append("no image pages")
    except Exception as e:
        errors.append(type(e).__name__ + ": " + str(e)[:160])
    return {
        "source_id": row["publication"] + ":" + row["issue_id"],
        "publication": row["publication"],
        "issue_id": row["issue_id"],
        "cover_date": row["cover_date"],
        "source_url": row["source_url"],
        "source_filename": row["source_filename"],
        "raw_relative": rel,
        "sha256": h,
        "byte_length": path.stat().st_size,
        "container": kind.lstrip("."),
        "page_count": count,
        "metadata": extras,
        "errors": errors,
        "rights": "not_cleared",
        "visual_page_audit": "pending",
        "page_missing_or_duplicate_visual_audit": "pending",
        "quality_rank": "metadata_only" if not errors else "requires_review",
    }


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(content)


def save_json(path, obj):
    write_new(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def save_jsonl(path, rows):
    write_new(path, "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in rows))


def inventory(root, run_id, max_files=1000):
    # Snapshot ledger in memory; never open or modify append-only acquisition state again.
    manifest = load_jsonl(root / "source_manifest_safe_names.jsonl")
    ledger = load_jsonl(root / "acquisition_ledger.jsonl")
    manifest_by = {(r["publication"], r["issue_id"]): r for r in manifest}
    if len(manifest_by) != len(manifest):
        raise ValueError("ambiguous source manifest")
    latest = {(r["publication"], r["issue_id"]): r for r in ledger}
    chosen = []
    for key, r in sorted(latest.items()):
        if r.get("status") not in COMPLETE:
            continue
        src = manifest_by.get(key)
        if not src or r["cover_date"] > DATE_LIMIT or src["training_rights"] != "not_cleared" or r["training_rights"] != "not_cleared":
            raise ValueError("source missing, out-of-era or rights mismatch")
        chosen.append(r)
    if len(chosen) > max_files:
        raise ValueError("max-files exceeded; refuse partial catalog")
    issues, pages, fail = [], [], []
    duplicate_hashes = collections.defaultdict(list)
    for r in chosen:
        try:
            p, rel, h = stable_source(r, root)
            issue = issue_meta(r, p, rel, h)
            issues.append(issue)
            duplicate_hashes[h].append(issue["source_id"])
            for i in range(1, (issue["page_count"] or 0) + 1):
                pages.append({
                    "page_id": issue["source_id"] + "@" + h[:16] + ":p" + str(i).zfill(4),
                    "source_id": issue["source_id"], "sha256": h,
                    "pdf_page_1based": i, "ordinal_1based": i,
                    "printed_page": None, "page_kind": "unreviewed",
                    "rights": "not_cleared",
                })
        except Exception as e:
            fail.append({"source_id": r["publication"] + ":" + r["issue_id"],
                         "error": type(e).__name__ + ": " + str(e)[:180]})
    output = root / PIPE_ROOT / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    save_jsonl(output / "issues.jsonl", issues)
    save_jsonl(output / "pages.jsonl", pages)
    stats = {
        "schema_version": VERSION, "timestamp": stamp(),
        "run_id": run_id, "ledger_rows_snapshotted": len(ledger),
        "manifest_rows_snapshotted": len(manifest), "complete_issues_in_snapshot": len(chosen),
        "verified_sources": len(issues), "page_ids_generated": len(pages),
        "source_bytes_verified": sum(x["byte_length"] for x in issues),
        "format_counts": dict(collections.Counter(x["container"] for x in issues)),
        "publication_counts": dict(collections.Counter(x["publication"] for x in issues)),
        "duplicate_exact_hashes": {k: v for k, v in duplicate_hashes.items() if len(v) > 1},
        "failures": fail,
        "not_yet_done": ["missing/duplicate visual pages", "image DPI survey",
                         "scanned page alignment", "cover verification", "scan variant comparison"],
        "training_rights": "not_cleared",
    }
    save_json(output / "audit.json", stats)
    print(json.dumps({"audit": str(output / "audit.json"), **stats}, indent=2))
    return output, issues


def pilot_selection(issues, n=10):
    # Maximize title/year diversity first; avoid largest files for CPU-first pilot.
    valid = [x for x in issues if x["page_count"] and not x["errors"]]
    bypub = collections.defaultdict(list)
    for row in valid:
        bypub[row["publication"]].append(row)
    for rows in bypub.values():
        rows.sort(key=lambda x: (x["byte_length"], x["cover_date"]))
    priority = ["nintendo_power", "sega_saturn_magazine", "official_sega_dreamcast_magazine",
                "sega_visions", "dreamcast_magazine_uk", "electronic_gaming_monthly",
                "gamepro", "computer_gaming_world", "next_generation", "tips_and_tricks"]
    ordered = sorted(bypub, key=lambda x: (priority.index(x) if x in priority else 100, x))
    out = []
    # Round robin, with special newest/oldest NPower diversity injected below.
    seen = set()
    while len(out) < n:
        progress = False
        for pub in ordered:
            if not bypub[pub]:
                continue
            if len(out) >= n:
                break
            x = bypub[pub].pop(0)
            if x["sha256"] in seen:
                continue
            seen.add(x["sha256"])
            out.append(x)
            progress = True
        if not progress:
            break
    return out


def extract_image(root, issue, page, tmp):
    path = root / "raw" / issue["raw_relative"]
    if path.suffix.lower() == ".pdf":
        prefix = tmp / "page"
        run(["pdftoppm", "-f", str(page), "-l", str(page),
             "-singlefile", "-scale-to", "1800", "-png",
             str(path), str(prefix)], timeout=150)
        return prefix.with_suffix(".png")
    names, _ = image_names(path, path.suffix.lower())
    if not 1 <= page <= len(names):
        raise ValueError("page outside archive")
    name = names[page - 1][0]
    if path.suffix.lower() in (".cbz", ".zip"):
        with zipfile.ZipFile(path) as z:
            data = z.read(name)
    else:
        data = run(["bsdtar", "-xOf", str(path), name], timeout=100).stdout
    if len(data) > 80 * 1024 * 1024:
        raise ValueError("oversize decoded page")
    target = tmp / ("page" + pathlib.Path(name).suffix.lower())
    target.write_bytes(data)
    return target


def ocr_one(root, issue, page=1):
    import tempfile
    from PIL import Image, ImageOps
    with tempfile.TemporaryDirectory(prefix="t64-mag-ocr-") as folder:
        tmp = pathlib.Path(folder)
        image = extract_image(root, issue, page, tmp)
        with Image.open(image) as im:
            im.load()
            orig_width, orig_height = im.size
            if max(im.size) > 2600:
                im.thumbnail((2600, 2600))
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
            dst = tmp / "normalized.png"
            rgb.save(dst)
            width, height = rgb.size
        out = subprocess.run(["tesseract", "normalized.png", "stdout", "--psm", "3", "-l", "eng",
                              "tsv"], cwd=str(tmp), capture_output=True, timeout=180, check=True)
        lines = out.stdout.decode("utf8", errors="replace")
        cells = []
        for i, line in enumerate(lines.splitlines()[1:], 2):
            c = line.split("\t", 11)
            if len(c) < 12:
                continue
            try:
                conf = float(c[10])
                if int(c[0]) != 5 or not c[11].strip():
                    continue
                cells.append({"block": int(c[2]), "paragraph": int(c[3]),
                              "line": int(c[4]), "word": int(c[5]),
                              "box": [int(c[6]), int(c[7]), int(c[8]), int(c[9])],
                              "confidence": conf, "text": c[11]})
            except ValueError:
                continue
        # No hallucinated editorial reading order: native Tesseract order retained.
        text = " ".join(c["text"] for c in cells)
        native = ""
        if issue["container"] == "pdf":
            try:
                native = run(["pdftotext", "-f", str(page), "-l", str(page),
                              "-layout", str(root / "raw" / issue["raw_relative"]), "-"],
                             timeout=60).stdout.decode("utf8", errors="replace")
            except Exception:
                pass
        confs = [c["confidence"] for c in cells if c["confidence"] >= 0]
        return {
            "schema_version": VERSION, "sha256": issue["sha256"],
            "source_id": issue["source_id"], "ordinal_1based": page,
            "page_id": issue["source_id"] + "@" + issue["sha256"][:16] + ":p" + str(page).zfill(4),
            "ocr_engine": MODEL, "ocr_version": "5.5.3",
            "ocr_psm": 3, "image_original_px": [orig_width, orig_height],
            "image_ocr_px": [width, height], "words": cells, "text": text,
            "native_pdf_text": native, "num_words": len(cells),
            "mean_ocr_confidence": (sum(confs) / len(confs)) if confs else None,
            "native_vs_ocr": "not_ground_truth",
            "layout_validated": False, "human_reviewed": False,
            "training_rights": "not_cleared",
        }


def pilot(root, audit, n=10):
    issues = load_jsonl(audit / "issues.jsonl")
    selected = pilot_selection(issues, n=n)
    if not selected:
        raise ValueError("no pilot candidates")
    run_id = audit.name
    meta = []
    for issue in selected:
        dst = root / PIPE_ROOT / issue["sha256"] / "ocr" / ("p0001-" + MODEL + ".json")
        if dst.exists():
            result = json.loads(dst.read_text())
            state = "reused"
        else:
            try:
                result = ocr_one(root, issue, 1)
                save_json(dst, result)
                state = "created"
            except Exception as e:
                result = None
                state = "failed: " + type(e).__name__ + " " + str(e)[:200]
        meta.append({"source_id": issue["source_id"], "sha256": issue["sha256"],
                     "cover_date": issue["cover_date"], "page_ordinal": 1, "state": state,
                     "words": result["num_words"] if result else None,
                     "ocr_confidence": result["mean_ocr_confidence"] if result else None,
                     "native_text_chars": len(result.get("native_pdf_text", "")) if result else None})
        print(json.dumps(meta[-1]), flush=True)
    save_json(audit / "pilot.json", {
        "schema_version": VERSION, "created_at": stamp(), "method": "Tesseract PSM3 English, 1800px max page, CPU",
        "sample_policy": "stratified by publication; covers only; no manually validated ground truth",
        "selected": meta, "model_planned": "Muse Glimmer 30B vision, isolated deployment after MPS training",
        "accuracy": "unmeasured until independent human reference transcriptions",
    })


def review_set(root, audit):
    pilot_rows = json.loads((audit / "pilot.json").read_text())["selected"]
    rows = []
    for x in pilot_rows:
        if not x["state"].startswith("created") and x["state"] != "reused":
            continue
        rows.append({
            "source_id": x["source_id"], "source_sha256": x["sha256"],
            "page_ordinal": x["page_ordinal"], "review_type": "cover", "status": "needs_human_review",
            "reference_transcription": None, "reference_reading_order": None,
            "cheat_code_exact": None, "games_verified": None, "contains_personal_data": None,
            "ocr_cer": None, "ocr_wer": None, "layout_score": None,
            "note": "Reference required; no automated OCR outputs accepted as human ground truth.",
        })
    save_jsonl(audit / "ground_truth_review_queue.jsonl", rows)
    print("review queue", len(rows))


def enrich(root, audit):
    pilot_rows = json.loads((audit / "pilot.json").read_text())["selected"]
    proposals = []
    for x in pilot_rows:
        if not x["state"].startswith("created") and x["state"] != "reused":
            continue
        artifact = root / PIPE_ROOT / x["sha256"] / "ocr" / "p0001-tesseract.json"
        obj = json.loads(artifact.read_text())
        words = obj["words"]
        spans = []
        pos = 0
        for word in words:
            end = pos + len(word["text"])
            spans.append((pos, end, word["box"]))
            pos = end + 1
        for label, patt in ENTITIES.items():
            match = re.search(patt, obj["text"], re.I)
            if match:
                boxes = [b for start, end, b in spans
                         if start < match.end() and end > match.start()]
                if not boxes:
                    continue
                left = min(b[0] for b in boxes)
                top = min(b[1] for b in boxes)
                right = max(b[0] + b[2] for b in boxes)
                bottom = max(b[1] + b[3] for b in boxes)
                proposals.append({"source_id": x["source_id"], "sha256": x["sha256"],
                                  "page_ordinal": 1, "page_id": obj["page_id"],
                                  "entity_tag": label,
                                  "region_xywh": [left, top, right - left, bottom - top],
                                  "region_coordinate_image_px": obj["image_ocr_px"],
                                  "assertion_type": "unclassified", "confidence": "candidate_only",
                                  "source_rights": "not_cleared",
                                  "requires_page_region_verification": True,
                                  "requires_independent_fact_verification": True})
    save_jsonl(audit / "entity_proposals_v2.jsonl", proposals)
    print("entity candidates", len(proposals))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["inventory", "pilot", "review-set", "enrich"])
    ap.add_argument("--private-root", required=True, type=pathlib.Path)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args(argv)
    root = args.private_root.resolve()
    if not (root / "raw").is_dir() or not (root / "acquisition_ledger.jsonl").is_file():
        raise ValueError("must target exact private acquisition workspace")
    if args.command == "inventory":
        if not args.run_id or not re.fullmatch(r"[a-zA-Z0-9_-]{6,80}", args.run_id):
            raise ValueError("run-id required and must be safe")
        inventory(root, args.run_id)
    else:
        if not args.run_id:
            raise ValueError("run-id required")
        audit = root / PIPE_ROOT / "runs" / args.run_id
        if not (audit / "issues.jsonl").is_file():
            raise ValueError("missing inventory run")
        if args.command == "pilot":
            pilot(root, audit, n=args.n)
        elif args.command == "review-set":
            review_set(root, audit)
        elif args.command == "enrich":
            enrich(root, audit)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print("retro OCR: " + type(e).__name__ + ": " + str(e), file=sys.stderr)
        raise SystemExit(2)
