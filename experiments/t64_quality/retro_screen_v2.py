#!/usr/bin/env python3
"""Screen normalized retro scrapes into G-pipeline screened format.

Applies policy_screen_pretrain_v1 rules and G1 screening semantics:
- English prose only (reject code, math, non-English)
- Refusals excluded, persona markers flagged only
- Provenance preserved in meta (origin, rights_note, license, etc.)
- MinHash signature computed (14 ints)
- Emits {stem}.jsonl and {stem}.counts.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
import time
import unicodedata
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import policy_screen_pretrain_v1 as PS
import g1_screen_v1 as G1

PERSONA = G1.PERSONA
REFUSAL = G1.REFUSAL
SCREEN_VARIANT = G1.SCREEN_VARIANT
POLICY_VERSION = PS.RULE_VERSION


def clean_text(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    return unicodedata.normalize("NFC", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def screen_row(
    row_idx: int,
    raw_row: dict[str, Any],
    shard_name: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Screens a single input row. Returns (screened_record | None, rejection_reasons)."""
    raw_text = raw_row.get("text")
    group = raw_row.get("source_group")
    rid = raw_row.get("id")
    if not raw_text or not group or not rid or not isinstance(raw_text, str):
        return None, ["rejected_structure_quality"]

    text = clean_text(raw_text)
    if not text:
        return None, ["rejected_structure_quality"]

    # 1. Check policy screen (math, code, non-English)
    feat = PS.features(text)
    policy_reasons = PS.reasons(feat)
    if policy_reasons:
        return None, [f"reason:{r}" for r in policy_reasons]

    # 2. Check refusal text
    if REFUSAL.search(text):
        return None, ["refusal_marker"]

    # 3. Check persona marker (flag only, owner 2026-10-18)
    persona_marker = bool(PERSONA.search(text))

    # 4. MinHash signature
    sig = G1.signature(text)
    if not sig:
        return None, ["too_short_for_sig"]

    # 5. Build screened record
    doc_id = str(rid)
    if doc_id.startswith("normalized_g1_v1:"):
        full_id = doc_id
    else:
        full_id = f"normalized_g1_v1:{doc_id}"

    in_meta = raw_row.get("meta")
    if not isinstance(in_meta, dict):
        in_meta = {}

    origin = raw_row.get("origin") or in_meta.get("origin_url") or in_meta.get("origin")
    rights_note = raw_row.get("rights_note") or in_meta.get("rights_note")
    license_str = in_meta.get("license") or "unspecified"

    meta: dict[str, Any] = {
        "shard": shard_name,
        "row": row_idx,
        "policy_version": POLICY_VERSION,
        "screen_variant": SCREEN_VARIANT,
        "persona_marker": persona_marker,
        "origin": origin,
        "origin_url": origin,
        "rights_note": rights_note,
        "license": license_str,
    }
    # Carry forward extra metadata fields
    for k, v in in_meta.items():
        if k not in meta and v is not None:
            meta[k] = v

    record = {
        "text": text,
        "id": full_id,
        "source_group": group,
        "sig": sig,
        "n_chars": len(text),
        "meta": meta,
    }
    return record, []


def _process_chunk(chunk_args: tuple[list[tuple[int, str]], str]) -> tuple[list[str], Counter[str]]:
    chunk_rows, shard_name = chunk_args
    output_lines: list[str] = []
    counts: Counter[str] = Counter()

    for row_idx, line in chunk_rows:
        counts["examined"] += 1
        if not line.strip():
            counts["rejected_structure_quality"] += 1
            continue
        try:
            row = json.loads(line)
        except Exception:
            counts["rejected_structure_quality"] += 1
            continue
        if not isinstance(row, dict):
            counts["rejected_structure_quality"] += 1
            continue

        record, reasons = screen_row(row_idx, row, shard_name)
        if record is not None:
            counts["kept"] += 1
            output_lines.append(json.dumps(record, ensure_ascii=False))
        else:
            for r in reasons:
                counts[r] += 1
            if any(r.startswith("reason:") for r in reasons):
                counts["policy_excluded"] += 1

    return output_lines, counts


def screen_file(
    input_path: Path,
    out_dir: Path,
    stem: str | None = None,
    workers: int = 8,
    limit: int | None = None,
    chunk_size: int = 300,
) -> tuple[Path, Path, dict[str, Any]]:
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if stem is None:
        stem = input_path.parent.name if input_path.stem == "normalized" else input_path.stem

    shard_name = f"{stem}.jsonl"
    dest = out_dir / shard_name
    cj = out_dir / f"{stem}.counts.json"
    dest_tmp = dest.with_suffix(".jsonl.tmp")

    tot: Counter[str] = Counter()
    t0 = time.time()

    def row_generator():
        with input_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                if limit and idx > limit:
                    break
                yield idx, line

    def chunk_generator():
        buf = []
        for item in row_generator():
            buf.append(item)
            if len(buf) >= chunk_size:
                yield buf, shard_name
                buf = []
        if buf:
            yield buf, shard_name

    with mp.Pool(workers) as pool, dest_tmp.open("w", encoding="utf-8") as out_f:
        for output_lines, chunk_counts in pool.imap(_process_chunk, chunk_generator(), chunksize=1):
            tot.update(chunk_counts)
            for line in output_lines:
                out_f.write(line + "\n")
            if tot["examined"] % 30000 < chunk_size:
                print(f"[{stem}] examined: {tot['examined']} kept: {tot['kept']} ({time.time() - t0:.1f}s)", flush=True)

    dest_tmp.replace(dest)

    elapsed = time.time() - t0
    reject_counts: dict[str, int] = {}
    for k, v in tot.items():
        if k in ("examined", "kept", "policy_excluded"):
            continue
        clean_k = k[len("reason:"):] if k.startswith("reason:") else k
        reject_counts[clean_k] = reject_counts.get(clean_k, 0) + v

    counts_doc = {
        "shard": shard_name,
        "input_path": str(input_path),
        "output_path": str(dest),
        "rows_in": tot["examined"],
        "rows_out": tot["kept"],
        "keep_rate": tot["kept"] / max(1, tot["examined"]),
        "policy_version": POLICY_VERSION,
        "screen_variant": SCREEN_VARIANT,
        "seconds": elapsed,
        "reject_counts": reject_counts,
        "counts": dict(tot),
    }

    cj_tmp = cj.with_suffix(".counts.json.tmp")
    cj_tmp.write_text(json.dumps(counts_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cj_tmp.replace(cj)

    print(f"[{stem}] Finished: {tot['examined']} in, {tot['kept']} kept ({counts_doc['keep_rate']:.1%}) in {elapsed:.1f}s", flush=True)
    return dest, cj, counts_doc


def sample_kept_rows(jsonl_path: Path, count: int = 10) -> list[dict[str, Any]]:
    """Sample count rows evenly and deterministically from a screened jsonl file."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)
    if total_lines == 0:
        return []
    if total_lines <= count:
        indices = set(range(total_lines))
    else:
        step = total_lines / count
        indices = {int(i * step) for i in range(count)}

    sampled = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx in indices:
                sampled.append(json.loads(line))
                if len(sampled) >= count:
                    break
    return sampled


def write_readme(out_dir: Path, counts_list: list[dict[str, Any]]) -> Path:
    readme_path = out_dir / "README.md"
    lines = [
        "# Retro Scrape Screened Corpus (G-Pipeline Format)",
        "",
        "## Overview",
        "Screened retro scrape datasets from GameFAQs guides and Textfiles collections into standard G-pipeline JSONL format.",
        f"Screening policy: `{POLICY_VERSION}` (`{SCREEN_VARIANT}`).",
        "",
        "## Shard Summary",
        "",
        "| Shard | Rows In | Rows Out | Keep Rate | Seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in counts_list:
        lines.append(
            f"| `{c['shard']}` | {c['rows_in']:,} | {c['rows_out']:,} | {c['keep_rate']:.1%} | {c['seconds']:.1f}s |"
        )
    lines.extend([
        "",
        "## Rejection Reasons Breakdown",
        "",
    ])
    for c in counts_list:
        lines.append(f"### `{c['shard']}`")
        lines.append("")
        lines.append("| Reject Category | Count |")
        lines.append("|---|---:|")
        for k, v in sorted(c.get("reject_counts", {}).items(), key=lambda x: -x[1]):
            lines.append(f"| `{k}` | {v:,} |")
        lines.append("")

    lines.extend([
        "## Record Schema",
        "Each output row is a JSON object with:",
        "- `text`: NFC normalized, screened English prose text",
        "- `id`: `normalized_g1_v1:<source>:<doc_id>`",
        "- `source_group`: `retro_gamefaqs` or `retro_textfiles`",
        "- `sig`: 14-integer MinHash signature array",
        "- `n_chars`: character count of screened text",
        "- `meta`: provenance dict including `shard`, `row`, `policy_version`, `screen_variant`, `persona_marker`, `origin`, `origin_url`, `rights_note`, `license`, and original scrape metadata.",
        "",
    ])
    readme_path.write_text("\n".join(lines), encoding="utf-8")
    return readme_path


def main():
    parser = argparse.ArgumentParser(description="Screen normalized retro scrape into G-pipeline screened format.")
    parser.add_argument("--work-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Data/retro_work"),
                        help="Root working directory on NVM containing inputs/ and screened/")
    parser.add_argument("--input", type=Path, help="Specific input normalized.jsonl file to screen")
    parser.add_argument("--out-dir", type=Path, help="Output directory for screened files")
    parser.add_argument("--stem", type=str, help="Output stem name (e.g. gamefaqs or textfiles)")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes")
    parser.add_argument("--limit", type=int, default=None, help="Row limit for testing")
    args = parser.parse_args()

    if args.input:
        out_dir = args.out_dir or (args.work_dir / "screened")
        screen_file(args.input, out_dir, stem=args.stem, workers=args.workers, limit=args.limit)
        return

    # Screen both gamefaqs and textfiles under work-dir
    work_dir = args.work_dir
    inputs_dir = work_dir / "inputs"
    out_dir = work_dir / "screened"
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        ("gamefaqs", inputs_dir / "gamefaqs" / "normalized.jsonl"),
        ("textfiles", inputs_dir / "textfiles" / "normalized.jsonl"),
    ]

    all_counts = []
    for stem, in_path in sources:
        if not in_path.is_file():
            print(f"Error: input file not found: {in_path}", file=sys.stderr)
            sys.exit(1)
        print(f"=== Screening {stem} from {in_path} ===")
        _, _, counts = screen_file(in_path, out_dir, stem=stem, workers=args.workers, limit=args.limit)
        all_counts.append(counts)

    readme_path = write_readme(out_dir, all_counts)
    print(f"Wrote {readme_path}")


if __name__ == "__main__":
    main()
