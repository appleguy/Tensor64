#!/usr/bin/env python3
"""Classify aligned/unaligned student rows per byte window; optionally split T0 NLL."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from subset_vocab_healing import (
    HeadOnly,
    align_window,
    list_shards,
    load_shard,
    panel_windows,
    row_nll_summary,
)


def classify_panel(docs_jsonl: str, panel_ids: str, student_tokenizer: str,
                   teacher_tokenizer: str, window_bytes: int = 1024,
                   cache_dir: str | None = None,
                   head_checkpoint: str | None = None) -> dict:
    student_tok = Tokenizer.from_file(student_tokenizer)
    teacher_tok = Tokenizer.from_file(teacher_tokenizer)
    windows: dict[tuple[str, int], dict] = {}
    total_rows = total_aligned = total_teacher_rows = total_bytes = 0
    for doc_id, window_index, text in panel_windows(docs_jsonl, panel_ids, window_bytes):
        aligned = align_window(text, student_tok, teacher_tok)
        key = (doc_id, window_index)
        windows[key] = {
            "doc_id": doc_id,
            "window_index": window_index,
            "text_bytes": aligned.total_bytes,
            "student_rows": int(len(aligned.student_ids)),
            "teacher_rows": int(len(aligned.teacher_ids)),
            "aligned_rows": int(aligned.aligned.sum()),
            "teacher_rows_with_student_boundary": int(aligned.aligned.sum()),
            "unaligned_rows": int((~aligned.aligned).sum()),
            "aligned_fraction": float(aligned.aligned.mean()),
        }
        total_rows += len(aligned.student_ids)
        total_aligned += int(aligned.aligned.sum())
        total_teacher_rows += len(aligned.teacher_ids)
        total_bytes += aligned.total_bytes

    if cache_dir:
        if head_checkpoint:
            state = torch.load(head_checkpoint, map_location="cpu", weights_only=True)
            head = HeadOnly(state["head"], state["scale"], state.get("bias")).eval()
        else:
            initial = torch.load(Path(cache_dir) / "initial_tables.pt", map_location="cpu", weights_only=True)
            head = HeadOnly(initial["head"], initial["scale"], initial.get("head_bias")).eval()
        found = set()
        for shard in list_shards(cache_dir):
            for record in load_shard(shard)["records"]:
                key = (str(record["doc_id"]), int(record["window_index"]))
                if key not in windows:
                    raise ValueError(f"cache record {key} is outside the selected panel windows")
                if key in found:
                    raise ValueError(f"duplicate cache record for panel window {key}")
                found.add(key)
                row = windows[key]
                if (row["student_rows"] != len(record["student_ids"])
                        or row["aligned_rows"] != int(record["aligned"].sum())):
                    raise ValueError(f"cached row alignment differs from retokenized window {key}")
                summary = row_nll_summary(
                    head(record["hidden"].float()), record["student_ids"].long(),
                    record["aligned"], int(record["text_bytes"]),
                )
                row["nll"] = summary
        if len(found) != len(windows):
            raise ValueError(f"cache covers {len(found)} of {len(windows)} selected panel windows")

    rows = list(windows.values())
    result = {
        "schema": "t64-window-alignment-report-v1",
        "windows": rows,
        "totals": {
            "windows": len(rows),
            "student_rows": total_rows,
            "teacher_rows": total_teacher_rows,
            "aligned_rows": total_aligned,
            "unaligned_rows": total_rows - total_aligned,
            "aligned_fraction": total_aligned / max(total_rows, 1),
            "teacher_boundary_coverage": total_aligned / max(total_teacher_rows, 1),
            "total_bytes": total_bytes,
        },
    }
    if cache_dir:
        nll_totals = defaultdict(float)
        for row in rows:
            nll = row["nll"]
            for key in ("nll_nats", "aligned_nll_nats", "unaligned_nll_nats"):
                nll_totals[key] += nll[key]
        denom = math.log(2.0) * max(total_bytes, 1)
        result["totals"]["nll_bits_per_byte"] = nll_totals["nll_nats"] / denom
        result["totals"]["aligned_bpb_contribution"] = nll_totals["aligned_nll_nats"] / denom
        result["totals"]["unaligned_bpb_contribution"] = nll_totals["unaligned_nll_nats"] / denom
        result["totals"]["nll_head"] = str(head_checkpoint or "T0")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs-jsonl", required=True)
    ap.add_argument("--panel-ids", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--teacher-tokenizer", required=True)
    ap.add_argument("--window-bytes", type=int, default=1024)
    ap.add_argument("--cache", help="optional state cache to split T0/T1 NLL by alignment class")
    ap.add_argument("--head-checkpoint", help="optional trained head; defaults to the cached T0 head")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.head_checkpoint and not args.cache:
        ap.error("--head-checkpoint requires --cache")
    result = classify_panel(
        args.docs_jsonl, args.panel_ids, args.student_tokenizer, args.teacher_tokenizer,
        args.window_bytes, args.cache, args.head_checkpoint,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "totals": result["totals"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
