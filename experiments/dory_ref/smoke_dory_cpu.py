#!/usr/bin/env python3
"""Bounded CPU smoke for Dory cache -> T1 -> paired A/B head-only healing.

This is a mechanics smoke, not a quality screen. It requires separate
training-mix and official held-out inputs, loads Dory once, writes both caches
from that instance, then runs only cached-state head updates.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from dory_ref import Dory
from subset_vocab_healing import (
    DoryAdapter,
    HeadOnlyTrainer,
    HeadTrainConfig,
    build_p1_projection,
    build_cache_provenance,
    build_student_to_teacher_map,
    evaluate_cache,
    load_doc_id_manifest,
    run_paired_head_continuation,
    write_json_new,
    write_t0_state_cache,
)


def _load_doc_ids(path: Path) -> list[str]:
    ids, _ = load_doc_id_manifest(path)
    return ids


def _clip_utf8(text: str, max_bytes: int) -> str:
    out: list[str] = []
    used = 0
    for char in text:
        size = len(char.encode("utf-8"))
        if used + size > max_bytes:
            break
        out.append(char)
        used += size
    return "".join(out)


def _max_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Darwin reports bytes; Linux and the supported Windows Python builds report KiB.
    return value if sys.platform == "darwin" else value * 1024


def _write_smoke_docs(
    source_docs: Path,
    selected_ids: Path,
    output_dir: Path,
    label: str,
    doc_count: int,
    max_bytes: int,
) -> tuple[list[tuple[str, int, str]], Path, Path]:
    docs: dict[str, str] = {}
    with source_docs.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                doc_id = str(row["doc_id"])
                if doc_id in docs:
                    raise ValueError(f"duplicate source document id: {doc_id}")
                docs[doc_id] = str(row["text"])
    selected = _load_doc_ids(selected_ids)[:doc_count]
    if len(selected) != doc_count:
        raise ValueError(f"{label} document manifest contains fewer rows than requested for the smoke")
    if len(set(selected)) != len(selected):
        raise ValueError("panel document ids are not unique")

    clipped: list[tuple[str, int, str]] = []
    for doc_id in selected:
        if doc_id not in docs:
            raise ValueError(f"panel document is absent from source: {doc_id}")
        text = _clip_utf8(docs[doc_id], max_bytes)
        if len(text.encode("utf-8")) < 32:
            raise ValueError(f"panel document is too short for a useful smoke: {doc_id}")
        clipped.append((doc_id, 0, text))

    docs_path = output_dir / f"{label}_docs.jsonl"
    ids_path = output_dir / f"{label}_doc_ids.json"
    with docs_path.open("x", encoding="utf-8") as stream:
        for doc_id, _, text in clipped:
            stream.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
    write_json_new(ids_path, [doc_id for doc_id, _, _ in clipped])
    return clipped, docs_path, ids_path


def _build_cache(adapter, teacher_tok, student_tok, rows, cache_dir: Path,
                 student_to_teacher, p1_projection, args, cache_provenance: dict) -> dict:
    return write_t0_state_cache(
        adapter,
        teacher_tok,
        student_tok,
        rows,
        cache_dir,
        args.teacher_bos_id,
        student_to_teacher,
        p1_projection,
        eos_student_id=args.student_eos_id,
        logits_chunk_rows=args.logits_chunk_rows,
        max_rows_per_shard=args.max_rows_per_shard,
        model_label="nvidia-dory1.0-4b-mxfp8/HOST-CPU-dequantized-BF16",
        cache_provenance=cache_provenance,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-docs-jsonl", required=True,
                    help="training-mix-only source document JSONL")
    ap.add_argument("--train-doc-ids", required=True,
                    help="selected Q16/imatrix training document-id manifest")
    ap.add_argument("--eval-docs-jsonl", required=True,
                    help="official held-out evaluation document JSONL")
    ap.add_argument("--eval-doc-ids", required=True,
                    help="selected official evaluation document-id manifest")
    ap.add_argument("--official-eval-ids", required=True,
                    help="combined Stage A/B/panel official evaluation-id manifest")
    ap.add_argument("--source-receipt", action="append", required=True,
                    help="Q16/imatrix training-mix selection receipt to hash; repeat as needed")
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--train-docs", type=int, default=2)
    ap.add_argument("--eval-docs", type=int, default=2)
    ap.add_argument("--window-bytes", type=int, default=192)
    ap.add_argument("--t1-steps", type=int, default=3)
    ap.add_argument("--ab-steps", type=int, default=2)
    ap.add_argument("--teacher-bos-id", type=int, default=1)
    ap.add_argument("--student-eos-id", type=int, default=0)
    ap.add_argument("--teacher-eos-id", type=int, default=2)
    ap.add_argument("--logits-chunk-rows", type=int, default=8)
    ap.add_argument("--max-rows-per-shard", type=int, default=512)
    ap.add_argument("--memory-limit-gib", type=float, default=16.0)
    args = ap.parse_args(argv)
    if args.threads != 3:
        ap.error("the approved smoke is limited to exactly 3 CPU threads")
    if min(args.train_docs, args.eval_docs, args.window_bytes, args.t1_steps, args.ab_steps) <= 0:
        ap.error("doc counts, window bytes, and step counts must be positive")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"smoke output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    train_rows, train_docs, train_ids = _write_smoke_docs(
        Path(args.train_docs_jsonl), Path(args.train_doc_ids), out,
        "train", args.train_docs, args.window_bytes,
    )
    eval_rows, eval_docs, eval_ids = _write_smoke_docs(
        Path(args.eval_docs_jsonl), Path(args.eval_doc_ids), out,
        "eval", args.eval_docs, args.window_bytes,
    )
    official_ids, _ = load_doc_id_manifest(args.official_eval_ids)
    official_manifest = out / "official_eval_ids.json"
    write_json_new(official_manifest, official_ids)
    train_provenance = build_cache_provenance(
        train_docs, train_ids, official_manifest, "train",
        source_receipts=[Path(args.train_docs_jsonl), Path(args.train_doc_ids),
                         *map(Path, args.source_receipt), Path(args.official_eval_ids)],
    )
    eval_provenance = build_cache_provenance(
        eval_docs, eval_ids, official_manifest, "eval",
        source_receipts=[Path(args.eval_docs_jsonl), Path(args.eval_doc_ids), Path(args.official_eval_ids)],
    )
    model_dir = Path(args.model_dir)
    teacher_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    student_tok = Tokenizer.from_file(args.student_tokenizer)

    # One and only one backbone load supplies both disjoint caches.
    model = Dory(device="cpu", model_dir=model_dir)
    adapter = DoryAdapter(model)
    student_to_teacher = build_student_to_teacher_map(
        student_tok, teacher_tok, {args.student_eos_id: args.teacher_eos_id}
    )
    p1_projection = build_p1_projection(
        teacher_tok, student_tok, adapter.output_weight().shape[0],
        {args.teacher_eos_id: args.student_eos_id},
    )
    train_cache = out / "train_cache"
    eval_cache = out / "eval_cache"
    train_summary = _build_cache(
        adapter, teacher_tok, student_tok, train_rows, train_cache,
        student_to_teacher, p1_projection, args, train_provenance,
    )
    eval_summary = _build_cache(
        adapter, teacher_tok, student_tok, eval_rows, eval_cache,
        student_to_teacher, p1_projection, args, eval_provenance,
    )
    if not train_summary["unaligned_rows"] or not eval_summary["unaligned_rows"]:
        raise RuntimeError("smoke split must include unaligned rows in both train and eval")

    del adapter, model
    gc.collect()

    t1_dir = out / "T1"
    t1_config = HeadTrainConfig(
        out_dir=str(t1_dir), mode="T1", max_steps=args.t1_steps,
        checkpoint_every=1, seed=6403,
    )
    t1_result = HeadOnlyTrainer(train_cache, t1_config, device="cpu").train()
    t1_checkpoint = Path(t1_result["checkpoint"])
    t1_eval = evaluate_cache(eval_cache, t1_checkpoint)

    paired_dir = out / "paired_ab"
    paired = run_paired_head_continuation(
        train_cache,
        t1_checkpoint,
        paired_dir,
        HeadTrainConfig(
            out_dir=str(paired_dir), mode="A", max_steps=args.ab_steps,
            checkpoint_every=1, seed=6403,
        ),
        device="cpu",
        eval_cache_dir=eval_cache,
    )
    write_json_new(paired_dir / "paired_result.json", paired)

    rss_bytes = _max_rss_bytes()
    limit_bytes = int(args.memory_limit_gib * 1024**3)
    report = {
        "schema": "t64-dory-cpu-healing-smoke-v1",
        "split_purity": "train-mix-only; eval-only ids pinned by official manifest",
        "evidence_class": "HOST_CPU",
        "status": "passed" if rss_bytes < limit_bytes else "failed_memory_limit",
        "route": "PyTorch CPU BF16 compute; MXFP8 weights exactly dequantized to BF16 at load",
        "backbone_loads": 1,
        "backbone_backward": False,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "nice_level": os.getpriority(os.PRIO_PROCESS, 0) if hasattr(os, "getpriority") else None,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "torch": torch.__version__,
        "teacher_vocab": teacher_tok.get_vocab_size(with_added_tokens=True),
        "student_vocab": student_tok.get_vocab_size(with_added_tokens=True),
        "mapped_student_rows": int((student_to_teacher >= 0).sum()),
        "train_cache": {k: train_summary[k] for k in (
            "records", "student_rows", "aligned_rows", "unaligned_rows", "total_bytes",
            "native_bits_per_byte",
        )},
        "eval_cache": {k: eval_summary[k] for k in (
            "records", "student_rows", "aligned_rows", "unaligned_rows", "total_bytes",
            "native_bits_per_byte",
        )},
        "T1": {
            "steps": t1_result["step"],
            "checkpoint": str(t1_checkpoint),
            "eval_columns_bpb": {
                name: t1_eval["columns"][name]["bits_per_byte"]
                for name in ("native", "T0", "T1")
            },
            "gap_to_native_bpb": t1_eval["t1_gap_to_native_bpb"],
            "full_screen_established": False,
        },
        "paired_ab": {
            "steps_per_arm": args.ab_steps,
            "train_docs": train_summary["doc_ids"],
            "eval_docs": eval_summary["doc_ids"],
            "B_gain_bits_per_byte": paired["paired_evaluation"]["B_gain_bits_per_byte"],
            "document_bootstrap_95ci_mean_gain_bits_per_byte": paired["paired_evaluation"][
                "document_bootstrap_95ci_mean_gain_bits_per_byte"
            ],
        },
        "max_rss_bytes": rss_bytes,
        "memory_limit_bytes": limit_bytes,
        "elapsed_seconds": time.monotonic() - started,
        "output_dir": str(out),
        "qualification_boundary": "small clipped HOST smoke only; not a quality result or 30B qualification",
    }
    report_path = out / "dory_cpu_smoke.json"
    write_json_new(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
