#!/usr/bin/env python3
"""Write a streaming student-tokenized final-state/P1 cache for T1/T2."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from subset_vocab_healing import (
    DoryAdapter,
    build_p1_projection,
    build_student_to_teacher_map,
    build_cache_provenance,
    panel_windows,
    sha256_file,
    write_t0_state_cache,
)


def load_adapter(spec: str, args):
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    adapter = function(args)
    for name in ("device", "hidden", "logits", "input_weight", "output_weight", "output_scale"):
        if not hasattr(adapter, name):
            raise TypeError(f"adapter factory result lacks {name}()")
    return adapter


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("dory", "factory"), default="factory")
    ap.add_argument("--adapter-factory", help="Python module:function returning a frozen TeacherAdapter")
    ap.add_argument("--model-path", help="forwarded to an adapter factory")
    ap.add_argument("--device-map", default="auto", help="forwarded to an adapter factory")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--device", default="cpu", help="Dory backend device")
    ap.add_argument("--model-dir", help="Dory reference checkpoint directory; required for --backend dory")
    ap.add_argument("--teacher-tokenizer", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--docs-jsonl", required=True)
    ap.add_argument("--panel-ids", required=True,
                    help="selected document-id manifest for this cache split")
    ap.add_argument("--split-label", choices=("train", "eval"), required=True,
                    help="train caches reject official evaluation ids; eval caches accept only official ids")
    ap.add_argument("--official-eval-ids", required=True,
                    help="combined Stage A/B/panel official evaluation-id manifest")
    ap.add_argument("--source-receipt", action="append", default=[],
                    help="source selection/receipt to hash into cache provenance; repeat as needed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--teacher-bos-id", type=int, default=1)
    ap.add_argument("--student-eos-id", type=int, default=0)
    ap.add_argument("--teacher-eos-id", type=int, default=2)
    ap.add_argument("--window-bytes", type=int, default=1024)
    ap.add_argument("--logits-chunk-rows", type=int, default=16)
    ap.add_argument("--max-rows-per-shard", type=int, default=2048)
    args = ap.parse_args(argv)
    if args.split_label == "train" and not args.source_receipt:
        ap.error("train caches require at least one --source-receipt for the training-mix selection")
    provenance = build_cache_provenance(
        args.docs_jsonl,
        args.panel_ids,
        args.official_eval_ids,
        args.split_label,
        source_receipts=args.source_receipt,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite a nonempty cache output directory: {out}")
    tokenizer_hashes = {
        "teacher": sha256_file(args.teacher_tokenizer),
        "student": sha256_file(args.student_tokenizer),
    }
    provenance["source_file_hashes"]["teacher_tokenizer"] = tokenizer_hashes["teacher"]
    provenance["source_file_hashes"]["student_tokenizer"] = tokenizer_hashes["student"]
    provenance["source_file_names"]["teacher_tokenizer"] = Path(args.teacher_tokenizer).name
    provenance["source_file_names"]["student_tokenizer"] = Path(args.student_tokenizer).name
    if args.backend == "dory":
        if not args.model_dir:
            ap.error("--model-dir is required for --backend dory")
        from dory_ref import Dory

        adapter = DoryAdapter(Dory(device=args.device, model_dir=args.model_dir))
    else:
        if not args.adapter_factory:
            ap.error("--adapter-factory module:function is required for --backend factory")
        adapter = load_adapter(args.adapter_factory, args)
    teacher_tok = Tokenizer.from_file(args.teacher_tokenizer)
    student_tok = Tokenizer.from_file(args.student_tokenizer)
    # Pair the document EOS spelling explicitly; unmapped pad remains without P1 mass.
    student_to_teacher = build_student_to_teacher_map(
        student_tok, teacher_tok, {args.student_eos_id: args.teacher_eos_id}
    )
    projection = build_p1_projection(
        teacher_tok, student_tok, adapter.output_weight().shape[0],
        {args.teacher_eos_id: args.student_eos_id},
    )
    summary = write_t0_state_cache(
        adapter, teacher_tok, student_tok,
        panel_windows(args.docs_jsonl, args.panel_ids, args.window_bytes),
        args.out, args.teacher_bos_id, student_to_teacher, projection,
        eos_student_id=args.student_eos_id,
        logits_chunk_rows=args.logits_chunk_rows,
        max_rows_per_shard=args.max_rows_per_shard,
        model_label=args.model_label,
        tokenizer_hashes=tokenizer_hashes,
        cache_provenance=provenance,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
