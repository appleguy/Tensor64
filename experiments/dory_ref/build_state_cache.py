#!/usr/bin/env python3
"""Write a streaming student-tokenized final-state/P1 cache for T1/T2."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from subset_vocab_healing import (
    DoryAdapter,
    build_p1_projection,
    build_student_to_teacher_map,
    panel_windows,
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


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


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
    ap.add_argument("--panel-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--teacher-bos-id", type=int, default=1)
    ap.add_argument("--student-eos-id", type=int, default=0)
    ap.add_argument("--teacher-eos-id", type=int, default=2)
    ap.add_argument("--window-bytes", type=int, default=1024)
    ap.add_argument("--logits-chunk-rows", type=int, default=16)
    ap.add_argument("--max-rows-per-shard", type=int, default=2048)
    args = ap.parse_args(argv)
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
        tokenizer_hashes={"teacher": sha256(args.teacher_tokenizer),
                          "student": sha256(args.student_tokenizer)},
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
