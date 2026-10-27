#!/usr/bin/env python3
"""Evaluate native/T0/T1/T2 NLL and aligned/unaligned student-row splits."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from subset_vocab_healing import evaluate_cache


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--t1-checkpoint", required=True)
    ap.add_argument("--t2-checkpoint")
    ap.add_argument("--adapter-factory", help="required for T2: Python module:function returning a frozen TeacherAdapter")
    ap.add_argument("--model-path", help="forwarded to the adapter factory for T2")
    ap.add_argument("--device-map", default="auto", help="forwarded to the adapter factory")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    adapter = None
    if args.t2_checkpoint:
        if not args.adapter_factory:
            ap.error("--adapter-factory is required to score T2")
        module_name, function_name = args.adapter_factory.split(":", 1)
        adapter = getattr(importlib.import_module(module_name), function_name)(args)
    result = evaluate_cache(args.cache, args.t1_checkpoint,
                            t2_checkpoint=args.t2_checkpoint, adapter=adapter)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "columns": result["columns"],
                      "t1_gap_to_native_bpb": result["t1_gap_to_native_bpb"],
                      "t1_passes_0_030_bpb_screen": result["t1_passes_0_030_bpb_screen"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
