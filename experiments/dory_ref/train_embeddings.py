#!/usr/bin/env python3
"""Train deferred T2 embedding healing through a frozen, qualified backbone."""
from __future__ import annotations

import argparse
import importlib
import json

from subset_vocab_healing import EmbeddingTrainConfig, EmbeddingTrainer, handle_pause_signals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--t1-checkpoint", required=True)
    ap.add_argument("--adapter-factory", required=True, help="Python module:function returning a frozen TeacherAdapter")
    ap.add_argument("--model-path", help="forwarded to the adapter factory")
    ap.add_argument("--device-map", default="auto", help="forwarded to the adapter factory")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--p1-kl-weight", type=float, default=1.0)
    ap.add_argument("--unaligned-kl-weight", type=float, default=0.0)
    ap.add_argument("--healed-target-dir")
    ap.add_argument("--train-head", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=1)
    ap.add_argument("--pause-file", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--gradient-checkpointing", action="store_true",
                     help="forwarded to adapter factory; enable only if its backbone supports it")
    ap.add_argument("--qualification-report", required=True,
                    help="JSON output from qualify_nemotron_h_blocks.py")
    ap.add_argument("--require-nf4-experts", action="store_true",
                    help="also require the CUDA/NF4 MoE variant in the qualification report")
    ap.add_argument("--allow-nonwindows-report", action="store_true",
                    help="permit a non-Windows CPU report for a non-WRX small-model experiment")
    args = ap.parse_args(argv)
    report = json.load(open(args.qualification_report, encoding="utf-8"))
    reports = report.get("reports", [])
    names = {r.get("block") for r in reports}
    if report.get("status") != "passed" or names != {"linear_attention", "moe", "full_attention"}:
        ap.error("qualification report must pass Mamba, MoE, and attention input-gradient checks")
    if report.get("platform", {}).get("system") != "Windows" and not args.allow_nonwindows_report:
        ap.error("T2 defaults to a Windows qualification report; use --allow-nonwindows-report only for a small-model run")
    if args.require_nf4_experts and (report.get("device") != "cuda" or not any(
        r.get("block") == "moe" and r.get("nf4_experts") for r in reports
    )):
        ap.error("30B NF4 mode requires a passing CUDA qualification with NF4 Linear4bit experts")
    module_name, function_name = args.adapter_factory.split(":", 1)
    adapter = getattr(importlib.import_module(module_name), function_name)(args)
    config = EmbeddingTrainConfig(
        out_dir=args.out, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        p1_kl_weight=args.p1_kl_weight, unaligned_kl_weight=args.unaligned_kl_weight,
        train_head=args.train_head, epochs=args.epochs, max_steps=args.max_steps,
        checkpoint_every=args.checkpoint_every, pause_file=args.pause_file, resume=args.resume,
    )
    trainer = EmbeddingTrainer(args.cache, adapter, args.t1_checkpoint, config, args.device,
                               healed_target_dir=args.healed_target_dir)
    handle_pause_signals(trainer)
    result = trainer.train()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
