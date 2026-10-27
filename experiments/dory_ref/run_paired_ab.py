#!/usr/bin/env python3
"""Run matched A/B continuations from one T1 checkpoint and score paired docs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from subset_vocab_healing import HeadTrainConfig, run_paired_head_continuation


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--eval-cache", required=True,
                    help="disjoint document cache used only for the paired evaluation")
    ap.add_argument("--t1-checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--p1-kl-weight", type=float, default=1.0)
    ap.add_argument("--unaligned-kl-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=1)
    args = ap.parse_args(argv)
    out = Path(args.out)
    config = HeadTrainConfig(
        out_dir=str(out), mode="A", learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, p1_kl_weight=args.p1_kl_weight,
        unaligned_kl_weight=args.unaligned_kl_weight, epochs=args.epochs,
        max_steps=args.max_steps, checkpoint_every=args.checkpoint_every,
    )
    result = run_paired_head_continuation(
        args.cache, args.t1_checkpoint, out, config, device=args.device,
        eval_cache_dir=args.eval_cache,
    )
    result_path = out / "paired_result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": str(result_path), "paired_evaluation": result["paired_evaluation"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
