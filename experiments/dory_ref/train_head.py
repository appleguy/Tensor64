#!/usr/bin/env python3
"""Train T1, paired arm A, or paired arm B from a streaming state cache."""
from __future__ import annotations

import argparse
import json

from subset_vocab_healing import HeadOnlyTrainer, HeadTrainConfig, handle_pause_signals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("T1", "A", "B"), default="T1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--start-from-t1", help="paired A/B continuation initialization")
    ap.add_argument("--healed-target-dir", help="required for B; output of write_healed_targets")
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--p1-kl-weight", type=float, default=1.0)
    ap.add_argument("--unaligned-kl-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=1)
    ap.add_argument("--pause-file", default="")
    ap.add_argument("--resume", default="")
    args = ap.parse_args(argv)
    if args.mode in ("A", "B") and not args.start_from_t1:
        ap.error("paired continuation modes require --start-from-t1")
    if args.mode == "B" and not args.healed_target_dir:
        ap.error("mode B requires --healed-target-dir")
    config = HeadTrainConfig(
        out_dir=args.out, mode=args.mode, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, p1_kl_weight=args.p1_kl_weight,
        unaligned_kl_weight=args.unaligned_kl_weight, epochs=args.epochs,
        max_steps=args.max_steps, checkpoint_every=args.checkpoint_every,
        pause_file=args.pause_file, resume=args.resume,
    )
    trainer = HeadOnlyTrainer(args.cache, config, args.device,
                              healed_target_dir=args.healed_target_dir,
                              head_init_checkpoint=args.start_from_t1)
    handle_pause_signals(trainer)
    result = trainer.train()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
