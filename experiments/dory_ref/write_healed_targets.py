#!/usr/bin/env python3
"""Materialize T1-head targets for the unaligned rows used by A/B arm B."""
from __future__ import annotations

import argparse
import json

from subset_vocab_healing import write_healed_targets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--t1-checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-rows", type=int, default=128)
    args = ap.parse_args(argv)
    print(json.dumps(write_healed_targets(args.cache, args.t1_checkpoint, args.out, args.batch_rows),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
