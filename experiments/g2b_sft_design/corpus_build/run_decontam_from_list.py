#!/usr/bin/env python3
"""Run decontam13 over a manifest-listed set of prepared text shards."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "decontam"))
import decontam13  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-list", type=Path, required=True)
    parser.add_argument("--eval", nargs="+", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args(argv)
    try:
        inputs = [Path(line) for line in args.input_list.read_text(encoding="utf-8").splitlines() if line]
        if not inputs:
            raise ValueError(f"no inputs listed in {args.input_list}")
        result = decontam13.run(inputs, args.eval, args.tokenizer, args.output_dir,
                                args.workers, args.batch_size,
                                argv=[sys.argv[0]] + (argv if argv is not None else sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"run_decontam_from_list: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"inputs": len(result["sources"]), "totals": result["totals"],
                      "eval_files": result["eval"]["files"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
