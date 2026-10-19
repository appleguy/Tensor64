#!/usr/bin/env python3
"""Keep only verified teacher DPO pairs whose prompt id is in a screened SFT train split.

The SFT pipeline's screen (refusal/math/moralizing rules), IFEval decontamination and
document-disjoint heldout split then also apply to the DPO pairs. Input files are
concatenated in the given order; ids must be unique across them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--sft-train", type=Path, required=True)
    ap.add_argument("--sft-heldout", type=Path, required=True)
    ap.add_argument("--id-prefix", default="ifc1:", help="adapter prefix on SFT ids")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    def ids(path: Path) -> set:
        out = set()
        for line in path.open(encoding="utf-8"):
            i = json.loads(line)["id"]
            if not i.startswith(args.id_prefix):
                raise ValueError("unexpected SFT id prefix: " + i)
            out.add(i[len(args.id_prefix):])
        return out

    train, heldout = ids(args.sft_train), ids(args.sft_heldout)
    if train & heldout:
        raise RuntimeError("SFT train/heldout overlap")
    seen, counts = set(), {"input": 0, "kept": 0, "heldout": 0, "not_in_sft": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        for path in args.pairs:
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                counts["input"] += 1
                if row["id"] in seen:
                    raise RuntimeError("duplicate pair id across inputs: " + row["id"])
                seen.add(row["id"])
                if row["id"] in train:
                    out.write(line if line.endswith("\n") else line + "\n")
                    counts["kept"] += 1
                else:
                    counts["heldout" if row["id"] in heldout else "not_in_sft"] += 1
    report = {
        "schema": "t64-dpo-pairs-sft-train-filter-v1",
        "inputs": [{"path": str(p), "sha256": sha256(p)} for p in args.pairs],
        "sft_train": {"path": str(args.sft_train), "sha256": sha256(args.sft_train), "ids": len(train)},
        "sft_heldout": {"path": str(args.sft_heldout), "sha256": sha256(args.sft_heldout), "ids": len(heldout)},
        "counts": counts, "output_path": str(args.out), "output_sha256": sha256(args.out),
    }
    args.out.with_name(args.out.stem + "_filter_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
