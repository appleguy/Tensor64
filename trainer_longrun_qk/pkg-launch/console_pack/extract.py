"""Extract n1lr checkpoint W4 tensors (singles + expert stacks) to an npz."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .model_config import file_digest, model_config


def w4_keys(core=5, dense=3, adapters=2):
    names = ["embedding.weight"]
    for i in range(dense):
        for n in ("q", "k", "v", "o"):
            names.append(f"dense.{i}.attention.{n}.weight")
        for n in ("gate", "up", "down"):
            names.append(f"dense.{i}.ffn.{n}.weight")
    for i in range(core):
        for n in ("q", "k", "v", "o"):
            names.append(f"core.{i}.attention.{n}.weight")
        for a in range(adapters):  # one per core pass after the first
            names.append(f"core.{i}.adapters.{a}.0.weight")
            names.append(f"core.{i}.adapters.{a}.1.weight")
        for n in ("gate", "up", "down"):
            names.append(f"core.{i}.shared.{n}.weight")
        names.append(f"core.{i}.up_shared")
    for n in ("gate", "up", "down"):
        names.append(f"wide.{n}.weight")
    for n in ("key", "value"):
        names.append(f"engram.{n}.weight")
    # stacks (per-expert planes)
    for i in range(core):
        for n in ("gate", "up", "down"):
            names.append(f"core.{i}.{n}")
    return names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--resolved", type=Path)
    ap.add_argument("--out-meta", required=True, type=Path)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args(argv)
    import torch

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    model = state["model"]
    resolved = (
        json.loads(args.resolved.read_text(encoding="utf-8")) if args.resolved else {}
    )
    meta = model_config(state, resolved)
    meta.update(checkpoint_file=args.ckpt, checkpoint_sha256=file_digest(args.ckpt))
    keys = w4_keys(adapters=meta["passes"] - 1)
    # Second memory read (T64_ENGRAM_SITE2): appended last, so a checkpoint without it gives the same list.
    keys += [k for k in ("site2_key.weight", "site2_value.weight") if k in model]
    arrays = {}
    shapes = {}
    for i, k in enumerate(keys):
        if k not in model:
            raise SystemExit(f"missing key {k}")
        t = model[k]
        a = np.ascontiguousarray(
            np.asarray(t.detach().float().numpy(), dtype=np.float32)
        )
        arrays[f"W_{i}"] = a
        shapes[k] = list(a.shape)
        if i % 20 == 0:
            print(f"export {i}/{len(keys)} {k} {a.shape}", file=sys.stderr, flush=True)
    arrays["keys"] = np.array(keys)
    arrays["meta_json"] = np.frombuffer(
        json.dumps(
            {"shapes": shapes, "ckpt": args.ckpt, "torch": torch.__version__},
            sort_keys=True,
        ).encode(),
        dtype=np.uint8,
    )
    outp = Path(args.out_npz)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "wb") as f:
        np.savez(f, **arrays)
    args.out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {outp} bytes {outp.stat().st_size} keys {len(keys)}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
