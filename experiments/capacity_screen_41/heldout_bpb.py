#!/usr/bin/env python3
"""b-913l.4.1: held-out bits per byte of one checkpoint on the screen's val.bin (tokenizer-independent: same documents and bytes in
every arm). Windows of 256 inputs over val.bin, 2-token left context as the runtime builds it; BPB = mean NLL/token * tokens/bytes / ln 2.
usage: heldout_bpb.py --checkpoint CK --shards DIR [--device cuda:0] [--batch 16] [--max-windows N] > one JSON line"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

PAD, CTX = 3, 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=0)
    a = ap.parse_args()
    man = json.loads((a.shards / "export_manifest.json").read_text())
    val = np.fromfile(a.shards / "val.bin", dtype=np.uint16).astype(np.int64)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled")))
    model.eval().to(a.device)
    del ck
    starts = list(range(0, len(val) - CTX - 1, CTX))
    if a.max_windows:
        starts = starts[:a.max_windows]
    nll = n = 0
    with torch.inference_mode():
        for i in range(0, len(starts), a.batch):
            ss = starts[i:i + a.batch]
            x = torch.tensor(np.stack([val[s:s + CTX] for s in ss]), device=a.device)
            y = torch.tensor(np.stack([val[s + 1:s + CTX + 1] for s in ss]), device=a.device)
            left = torch.tensor(np.stack([val[max(0, s - 2):s] if s >= 2 else np.array([PAD, PAD]) for s in ss]), device=a.device)
            logits, _ = model(x, left_ctx=left)
            nll += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item()
            n += y.numel()
    nll_tok = nll / n
    bpb = nll_tok * man["val_tokens"] / man["val_bytes"] / math.log(2)
    print(json.dumps({"checkpoint": str(a.checkpoint), "val_tokens_scored": n, "nll_per_token": nll_tok, "bpb": bpb, "vocab": man["tokenizer"]["vocab_size"]}))


if __name__ == "__main__":
    sys.exit(main())
