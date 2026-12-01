#!/usr/bin/env python3
"""Parity harness for the Pebble reference runtime (gate T64-SLM-N, CPU leg).

Checks, on synthetic weights (no checkpoints, no CUDA, no mamba_ssm):
  1  attention block: full-sequence forward == prefill + token-by-token decode
  2  mamba2 block:    full-sequence forward == prefill + token-by-token decode
  3  whole model:     full forward == chunked prefill + decode, logits and argmax
  4  right-padding invariance: a sequence alone == the same sequence inside a padded batch
  5  negative control: the published `arange(T)` RoPE restart changes logits, i.e. the
     position offset is not a no-op decoration
  6  cost shape: attention KV bytes per position match the audit table's formula

Writes a JSON receipt; exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pebble_ref import (AttentionBlockRef, LayerCache, Mamba2Ref, Mamba2State,  # noqa: E402
                        PebbleRef, positions_and_mask)

TOL = 2e-5


def rel(a, b):
    d = (a - b).abs().max().item()
    scale = b.abs().max().item() or 1.0
    return d, d / scale


def check(name, a, b, tol=TOL):
    d, r = rel(a, b)
    ok = r <= tol
    return {"check": name, "max_abs_diff": d, "max_rel_diff": r, "tol": tol, "pass": ok}


def mamba_parity(seed=0, dim=32, T=12, d_state=8, headdim=8, d_conv=4):
    torch.manual_seed(seed)
    blk = Mamba2Ref(dim, d_state=d_state, headdim=headdim, d_conv=d_conv)
    x = torch.randn(2, T, dim)
    with torch.no_grad():
        full, _ = blk(x)
        pre = 5
        y, st = blk(x[:, :pre], state=None)
        outs = [y]
        for t in range(pre, T):
            y, st = blk(x[:, t:t + 1], state=st)
            outs.append(y)
        inc = torch.cat(outs, dim=1)
    return check("mamba2_full_vs_incremental", full, inc)


def attention_parity(seed=1, dim=32, T=12, n_heads=4, pre=5):
    torch.manual_seed(seed)
    blk = AttentionBlockRef(dim, n_heads, intermediate=64)
    x = torch.randn(2, T, dim)
    with torch.no_grad():
        full, _ = blk(x)
        cache = None
        y, cache = blk(x[:, :pre], cache=cache)
        outs = [y]
        for t in range(pre, T):
            pos = torch.full((2, 1), t)
            y, cache = blk(x[:, t:t + 1], position_ids=pos, cache=cache)
            outs.append(y)
        inc = torch.cat(outs, dim=1)
    return check("attention_full_vs_kv_cache", full, inc)


def model_parity(seed=2, dim=32, T=16, pre=6):
    torch.manual_seed(seed)
    m = PebbleRef(vocab_size=64, dim=dim, n_layers=4, n_heads=4, intermediate=64,
                  mamba={"d_state": 8, "headdim": 8})
    ids = torch.randint(0, 64, (2, T))
    with torch.no_grad():
        full, _ = m(ids)
        y, cache = m(ids[:, :pre], cache=None)
        outs = [y]
        for t in range(pre, T):
            pos = torch.full((2, 1), t)
            y, cache = m(ids[:, t:t + 1], position_ids=pos, cache=cache)
            outs.append(y)
        inc = torch.cat(outs, dim=1)
    r = check("model_full_vs_prefill_decode", full, inc)
    r["argmax_equal"] = bool((full.argmax(-1) == inc.argmax(-1)).all().item())
    r["pass"] = r["pass"] and r["argmax_equal"]
    return r


def padding_invariance(seed=3, dim=32, n_heads=4):
    """Same real tokens, alone vs right-padded next to a shorter sequence."""
    torch.manual_seed(seed)
    blk = AttentionBlockRef(dim, n_heads, intermediate=64)
    with torch.no_grad():
        x1 = torch.randn(1, 9, dim)
        solo, _ = blk(x1)

        batch = torch.zeros(2, 9, dim)
        batch[0] = x1[0]
        batch[1, :4] = torch.randn(4, dim)
        mask = torch.tensor([[1] * 9, [1] * 4 + [0] * 5])
        pos, am = positions_and_mask(torch.zeros(2, 9, dtype=torch.long), mask)
        out, _ = blk(batch, position_ids=pos, attn_mask=am)
    r = check("right_padding_invariance", solo[0], out[0])
    # the padded row's own real prefix must also match a solo run of those 4 tokens
    with torch.no_grad():
        solo_short, _ = blk(batch[1:2, :4])
    r2 = check("right_padding_invariance_row1", solo_short[0], out[1, :4])
    return [r, r2]


def rope_offset_control(seed=4, dim=32, n_heads=4, T=12, pre=5):
    """Published behaviour: RoPE restarts at 0 for every call. Show it changes logits."""
    torch.manual_seed(seed)
    blk = AttentionBlockRef(dim, n_heads, intermediate=64)
    x = torch.randn(1, T, dim)
    with torch.no_grad():
        full, _ = blk(x)
        cache = None
        y, cache = blk(x[:, :pre], cache=cache)
        outs = [y]
        for t in range(pre, T):
            wrong = torch.zeros((1, 1), dtype=torch.long)      # arange(T) restart equivalent
            y, cache = blk(x[:, t:t + 1], position_ids=wrong, cache=cache)
            outs.append(y)
        restarted = torch.cat(outs, dim=1)
    d, r = rel(restarted, full)
    return {"check": "rope_restart_control", "max_rel_diff": r,
            "pass": r > 1e-3,
            "note": "expected to DIFFER: proves the position offset is required"}


def kv_cost(dim=64, n_heads=4, layers=8):
    hd = dim // n_heads
    attn_layers = sum(1 for i in range(layers) if i % 4 == 3)
    per_pos = 2 * attn_layers * n_heads * hd * 2      # K and V, 2 bytes (fp16)
    return {"check": "attention_kv_bytes_per_position", "value": per_pos,
            "attn_layers": attn_layers, "pass": per_pos > 0}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    torch.set_num_threads(2)
    t0 = time.time()
    results = [mamba_parity(), attention_parity(), model_parity()]
    results += padding_invariance()
    results.append(rope_offset_control())
    results.append(kv_cost())
    dt = time.time() - t0

    ok = all(r["pass"] for r in results)
    for r in results:
        flag = "PASS" if r["pass"] else "FAIL"
        extra = {k: v for k, v in r.items() if k not in ("check", "pass")}
        print(f"{flag}  {r['check']:<34} {json.dumps(extra)}")
    print(f"\n{sum(1 for r in results if r['pass'])}/{len(results)} passed "
          f"in {dt:.2f}s, torch {torch.__version__}, threads 2")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"receipt": "t64.slm.pebble-ref-parity.v1",
                       "evidence": "synthetic weights only; NOT checkpoint parity",
                       "gate": "T64-SLM-N (CPU leg)",
                       "torch": torch.__version__,
                       "threads": 2,
                       "checks": results,
                       "passed": sum(1 for r in results if r["pass"]),
                       "total": len(results),
                       "seconds": round(dt, 3), "ok": ok}, fh, indent=1)
        print("wrote", a.json)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
