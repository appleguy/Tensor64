"""Add the second memory read site to an N1 Lightning checkpoint: add_site2.py IN.ckpt OUT.ckpt --arm reuse|own

state_dict: site2_key drawn N(0, 0.02) with a fixed seed, site2_value zero, so outputs do not change.
"own" also adds 32 values to each table row (new ones N(0, 0.02)). Run it after widen_ckpt.py: a 64-wide parent
gets 96-value rows (64 first read + 32 second); "reuse" then takes the 64-wide features.
Optimizer state: the two matrices are the model's last parameters, so they take the next two positions of the
Muon group; no momentum entry is stored (Muon makes a zero buffer on first use). AdamW is untouched.
RowAdam ("own"): m and v of the new values are zero; the per-row step count t is kept.
checkpoint["n1"]["identity"] is left alone for the caller's lineage step.
Trainer side: T64_ENGRAM_SITE2 = reuse | own (engram-site2.patch).
Author: tensor64-engram (Claude Sonnet 5.6), session 01QMN4wbBYWEmHxxRqcNkhRG.
"""
import argparse
import os

import torch

TABLE = "model.engram.rows.weight"
KEY, VALUE = "model.site2_key.weight", "model.site2_value.weight"


def add(c, arm, seed=2, match=False):
    sd = c["state_dict"]
    assert KEY not in sd and VALUE not in sd, "checkpoint already has the second site"
    muon = [o for o in c["optimizer_states"] if any("momentum_buffer" in s for s in o["state"].values())]
    assert len(muon) == 1 and len(muon[0]["param_groups"]) == 1, "expected one Muon optimizer with one group"
    ids = muon[0]["param_groups"][0]["params"]
    assert ids == list(range(len(ids))), "Muon parameter positions are not 0..n-1"
    g = torch.Generator().manual_seed(seed)
    out, mem = sd["model.engram.key.weight"].shape    # mem = 8 banks x the first-read row width (32, or wider)
    width = mem // 8
    assert sd[TABLE].shape[1] == width, "table rows do not match the memory matrices (second-site columns present?)"
    shape = (out, mem if arm == "reuse" else 8 * 32)  # own rows are always 32 more values
    sd[KEY] = torch.empty(shape).normal_(std=.02, generator=g)
    sd[VALUE] = torch.zeros(shape)
    ids.extend([len(ids), len(ids) + 1])
    if arm == "own":
        rows = sd[TABLE]
        new = rows.new_empty((len(rows), 32))
        if match:    # each row's new values at that row's own trained size (GradMax, arXiv 2201.05125); unused rows stay near 0.02
            for s in range(0, len(rows), 1 << 20):
                part = rows[s:s + (1 << 20)]
                new[s:s + (1 << 20)].normal_(generator=g).mul_(part.pow(2).mean(1, keepdim=True).sqrt())
        else:
            new.normal_(std=.02, generator=g)
        sd[TABLE] = torch.cat([rows, new], 1)
        sparse = c["n1"]["sparse"]
        for k in ("m", "v"):
            sparse[k] = torch.cat([sparse[k], sparse[k].new_zeros((len(sparse[k]), 32))], 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--arm", required=True, choices=("reuse", "own"))
    ap.add_argument("--match", action="store_true", help="own: new row values at each row's own rms, not N(0, 0.02)")
    a = ap.parse_args()
    assert not os.path.exists(a.dst), "output exists"
    c = add(torch.load(a.src, map_location="cpu", mmap=True, weights_only=False), a.arm, match=a.match)
    torch.save(c, a.dst + ".tmp")
    os.replace(a.dst + ".tmp", a.dst)
    print(f"arm {a.arm}: table {tuple(c['state_dict'][TABLE].shape)}, wrote {a.dst}")


if __name__ == "__main__":
    main()
