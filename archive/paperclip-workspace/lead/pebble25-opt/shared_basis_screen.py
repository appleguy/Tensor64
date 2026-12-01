#!/usr/bin/env python3
"""Step 7b screen: is there a SHARED low-rank basis across the six mixer.in_proj matrices?

lowrank_error_proxy.py killed the per-matrix split: group-64 rank padding caps rank at 64 of 608,
which buys back only 18.4 % of the 4->6 bit error gap. The one structural escape is to stop paying
factor bytes six times. All six `blocks.{0,1,2,4,5,6}.mixer.in_proj` matrices read the same 608-dim
residual stream, so they can share ONE input-side basis V (608 x r):

    W_i  ~=  U_i S_i V^T  +  R_i

Storing V once (608 x r, 8-bit + fp16 group-64 scales) instead of six per-matrix V_i amortises the
basis bytes 6x, which directly attacks the rank cap: the affordable rank rises roughly 6x.

This screen computes the BEST POSSIBLE shared basis - the top-r eigenvectors of sum_i W_i^T W_i,
which is the optimal shared input subspace for the group in the total-energy sense - and asks what
fraction of the group's energy it captures at each rank. That is an upper bound on any shared-basis
scheme, so a weak number here is a decisive negative; a strong number is only a licence to measure.

The residual is still quantized at 4 bits (the byte identity from the per-matrix analysis is
unchanged: a 6-bit residual consumes the whole budget). So the real question is whether a shared
basis can capture enough energy that a 4-bit residual becomes acceptable. Rule of thumb from the
measured ladder: plain 4-bit error is 4.20x plain 6-bit, so the low-rank part must capture a large
fraction of the energy to claw that back.

Also reports, for the record, the pairwise principal-angle overlap between the six per-matrix
top-r subspaces - descriptive, not a gate.

Host CPU only. No GPU, console, SC64, ROM, N64 or timing.
Usage: python3 shared_basis_screen.py [--out JSON]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(SRC))

import pebble25_mixed_quant as ex  # noqa: E402

torch.set_num_threads(4)

GROUP = 64
RANKS = (32, 64, 96, 128, 160, 192, 256, 320, 384)


def quant_bytes(R: int, K: int, bits: int) -> int:
    g = math.ceil(K / GROUP)
    return R * g * GROUP * bits // 8 + R * g * 2


def shared_basis_eq_bytes(R: int, K: int, r: int, n_share: int) -> dict:
    """Bytes for a shared-basis split of n_share matrices, each (R x K), basis rank r.

    V is K x r, stored ONCE at 8 bits. Each matrix stores U_i (R x r) at 8 bits plus a 4-bit
    residual. Shared V bytes are charged to the group and compared against n_share * plain B6.
    """
    g_r = math.ceil(r / GROUP)
    v_B = K * g_r * GROUP * 8 // 8 + K * g_r * 2          # K x r, once
    u_B_each = R * g_r * GROUP * 8 // 8 + R * g_r * 2      # R x r, per matrix
    resid_each = quant_bytes(R, K, 4)
    total = v_B + n_share * (u_B_each + resid_each)
    plain = n_share * quant_bytes(R, K, 6)
    return {"basis_V_B": v_B, "U_each_B": u_B_each, "residual4_each_B": resid_each,
            "total_B": total, "plain6_group_B": plain, "ratio_vs_plain6": total / plain}


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None

    model, _tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    names = sorted(n for n in params if n.endswith(".mixer.in_proj.weight"))
    Ws = {n: params[n].detach().float().clone() for n in names}
    print(f"{len(names)} in_proj matrices: {[n.split('.')[1] for n in names]}", flush=True)

    R, K = Ws[names[0]].shape
    assert all(w.shape == (R, K) for w in Ws.values()), "in_proj shapes differ"

    # Optimal shared input subspace: top eigenvectors of sum_i W_i^T W_i.
    gram = torch.zeros(K, K, dtype=torch.float64)
    total_energy = 0.0
    for w in Ws.values():
        wd = w.double()
        gram += wd.T @ wd
        total_energy += float((wd * wd).sum())
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    cum = torch.cumsum(evals, 0) / evals.sum()

    rows = []
    for r in RANKS:
        if r > K:
            continue
        be = shared_basis_eq_bytes(R, K, r, len(names))
        rows.append({
            "rank": r,
            "energy_captured_by_shared_basis": float(cum[r - 1]),
            "residual_energy_fraction": float(1.0 - cum[r - 1]),
            **be,
            "fits_equal_bytes": be["ratio_vs_plain6"] <= 1.0,
        })

    # Largest shared rank that still fits equal bytes.
    fitting = [x for x in rows if x["fits_equal_bytes"]]
    best = max(fitting, key=lambda x: x["rank"]) if fitting else None

    # Descriptive: pairwise principal-angle overlap of per-matrix top-64 subspaces.
    k_dim = 64
    subs = {}
    for n, w in Ws.items():
        _u, _s, vh = torch.linalg.svd(w, full_matrices=False)
        subs[n] = vh[:k_dim].T.double()          # K x k_dim
    pair = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            # cosines of principal angles; mean cos^2 over the k_dim directions is the
            # average overlap of the two subspaces
            s = torch.linalg.svdvals(subs[a].T @ subs[b])
            pair.append({"a": a, "b": b,
                         "mean_cos2": float((s * s).mean()),
                         "min_cos": float(s.min()), "max_cos": float(s.max())})

    doc = {
        "schema": "t64.pebble25.shared_basis_screen.v1",
        "bead": "b-q9020-followup-7b",
        "seat": "tensor64-lead",
        "purpose": ("does a shared input-side low-rank basis across the six mixer.in_proj "
                    "matrices raise the affordable rank enough to make a 4-bit residual viable?"),
        "evidence_class": ("HOST-STATIC exact linear algebra on the real checkpoint weights; "
                           "energy fraction is an UPPER BOUND on any shared-basis scheme, "
                           "NOT a KL/argmax result, NOT a timing result"),
        "group": names, "shape": [R, K], "n_share": len(names),
        "byte_model": ("V (K x r) stored once at 8-bit + fp16 group-64 scales; U_i (R x r) 8-bit "
                       "per matrix; residual 4-bit per matrix; compared against n_share * plain B6"),
        "rank_cap_note": ("per-matrix analysis capped rank at 64 of 608 because group-64 factor "
                          "scales jump in 64-column blocks; sharing V amortises that basis cost 6x"),
        "max_fitting_shared_rank": None if best is None else best["rank"],
        "energy_at_max_fitting_rank": None if best is None else best["energy_captured_by_shared_basis"],
        "energy_needed_to_justify_4bit_residual": (
            "informal: plain 4-bit is 4.20x plain 6-bit error, so the low-rank part must carry the "
            "bulk of the energy for the residual to be cheap; rank-level energy >= ~0.9 is the "
            "region worth measuring"),
        "rows": rows,
        "pairwise_top64_subspace_overlap": pair,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 1),
        "not_claimed": ["no KL, argmax or gate statistic",
                        "energy fraction is an upper bound, not an achieved result",
                        "no hardware timing or throughput"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=1) + "\n")

    print(f"\n{'rank':>5} {'energy':>8} {'resid':>7} {'ratio_vs_plain6':>16} {'fits':>6}")
    for x in rows:
        print(f"{x['rank']:>5} {x['energy_captured_by_shared_basis']:>8.4f} "
              f"{x['residual_energy_fraction']:>7.4f} {x['ratio_vs_plain6']:>16.3f} "
              f"{'yes' if x['fits_equal_bytes'] else 'no':>6}")
    print(f"\nmax fitting shared rank: {doc['max_fitting_shared_rank']} "
          f"at energy {doc['energy_at_max_fitting_rank']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
