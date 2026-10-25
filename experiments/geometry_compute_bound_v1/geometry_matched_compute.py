#!/usr/bin/env python3
"""ANALYTIC active-MAC / KV / weight arithmetic for the ten dense geometries of the ChatGPT geometry thread
(zd 20261025-011139-29e8, report docs/research_notes/2026-10-25_geometry_compute_bound_chatgpt_report_v1.md).

Two bases, because the thread charges K and V projections on every layer application while the production
kernel computes Wk/Wv only in the first loop of a pack (docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md,
finding 1: e_step runs Wk and Wv only when r == 0):
  share_kv=False  the thread's basis (K/V on all L = U*R applications, one KV cache per application)
  share_kv=True   production semantics for recurrent rows (K/V once per unique block, cache per unique block)
Arithmetic only: no latency, no training result.
"""
import json
import sys

HEAD_DIM = 64
CONTEXT = 256
VOCAB = 8192
# id: (d_model, query heads, kv heads, ffn, unique blocks U, passes R)
GEOMETRIES = {"A": (512, 8, 2, 1152, 11, 2), "B": (448, 7, 1, 1344, 12, 2), "C": (512, 8, 2, 1344, 20, 1),
              "D": (512, 8, 2, 1344, 10, 2), "E": (448, 7, 1, 1216, 13, 2), "F": (576, 9, 3, 1440, 8, 2),
              "H": (512, 8, 1, 1376, 10, 2), "G": (384, 6, 2, 1376, 14, 2), "I": (640, 10, 2, 1504, 7, 2),
              "J": (768, 12, 3, 1696, 5, 2)}
REPORT_TARGET = 63_832_064


def block_params(d, hkv, f):
    return {"qo": 2 * d * d, "kv": 2 * d * hkv * HEAD_DIM, "ffn": 3 * d * f}


def active_macs(g, share_kv):
    d, _, hkv, f, U, R = g
    p = block_params(d, hkv, f)
    L = U * R
    kv_apps = U if share_kv else L
    return L * (p["qo"] + p["ffn"] + 2 * d * CONTEXT) + kv_apps * p["kv"] + VOCAB * d


def kv_cache_kib(g, share_kv):
    d, _, hkv, _, U, R = g
    return 2 * (U if share_kv else U * R) * hkv * HEAD_DIM * CONTEXT / 1024


def unique_trunk_params(g):
    d, _, hkv, f, U, _ = g
    return U * sum(block_params(d, hkv, f).values())


def table(share_kv):
    anchor = active_macs(GEOMETRIES["D"], share_kv)
    return {k: {"macs": active_macs(g, share_kv), "dev_vs_D_pct": (active_macs(g, share_kv) - anchor) / anchor * 100,
                "kv_kib": kv_cache_kib(g, share_kv), "unique_trunk_params": unique_trunk_params(g)}
            for k, g in GEOMETRIES.items()}


if __name__ == "__main__":
    json.dump({"report_basis": table(False), "shared_kv_basis": table(True)}, sys.stdout, indent=1)
    print()
