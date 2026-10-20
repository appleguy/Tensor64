#!/usr/bin/env python3
"""Broad SIM v2.3 architecture sweep (owner Q4, 2026-10-19).

Imports the capacity-candidate generator unchanged and samples >= 20,000 valid candidates over every knob it models.
Everything here is SIM (v2.3) / ANALYTIC; no physical run, no quality claim. Calibration is the snapshot embedded in the
v3 predictions.json, so re-evaluating the v3 candidates through this driver reproduces v3 exactly (see test).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import capacity_candidates_v1 as cc

ROOT = cc.ROOT
V3_DIR = ROOT / "codesign/results/capacity-candidates-v3"
HEAD_DIMS = (64, 128)
D_CHOICES = tuple(range(384, 1025, 64))
MAX_MS = 1500.0   # rows slower than this are outside every gate of interest (counted as a rejection reason)

FMT_NONINT4 = ("INT2", "INT8", "INT4_ROW_SCALE")


# --------------------------------------------------------------------------- calibration / evaluation
def load_calibration(v3_dir: Path = V3_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    pred = json.loads((v3_dir / "predictions.json").read_text())
    return pred["calibration_snapshot"], pred["stream_fit_snapshot"]


def normalize_candidate(c: dict[str, Any], i: int = 0) -> dict[str, Any]:
    """Same defaulting `capacity_candidates_v1.run(--candidates)` applies to input candidates."""
    c = json.loads(json.dumps(c))
    c.setdefault("id", f"input_{i:04d}")
    c.setdefault("family", "custom")
    c.setdefault("weight_formats", {"resident": "INT4", "streamed": "INT4", "experts": "INT4", "lookup": "INT4"})
    c.setdefault("extensions", {})
    c["config"] = {**cc._config(), **c["config"]}
    return c


def evaluate(c: dict[str, Any], cal: dict[str, Any], sfit: dict[str, Any]) -> dict[str, Any]:
    r = cc.evaluate_candidate(c, cal, sfit, sim_version="v2.3")
    r["in_sample_correction"] = cc.in_sample_correction(r)
    return r


def compact(r: dict[str, Any], source: str) -> dict[str, Any]:
    """Keep what the frontier / sensitivity / vetting analysis needs; drop the per-stage uncertainty bulk."""
    c, m = r["compute"], r["memory"]
    ic = r.get("in_sample_correction")
    return {
        "id": r["id"], "source": source, "family": r["family"], "scenario_label": r["scenario_label"],
        "config": r["config"], "extensions": r["extensions"], "weight_formats": r["weight_formats"],
        "parameters": {k: r["parameters"][k] for k in ("unique_total", "active_per_token", "resident_dense", "lookup_tables")},
        "compute": {"ms_per_token": c["ms_per_token"], "lo80_ms": c["lo80_ms"], "hi80_ms": c["hi80_ms"],
                    "resource_ms": c["resource_ms"], "pi_bytes_per_token": c["pi_bytes_per_token"],
                    "stage_ms_per_token": {k: {"ms": v["ms"], "evidence_label": v["evidence_label"]}
                                           for k, v in c["stage_ms_per_token"].items()}},
        "memory": {k: m[k] for k in ("rdram_highwater_bytes", "rdram_feasible", "sc64_feasible", "stretch_feasible",
                                     "rdram_overshoot_bytes", "sc64_overshoot_bytes", "sd_bytes",
                                     "sc64_total_with_8mib_reserve_bytes")},
        "in_sample_ms": ic["ms"] if ic else None,
        "extrapolated": bool(int(r["config"]["d_model"]) != cc.D0 or int(r["config"]["n_physical_layers"]) != cc.L0
                             or int(r["config"]["loops"]) != cc.LOOPS0
                             or int(r["config"]["shared_ffn_hidden"]) != cc.F0 or r["scenario_label"] != cc.LABEL),
        "binding": cc.binding_resource(r),
    }


# --------------------------------------------------------------------------- sampler
def latin_hypercube(n: int, dims: int, rng: random.Random) -> list[list[float]]:
    cols = []
    for _ in range(dims):
        col = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(col)
        cols.append(col)
    return [[cols[d][i] for d in range(dims)] for i in range(n)]


def _pick(u: float, choices: tuple | list):
    return choices[min(len(choices) - 1, int(u * len(choices)))]


def _span(u: float, lo: int, hi: int, step: int) -> int:
    return lo + step * min((hi - lo) // step, int(u * ((hi - lo) // step + 1)))


def _fmt_set(u: float, v: float) -> tuple[str, str, str, str]:
    """(resident, streamed, experts, lookup) weight formats; INT4 dominates, others keep their scenario labels."""
    res = "INT4" if u < .70 else _pick((u - .70) / .30, FMT_NONINT4)
    alt = "INT4" if v < .85 else "INT2"
    return res, alt, alt, "INT4" if v < .93 else "INT2"


STRUCTURES = ("dense", "moe", "pingpong", "streamed_ffn", "extras")
STRUCT_WEIGHTS = (.30, .20, .25, .12, .13)
NDIM = 24


def _common(u: list[float], cfg: dict[str, Any], ext: dict[str, Any]) -> tuple[str, str, str, str]:
    d = _pick(u[0], D_CHOICES)
    hd = 64 if u[1] < .8 else 128
    nh = max(1, d // hd)
    # 85% of draws pick a GQA-consistent n_kv_heads; the rest are raw draws so invalid GQA is counted, not hidden.
    divs = [k for k in (1, 2, 3, 4) if nh % k == 0]
    nkv = _pick(u[2] / .85, divs) if u[2] < .85 else _pick((u[2] - .85) / .15, (1, 2, 3, 4))
    cfg.update({"d_model": d, "n_heads": nh, "n_kv_heads": nkv, "head_dim_request": hd})
    cfg["head_rank"] = None if u[3] < .8 else _pick((u[3] - .8) / .2, (64, 128, 256, 512))
    return _fmt_set(u[4], u[5])


def _engram(u: list[float], cfg: dict[str, Any], ext: dict[str, Any], allow_sd: bool = True, force_sd: bool = False) -> bool:
    """Engram placement/size. Returns True when Engram is on."""
    r = u[6]
    if not force_sd and r < .35:
        return False
    if force_sd or (allow_sd and r > .35 + .65 * .5):
        mult = _pick(u[7], (1.5, 3, 6, 9, 12, 14, 16))
        cfg["engram_v2"] = cc._engram_spec(mult)
        clustered = u[8] > .95
        ext.update({"engram_storage": "sd", "sd_random_reads_per_token": 1 if clustered else 8,
                    "sd_pi_bus_reads_per_token": 1 if clustered else 8,
                    "sd_engram_lookup_profile": "clustered_h8" if clustered else "unbatched_h8"})
        if clustered:
            ext["_clustered"] = True
    else:
        mult = _pick(u[7], (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0))
        cfg["engram_v2"] = cc._engram_spec(mult)
        ext["engram_storage"] = "sdram"
    return True


def sample_candidate(structure: str, u: list[float], idx: int) -> dict[str, Any]:
    cfg = cc._config()
    ext: dict[str, Any] = {}
    fr, fs, fe, fl = _common(u, cfg, ext)
    formats = {"resident": fr, "streamed": fs, "experts": fe, "lookup": fl}
    needs: list[str] = []
    cfg["n_physical_layers"] = 1 + min(7, int(u[9] * 8))
    cfg["loops"] = 1 + min(7, int(u[10] * 8))
    cfg["shared_ffn_hidden"] = _span(u[11], 256, 3072, 64)
    scenario = None
    family = "sweep_" + structure
    engram_on = False
    if structure == "dense":
        engram_on = _engram(u, cfg, ext)
    elif structure == "extras":
        engram_on = _engram(u, cfg, ext)
        if u[12] < .5:
            e = _pick(u[13], (128, 256, 512))
            ext.update({"per_layer_embedding_dim": e,
                        "lookup_row_bytes_per_token": cfg["n_physical_layers"] * cc.q4_bytes(e)})
            needs.append("per-layer embeddings")
        else:
            ext["per_loop_lora_rank"] = _pick(u[13], (2, 4, 8))
            needs.append("per-loop LoRA deltas")
    elif structure == "moe":
        cfg["shared_ffn_hidden"] = _span(u[11], 256, 1536, 64)
        cfg["use_moe"] = True
        cfg["num_experts"] = _pick(u[12], (4, 8, 16, 32, 64, 128))
        cfg["expert_ffn_hidden"] = _span(u[13], 256, 1536, 64)
        cfg["top_k"] = _pick(u[14], (1, 2, 3))
        cfg["route_mode"] = "per_layer" if u[15] < .8 else "per_step"
        source = _pick(u[16], ("prev_token", "at_layer", "early_layer", "token_id_hash"))
        cfg["moe_route_source"] = source if source in ("prev_token", "early_layer") else "current"
        held = u[17] < .75
        ext.update({"expert_held_across_loops": held, "moe_source_semantics": source})
        if u[18] < .5 and source == "prev_token" and held:
            ext.update({"cache_maintenance": "cpu_read_ranges", "cpu_read_range_bytes": 0})
        needs.append("physical streamed expert scheduler / load distribution")
        if source == "token_id_hash":
            needs.append("token_id_hash router implementation")
            scenario = "ANALYTIC-FROZEN-PREDICTION"
        engram_on = _engram(u, cfg, ext)
    elif structure == "pingpong":
        groups = _pick(u[12], (2, 3, 4))
        cfg["core_resident"] = False
        cfg["n_groups"] = groups
        cfg["n_physical_layers"] = 1 + min(3, int(u[9] * 4))     # layers per ping-pong group
        loops = cfg["loops"]
        cfg["loops_per_group"] = [1 + min(loops - 1, int(((u[13] + k * .6180339887) % 1.0) * loops)) for k in range(groups)]
        cfg["loops"] = max(cfg["loops_per_group"])
        cfg["shared_ffn_hidden"] = _span(u[11], 256, 2048, 64)
        policy = "ring" if u[14] < .6 else "group_depth1"
        ext["core_stream_policy"] = policy
        if policy == "ring":
            ext["core_spare_slots"] = 1 + (u[15] > .8)
        ext["cache_maintenance"] = "cpu_read_ranges" if u[16] < .6 else "hitops_x5path"
        if ext["cache_maintenance"] == "cpu_read_ranges":
            ext["cpu_read_range_bytes"] = 8192
        needs.append("physical ping-pong core runtime")
        engram_on = _engram(u, cfg, ext, force_sd=u[17] < .6)
        if u[19] < .3:   # external per-pass / per-layer streamed FFN on top of the ping-pong core
            ext["streamed_ffn"] = {"hidden": _span(u[20], 256, 1536, 64), "frequency": "per_pass",
                                   "start": "before_previous_pass", "reuse_count": 1}
    elif structure == "streamed_ffn":
        cfg["shared_ffn_hidden"] = _span(u[11], 256, 1024, 64)
        freq = "per_layer" if u[12] < .5 else "per_pass"
        cfg["n_groups"] = 1
        if u[13] < .5:
            cfg["core_resident"] = False
            cfg["n_groups"] = 2
            cfg["loops_per_group"] = [cfg["loops"], cfg["loops"]]
            ext.update({"core_stream_policy": "group_depth1" if u[14] < .7 else "ring", "core_spare_slots": 1,
                        "cache_maintenance": "cpu_read_ranges" if u[15] < .5 else "hitops_x5path"})
            if ext["cache_maintenance"] == "cpu_read_ranges":
                ext["cpu_read_range_bytes"] = 8192
            if ext["core_stream_policy"] == "group_depth1":
                ext.pop("core_spare_slots")
        hidden = _span(u[16], 256, 2048, 64)
        total_loops = sum(cc._group_loops(cfg))
        ext["streamed_ffn"] = {"hidden": hidden, "frequency": freq,
                               "start": "before_layer" if freq == "per_layer" else "before_previous_pass",
                               "reuse_count": total_loops if freq == "per_layer" else 1}
        needs.append("streamed unshared FFN runtime/kernel")
        engram_on = _engram(u, cfg, ext)
    # scenario label rules mirror the generator: any non-INT4 format or ANALYTIC mechanism is a scenario row.
    if any(v != "INT4" for v in formats.values()) or scenario:
        scenario = scenario or "ANALYTIC-FROZEN-PREDICTION"
        if any(v == "INT2" for v in formats.values()):
            needs.append("INT2 QAT/runtime/kernel")
    if ext.pop("_clustered", False):
        scenario = "ANALYTIC-SCENARIO: locality-preserving Engram hashing"
        needs.append("locality-preserving Engram hashing")
    cand = cc.make_candidate(f"sw{idx:06d}_{structure}", family, cfg, weight_formats=formats, extensions=ext,
                             needs_trainer_work=needs, trainer_ready=not needs)
    if scenario:
        cand["scenario"] = scenario
    cand["_sampler_structure"] = structure
    return cand


def validate(cand: dict[str, Any]) -> str | None:
    """Return a rejection reason, or None. Runs before any evaluation."""
    cfg, ext = cand["config"], cand["extensions"]
    d, nh, nkv = int(cfg["d_model"]), int(cfg["n_heads"]), int(cfg["n_kv_heads"])
    hd = cfg.pop("head_dim_request", None)
    if hd is not None and d % hd:
        return "d_model not divisible by head_dim"
    if d % nh:
        return "d_model not divisible by n_heads"
    if nh % nkv:
        return "n_heads not divisible by n_kv_heads (GQA)"
    if nkv > nh:
        return "n_kv_heads > n_heads"
    loops_pg = cfg.get("loops_per_group")
    if loops_pg is not None:
        if len(loops_pg) != int(cfg["n_groups"]) or any(x < 1 or x > int(cfg["loops"]) for x in loops_pg):
            return "loops_per_group inconsistent with n_groups/loops"
    if cfg.get("use_moe"):
        if int(cfg["top_k"]) > int(cfg["num_experts"]):
            return "top_k > num_experts"
        if ext.get("streamed_ffn") or not cfg.get("core_resident", True):
            return "MoE combined with streamed core/FFN (not modelled)"
    if ext.get("streamed_ffn") and cfg.get("use_moe"):
        return "streamed_ffn combined with MoE (not modelled)"
    if ext.get("engram_storage") == "sd" and not cfg.get("engram_v2"):
        return "SD Engram without Engram"
    if ext.get("core_stream_policy") == "ring" and cfg.get("core_resident", True):
        return "ring policy on a resident core"
    if not cfg.get("core_resident", True) and int(cfg["n_groups"]) < 2:
        return "streamed core needs >= 2 groups"
    if cfg.get("head_rank") is not None and int(cfg["head_rank"]) >= min(d, cc.VOCAB):
        return "head_rank >= min(d_model, vocab)"
    return None


def post_reject(r: dict[str, Any]) -> str | None:
    m = r["memory"]
    if not m["stretch_feasible"]:
        if r["memory"]["rdram_overshoot_bytes"] > cc.RDRAM_LIMIT * cc.STRETCH_FRACTION:
            return "RDRAM beyond +10% stretch"
        return "SC64 SDRAM beyond +10% stretch"
    if m["sd_bytes"] > cc.SD_TARGET_BYTES:
        return "SD tables > 512 MB"
    if r["compute"]["ms_per_token"] > MAX_MS:
        return f"ms/token > {int(MAX_MS)}"
    return None


def sweep(n_valid: int, seed: int, cal: dict, sfit: dict, batch: int = 2000, max_batches: int = 400) -> dict[str, Any]:
    rng = random.Random(seed)
    rej_pre: Counter = Counter()
    rej_post: Counter = Counter()
    rej_err: Counter = Counter()
    rows: list[dict[str, Any]] = []
    idx = 0
    attempted = 0
    for _ in range(max_batches):
        if len(rows) >= n_valid:
            break
        lhs = {s: latin_hypercube(max(1, round(batch * w)), NDIM, rng) for s, w in zip(STRUCTURES, STRUCT_WEIGHTS)}
        for s in STRUCTURES:
            for u in lhs[s]:
                idx += 1
                attempted += 1
                cand = sample_candidate(s, u, idx)
                why = validate(cand)
                if why:
                    rej_pre[why] += 1
                    continue
                cand = normalize_candidate(cand)
                try:
                    res = evaluate(cand, cal, sfit)
                except Exception as e:   # noqa: BLE001 - counted, not hidden
                    rej_err[f"{type(e).__name__}: {str(e)[:60]}"] += 1
                    continue
                why = post_reject(res)
                if why:
                    rej_post[why] += 1
                    continue
                rows.append(compact(res, "sampled"))
    return {"rows": rows, "attempted": attempted, "rejected_before_eval": dict(rej_pre),
            "rejected_after_eval": dict(rej_post), "eval_errors": dict(rej_err)}


# --------------------------------------------------------------------------- frontiers
def frontier_fast(rows: list[dict[str, Any]], max_ms: float, stretch: bool, metric: str = "unique_total") -> list[dict[str, Any]]:
    """Same dominance rule as capacity_candidates_v1.pareto, O(n log n)."""
    pool = [r for r in rows if cc._mem_ok(r, stretch) and r["compute"]["ms_per_token"] <= max_ms]
    pool.sort(key=lambda r: (r["compute"]["ms_per_token"], -r["parameters"][metric]))
    out, best = [], -1.0
    i = 0
    while i < len(pool):
        j = i
        while j < len(pool) and pool[j]["compute"]["ms_per_token"] == pool[i]["compute"]["ms_per_token"]:
            j += 1
        grp = pool[i:j]
        top = max(r["parameters"][metric] for r in grp)
        if top > best:
            out.extend(r for r in grp if r["parameters"][metric] == top)
            best = top
        i = j
    return out


def int4_eligible(r: dict[str, Any]) -> bool:
    """Mirror of pareto_int4's filter on compact rows."""
    if any(r["weight_formats"].get(k, "INT4") != "INT4" for k in ("resident", "streamed", "experts", "lookup")):
        return False
    if "ANALYTIC-FROZEN-PREDICTION" in str(r["scenario_label"]):
        return False
    return not any("ANALYTIC-FROZEN-PREDICTION" in str(s.get("evidence_label", ""))
                   for s in r["compute"]["stage_ms_per_token"].values())


def short_config(r: dict[str, Any]) -> str:
    c, e, f = r["config"], r["extensions"], r["weight_formats"]
    bits = [f"d{c['d_model']}h{c['n_heads']}kv{c['n_kv_heads']}", f"L{c['n_physical_layers']}", f"x{c['loops']}",
            f"ffn{c['shared_ffn_hidden']}"]
    if c.get("n_groups", 1) > 1:
        bits.append(f"g{c['n_groups']}[{','.join(map(str, c.get('loops_per_group') or []))}]")
    if not c.get("core_resident", True):
        bits.append(f"core:{e.get('core_stream_policy', 'group_depth1')}+{e.get('core_spare_slots', 0)}/{e.get('cache_maintenance', 'hitops_x5path')}")
    if c.get("use_moe"):
        bits.append(f"moe e{c['num_experts']}f{c['expert_ffn_hidden']}k{c['top_k']} {e.get('moe_source_semantics')}"
                    f"{'/held' if e.get('expert_held_across_loops', True) else '/refetch'}")
    if c.get("engram_v2"):
        rows0 = c["engram_v2"]["rows"][0]
        bits.append(f"engram{rows0 / 98304:g}x@{e.get('engram_storage', 'sdram')}")
    if c.get("head_rank"):
        bits.append(f"hrank{c['head_rank']}")
    if e.get("streamed_ffn"):
        bits.append(f"sffn{e['streamed_ffn']['hidden']}/{e['streamed_ffn']['frequency']}")
    if e.get("per_layer_embedding_dim"):
        bits.append(f"ple{e['per_layer_embedding_dim']}")
    if e.get("per_loop_lora_rank"):
        bits.append(f"lora{e['per_loop_lora_rank']}")
    if set(f.values()) != {"INT4"}:
        bits.append("fmt:" + "/".join(f"{k[0]}={v}" for k, v in f.items() if v != "INT4"))
    return " ".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-valid", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "codesign/results/sim-broad-sweep-v1")
    a = ap.parse_args()
    t0 = time.time()
    cal, sfit = load_calibration()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    v3 = json.loads((V3_DIR / "candidates.json").read_text())["candidates"]
    anchors = [compact(evaluate(normalize_candidate(c, i), cal, sfit), "v3_anchor") for i, c in enumerate(v3)]
    sw = sweep(a.n_valid, a.seed, cal, sfit)
    out = {"label": "SIM v2.3 broad sweep", "seed": a.seed, "runtime_s": time.time() - t0,
           "attempted": sw["attempted"], "valid_sampled": len(sw["rows"]), "anchors": len(anchors),
           "rejected_before_eval": sw["rejected_before_eval"], "rejected_after_eval": sw["rejected_after_eval"],
           "eval_errors": sw["eval_errors"]}
    (a.out_dir / "sweep_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (a.out_dir / "rows.json").write_text(json.dumps({"anchors": anchors, "sampled": sw["rows"]}) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
