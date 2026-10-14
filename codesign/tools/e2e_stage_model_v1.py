#!/usr/bin/env python3
"""Per-stage calibrated cost model for the e2e decoder family (SIM label).

Subcommands
  calibrate : ingest physical training telemetry -> primitive coefficient table (JSON).
  predict   : table + target config -> frozen prediction file (per-stage ms, ms/token with 80% PI, RDRAM high-water).
  score     : frozen prediction + physical strict JSON -> residual table.

Training data (never held-out data): e2e L30 hw_run2 per-stage ticks (shape F=1024, 4 loops) and Sol3 v2 per-matrix block
telemetry (used only as an independent cross-check of per-call and per-element coefficients; its stage accounting differs).
Ticks are raw CP0 Count at the nominal 46.875 MHz; the same basis is used for predictions and scores, a calibrated factor
is applied to both sides identically (see --clock-factor).

Model: every stage is (coefficient fitted at training shape) x (analytic work count at target shape). Counts:
  P = 3*loops passes; MAC/rows/cols of each linear call; attention calls = P; context n of each decoded token.
"""
from __future__ import annotations
import argparse, hashlib, json, math, subprocess, sys
from pathlib import Path

HZ = 46_875_000
D, NH, HD, CTX, VOCAB, LAYERS = 512, 8, 64, 128, 8192, 3
STAGES = ["embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax"]
Z80 = 1.2815515655446004  # two-sided 80% normal quantile


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()
def git_head(root: Path) -> str: return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def counts(F: int, loops: int) -> dict:
    """Per-decode-token work counts (body excludes the tied 8192x512 head)."""
    P = LAYERS * loops
    pass_mats = [(512, 512)] * 2 + [(F, 512)] * 2 + [(512, F)]          # q,o,gate,up,down (rows, cols)
    kv_mats = [(128, 512)] * 2 * LAYERS                               # k,v once per layer (loop 0 only)
    mats = pass_mats * P + kv_mats
    return {
        "P": P, "attn_calls": P, "linear_calls": len(mats),
        "mac": sum(r * c for r, c in mats), "rows": sum(r for r, c in mats), "cmds": sum(c // 64 for r, c in mats),
        "quant_elems": sum(c for r, c in mats),
        "norm_blocks": 2 * P,
        "rope_heads": NH * P + 2 * LAYERS,
        "act_swiglu_elems": F * P, "act_resid_elems": D * P,
        "head": {"mac": VOCAB * D, "rows": VOCAB, "cmds": D // 64, "quant_elems": D},
    }


def mean(x): return sum(x) / len(x)


def calibrate(strict: Path, prompts: Path, sol3: Path, root: Path) -> dict:
    S = json.loads(strict.read_text()); PR = json.loads(prompts.read_text())["prompts"]
    n_prompts, gen = len(S["prompts"]), len(S["prompts"][0]["token_ids"])
    lens = [len(p["ids"]) for p in PR]
    c = counts(1024, 4); h = c["head"]
    dec = {s: mean([p["stage_ms_per_decode_token"][s] for p in S["prompts"]]) for s in STAGES}
    pre = {s: mean([p["stage_ms_per_prefill_token"][s] for p in S["prompts"]]) for s in STAGES}
    co = {}; notes = {}
    # quant: per element from prefill (body only); head quant checked from decode-prefill difference.
    q_el = pre["quant"] / c["quant_elems"]
    co["quant_ms_per_elem"] = q_el
    notes["quant_head_check_ms"] = {"decode_minus_prefill": dec["quant"] - pre["quant"], "predicted_head": q_el * h["quant_elems"]}
    # gemv: exact 2x2 solve ms = A*MAC + B*rows from body and head (cmds are collinear with MAC/rows mix; folded in A,B).
    a1, b1, y1 = c["mac"], c["rows"], dec["gemv"]; a2, b2, y2 = h["mac"], h["rows"], dec["head"]
    det = a1 * b2 - a2 * b1
    A = (y1 * b2 - y2 * b1) / det; B = (a1 * y2 - a2 * y1) / det
    co["gemv_ms_per_mac_A"] = A; co["gemv_ms_per_row_B"] = B
    co["gemv_ms_per_mac_only"] = dec["gemv"] / c["mac"]           # alternative: MAC-proportional
    co["gemv_head_ms_per_mac_only"] = dec["head"] / h["mac"]
    # epilogue: body per row from prefill; head per row from decode remainder.
    co["epi_body_ms_per_row"] = pre["epilogue"] / c["rows"]
    co["epi_head_ms_per_row"] = (dec["epilogue"] - co["epi_body_ms_per_row"] * c["rows"]) / h["rows"]
    # norm: per (add+rmsnorm) block from prefill; final norm = decode - prefill.
    co["norm_ms_per_block"] = pre["norm"] / c["norm_blocks"]
    co["norm_final_ms"] = dec["norm"] - pre["norm"]
    # rope: per head (8 q heads per pass + 2 k heads per layer) from decode.
    co["rope_ms_per_head"] = dec["rope"] / c["rope_heads"]
    co["embed_ms"] = dec["embed"]; co["kvstore_ms"] = dec["kvstore"]; co["argmax_ms"] = dec["argmax"]
    for s in ("aquant", "akey", "aval", "afin"): co[f"{s}_ms_per_call"] = dec[s] / c["attn_calls"]
    # asoft: ms per attention call = alpha + beta*n with n the mean context over the measured tokens.
    pts = []
    for i, p in enumerate(S["prompts"]):
        L = lens[i]
        pts.append((L + (gen - 1) / 2.0, p["stage_ms_per_decode_token"]["asoft"] / c["attn_calls"]))
        pts.append((L / 2.0, p["stage_ms_per_prefill_token"]["asoft"] / c["attn_calls"]))   # prefill: n = 1..L-1 (mean L/2)
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    mx, my = mean(xs), mean(ys)
    beta = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs); alpha = my - beta * mx
    res = [y - (alpha + beta * x) for x, y in pts]
    co["asoft_ms_per_call_alpha"] = alpha; co["asoft_ms_per_call_per_ctx_beta"] = beta
    notes["asoft_fit"] = {"points_n_vs_ms_per_call": pts, "max_abs_resid_ms_per_call": max(abs(r) for r in res), "n_points": len(pts)}
    # act: SwiGLU F elements + residual-add D elements per pass; split from Sol3 per-element ratio (independent source).
    S3 = json.loads(sol3.read_text()); rows = S3["stage_rows_raw_ticks_and_nominal_ms"]
    def s3(stage): return mean([r["ticks"] for r in rows if r["variant"] == "independent" and r["stage"] == stage])
    ratio = (s3("residual_ffn") / 512.0) / (s3("swiglu") / 1024.0)
    u = dec["act"] / c["P"] / (1024 + ratio * 512)
    co["act_ms_per_swiglu_elem"] = u; co["act_resid_to_swiglu_elem_cost_ratio"] = ratio
    # Sol3 cross-source diagnostics (per-linear-call total ticks include quant+RSP+finish; accounting differs from e2e stages).
    s3calls = {m: s3(m) for m in ("q", "k", "v", "o", "gate", "up", "down")}
    notes["sol3_v2_per_call_ticks"] = s3calls
    shapes = {"q": (512, 512), "o": (512, 512), "k": (128, 512), "v": (128, 512), "gate": (1024, 512), "up": (1024, 512), "down": (512, 1024)}
    notes["sol3_v2_ticks_per_mac"] = {m: s3calls[m] / (r * cc) for m, (r, cc) in shapes.items()}
    notes["sol3_v2_quant_ticks_per_elem"] = S3["linear_raw_counts_and_ticks"]["independent"]["block"]["quant_ticks"] / (4 * (6 * 512 + 1024))
    notes["e2e_quant_ticks_per_elem"] = q_el * HZ / 1000.0
    notes["sol3_v2_swiglu_ticks_per_elem"] = s3("swiglu") / 1024.0
    notes["e2e_act_ticks_per_swiglu_elem_incl_resid"] = u * HZ / 1000.0
    notes["sol3_k_rsp_ticks_per_attn_call"] = S3["attention_raw_counts_and_ticks"]["independent"]["k_rsp_ticks"] / 4
    notes["e2e_akey_ticks_per_attn_call"] = co["akey_ms_per_call"] * HZ / 1000.0
    # in-sample reproduction of the training stage means (must be ~exact; sanity only).
    pred = predict_stages(co, 1024, 4, lens, gen)
    insample = {s: {"pred_ms": pred["stage_ms_mean"][s], "meas_ms": dec[s]} for s in STAGES}
    return {"schema": "tensor64-e2e-stage-primitives-v1", "label": "SIM calibration from MEASURED-PHYS training telemetry",
            "code_git_head": git_head(root), "clock_basis": "raw CP0 Count at nominal 46,875,000 Hz",
            "training": {"role": "TRAINING only", "e2e_strict_json": str(strict), "e2e_strict_sha256": sha(strict),
                         "rom_sha256": S["rom_sha256"], "shape": {"ffn": 1024, "loops": 4, "layers": 3, "d": 512, "vocab": 8192},
                         "prompt_lens": lens, "gen": gen, "n_prompts": n_prompts,
                         "sol3_v2_strict_json": str(sol3), "sol3_v2_strict_sha256": sha(sol3), "sol3_rom_sha256": S3["rom_sha256"]},
            "coefficients": co, "diagnostics": notes, "in_sample_decode_stage_ms": insample,
            "validated_feature_range": {"ffn": [1024, 1024], "loops": [4, 4], "ctx_n": [min(lens), max(lens) + gen - 1],
                                        "gemv_shapes_MxK": [[512, 512], [128, 512], [1024, 512], [512, 1024], [8192, 512]]}}


def predict_stages(co: dict, F: int, loops: int, lens: list[int], gen: int, variant: str = "primary") -> dict:
    c = counts(F, loops); h = c["head"]
    if variant == "primary":
        gemv = co["gemv_ms_per_mac_A"] * c["mac"] + co["gemv_ms_per_row_B"] * c["rows"]
        head = co["gemv_ms_per_mac_A"] * h["mac"] + co["gemv_ms_per_row_B"] * h["rows"]
    else:  # MAC-proportional alternative decomposition
        gemv = co["gemv_ms_per_mac_only"] * c["mac"]; head = co["gemv_head_ms_per_mac_only"] * h["mac"]
    per_prompt = []
    for L in lens:
        nmean = L + (gen - 1) / 2.0
        st = {
            "embed": co["embed_ms"],
            "norm": co["norm_ms_per_block"] * c["norm_blocks"] + co["norm_final_ms"],
            "quant": co["quant_ms_per_elem"] * (c["quant_elems"] + h["quant_elems"]),
            "gemv": gemv,
            "epilogue": co["epi_body_ms_per_row"] * c["rows"] + co["epi_head_ms_per_row"] * h["rows"],
            "rope": co["rope_ms_per_head"] * c["rope_heads"],
            "kvstore": co["kvstore_ms"],
            "aquant": co["aquant_ms_per_call"] * c["attn_calls"],
            "akey": co["akey_ms_per_call"] * c["attn_calls"],
            "asoft": (co["asoft_ms_per_call_alpha"] + co["asoft_ms_per_call_per_ctx_beta"] * nmean) * c["attn_calls"],
            "aval": co["aval_ms_per_call"] * c["attn_calls"],
            "afin": co["afin_ms_per_call"] * c["attn_calls"],
            "act": co["act_ms_per_swiglu_elem"] * (c["act_swiglu_elems"] + co["act_resid_to_swiglu_elem_cost_ratio"] * c["act_resid_elems"]),
            "head": head,
            "argmax": co["argmax_ms"],
        }
        per_prompt.append(st)
    mean_st = {s: mean([p[s] for p in per_prompt]) for s in STAGES}
    return {"stage_ms_mean": mean_st, "per_prompt": per_prompt, "counts": {k: v for k, v in c.items() if k != "head"}}


# Judgment priors for the 80% half-width (relative, one sigma) of each stage at an extrapolated shape. NOT fitted: first
# held-out use of this model, so coverage is unvalidated. sigma_model = max(|alt - primary|/primary decomposition spread, floor).
FLOOR_REL = {"embed": 0.03, "norm": 0.05, "quant": 0.05, "gemv": 0.04, "epilogue": 0.05, "rope": 0.05, "kvstore": 0.03, "aquant": 0.05,
             "akey": 0.04, "asoft": 0.05, "aval": 0.04, "afin": 0.05, "act": 0.08, "head": 0.03, "argmax": 0.03}
COMMON_REL = 0.02  # run-to-run/cache-state/clock term shared by all stages


def sizeof_delta(root: Path, F: int, loops: int) -> dict:
    """Host sizeof deltas of e_model/e_state vs the trained default (pointer width cancels in the delta)."""
    src = ("#include <stdio.h>\n#include \"e2e_core.h\"\nint main(void){printf(\"%zu %zu\\n\",sizeof(e_model),sizeof(e_state));return 0;}\n")
    out = {}
    d = root / "benchmarks/n64/e2e_decoder_v1"
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "s.c").write_text(src)
        for key, f, l in (("base", 1024, 4), ("target", F, loops)):
            subprocess.run(["cc", f"-DE_F_CFG={f}", f"-DE_LOOPS_CFG={l}", "-I", str(d), "-o", str(Path(t) / key), str(Path(t) / "s.c")], check=True)
            m, s = map(int, subprocess.check_output([str(Path(t) / key)], text=True).split())
            out[key] = {"sizeof_model": m, "sizeof_state": s}
    return {"d_model": out["target"]["sizeof_model"] - out["base"]["sizeof_model"], "d_state": out["target"]["sizeof_state"] - out["base"]["sizeof_state"]}


def predict(table: dict, F: int, loops: int, blob_bytes: int, prompts: Path, gen: int, root: Path, out: Path) -> dict:
    co = table["coefficients"]; lens = [len(p["ids"]) for p in json.loads(prompts.read_text())["prompts"]]
    prim = predict_stages(co, F, loops, lens, gen, "primary"); alt = predict_stages(co, F, loops, lens, gen, "mac_only")
    stages = {}
    for s in STAGES:
        p, a = prim["stage_ms_mean"][s], alt["stage_ms_mean"][s]
        rel = max(abs(a - p) / p if p else 0.0, FLOOR_REL[s])
        hw = Z80 * rel * p
        stages[s] = {"pred_ms": p, "alt_decomposition_ms": a, "rel_sigma": rel, "lo80_ms": p - hw, "hi80_ms": p + hw}
    tot = sum(v["pred_ms"] for v in stages.values())
    rss = math.sqrt(sum((Z80 * v["rel_sigma"] * v["pred_ms"]) ** 2 for v in stages.values()))
    common = Z80 * COMMON_REL * tot
    half = math.sqrt(rss ** 2 + common ** 2)
    # prompts differ only through asoft; report per-prompt totals
    per_prompt = [{"prompt_len": L, "ms_per_token": sum(p.values())} for L, p in zip(lens, prim["per_prompt"])]
    # RDRAM: training accounted high-water + blob growth (64B-rounded copy) + struct growth.
    base_hw, base_blob = 6_360_384, 5_554_688
    dz = sizeof_delta(root, F, loops)
    rnd = lambda x: (x + 63) // 64 * 64
    hw_pred = base_hw + (rnd(blob_bytes) - rnd(base_blob)) + rnd(dz["d_model"] + 0) + rnd(dz["d_state"] + 0)
    return {"schema": "tensor64-e2e-heldout-prediction-v1", "label": "SIM (frozen before build/run)",
            "frozen_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "code_git_head_at_freeze": git_head(root), "calibration_table_sha256": hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest(),
            "target": {"ffn": F, "loops": loops, "layers": LAYERS, "weights_blob_bytes": blob_bytes, "prompt_lens": lens, "gen": gen, "n_prompts": len(lens)},
            "clock_basis": "raw CP0 Count at nominal 46,875,000 Hz (same basis as training); scores use the same basis",
            "stages_ms_per_decode_token": stages,
            "ms_per_decoded_token": {"pred": tot, "lo80": tot - half, "hi80": tot + half, "tokens_per_s": 1000 / tot,
                                      "interval_method": "per-stage half-width = 1.2816*max(decomposition spread, judgment floor)*pred; combined RSS plus 2% common term; coverage unvalidated"},
            "per_prompt_ms_per_token": per_prompt,
            "rdram_accounted_highwater_bytes": {"pred": hw_pred, "lo": hw_pred - 8192, "hi": hw_pred + 8192,
                                                 "derivation": "training 6,360,384 + 64B-rounded blob growth + sizeof(e_model)+sizeof(e_state) growth", **dz},
            "counts": prim["counts"]}


def score(pred: dict, strict: Path, out_md_json: Path | None) -> dict:
    S = json.loads(strict.read_text())
    rows = {}
    for s in STAGES:
        m = mean([p["stage_ms_per_decode_token"][s] for p in S["prompts"]])
        q = pred["stages_ms_per_decode_token"][s]
        rows[s] = {"pred_ms": q["pred_ms"], "lo80": q["lo80_ms"], "hi80": q["hi80_ms"], "meas_ms": m,
                   "resid_pct": 100 * (q["pred_ms"] - m) / m, "in_interval": q["lo80_ms"] <= m <= q["hi80_ms"]}
    mt = S["mean_ms_per_decoded_token"]; pm = pred["ms_per_decoded_token"]
    hw = int(S["heap"]["rdram_accounted_highwater_bytes"]); ph = pred["rdram_accounted_highwater_bytes"]
    res = {"stages": rows, "ms_per_token": {"pred": pm["pred"], "lo80": pm["lo80"], "hi80": pm["hi80"], "meas": mt,
                                             "resid_pct": 100 * (pm["pred"] - mt) / mt, "in_interval": pm["lo80"] <= mt <= pm["hi80"]},
           "rdram_high_water": {"pred": ph["pred"], "lo": ph["lo"], "hi": ph["hi"], "meas": hw, "resid_bytes": ph["pred"] - hw, "in_interval": ph["lo"] <= hw <= ph["hi"]},
           "stages_in_interval": sum(r["in_interval"] for r in rows.values()), "n_stages": len(rows),
           "per_prompt": [{"name": p["name"], "meas_ms_per_token": p["mean_ms_per_token"], "pred_ms_per_token": pp["ms_per_token"]}
                          for p, pp in zip(S["prompts"], pred["per_prompt_ms_per_token"])],
           "strict_status": S["status"], "rom_sha256": S["rom_sha256"]}
    return res


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--e2e-strict", type=Path, required=True); c.add_argument("--prompts", type=Path, required=True)
    c.add_argument("--sol3-strict", type=Path, required=True); c.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("predict"); p.add_argument("--table", type=Path, required=True); p.add_argument("--ffn", type=int, required=True)
    p.add_argument("--loops", type=int, required=True); p.add_argument("--blob", type=Path, required=True); p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--gen", type=int, default=32); p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score"); s.add_argument("--prediction", type=Path, required=True); s.add_argument("--strict", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        t = calibrate(a.e2e_strict, a.prompts, a.sol3_strict, root); a.out.write_text(json.dumps(t, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: round(v, 6) for k, v in t["coefficients"].items()}, indent=1))
    elif a.cmd == "predict":
        t = json.loads(a.table.read_text())
        r = predict(t, a.ffn, a.loops, a.blob.stat().st_size, a.prompts, a.gen, root, a.out)
        r["inputs"] = {"calibration_table": str(a.table), "calibration_table_file_sha256": sha(a.table), "weights_blob_sha256": sha(a.blob)}
        if a.out.exists(): sys.exit("prediction file is create-only")
        a.out.write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"ms_per_token": r["ms_per_decoded_token"], "rdram": r["rdram_accounted_highwater_bytes"]}, indent=1))
    else:
        r = score(json.loads(a.prediction.read_text()), a.strict, a.out)
        a.out.write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "stages"}, indent=1))


if __name__ == "__main__":
    main()
