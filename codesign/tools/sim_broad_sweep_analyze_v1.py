#!/usr/bin/env python3
"""Analysis of the SIM v2.3 broad sweep: frontiers, beat lists, sensitivity, binding histograms, term vetting.

All numbers are SIM (v2.3) / ANALYTIC; the vocab columns are ANALYTIC-head-scaling. No quality claims.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import capacity_candidates_v1 as cc
import sim_broad_sweep_v1 as sw

PICKS = {
    "A_engram_sd_14x": "strict", "C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr": "strict",
    "B_resident_f1408_engram_6x_sd": "strict", "D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr": "strict",
    "D_pingpong_g3_3_3_f1536_engram_6x_sd_ring_cr": "stretch",
}
GATES = ((667, False), (667, True), (1000, False), (1000, True))


def P(r: dict, metric: str) -> float:
    return r["parameters"][metric]


def ms(r: dict) -> float:
    return r["compute"]["ms_per_token"]


def tier_ok(r: dict, tier: str) -> bool:
    return cc._mem_ok(r, tier == "stretch")


def beats(pick: dict, rows: list[dict], metric: str, tier: str) -> list[dict]:
    out = []
    for r in rows:
        if not tier_ok(r, tier) or r["id"] == pick["id"]:
            continue
        if (P(r, metric) >= 1.05 * P(pick, metric) and ms(r) <= ms(pick)) or \
           (P(r, metric) >= 0.99 * P(pick, metric) and ms(r) <= 0.95 * ms(pick)):
            out.append(r)
    return sorted(out, key=lambda r: (-P(r, metric) / P(pick, metric), ms(r)))


def joint_beats(pick: dict, rows: list[dict], tier: str) -> list[dict]:
    """No worse than the pick on unique AND active params (>= 0.99x) and ms (<= 1.0x), and >= 5% better on one of the three."""
    pu, pa, pm = P(pick, "unique_total"), P(pick, "active_per_token"), ms(pick)
    out = []
    for r in rows:
        if not tier_ok(r, tier) or r["id"] == pick["id"]:
            continue
        u, a, m = P(r, "unique_total"), P(r, "active_per_token"), ms(r)
        if u >= .99 * pu and a >= .99 * pa and m <= pm and (u >= 1.05 * pu or a >= 1.05 * pa or m <= .95 * pm):
            out.append(r)
    return sorted(out, key=lambda r: (-(P(r, "active_per_token") / pa), ms(r)))


# ---- sensitivity (one knob at a time, around a v3 pick)
def perturbations(c: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    cfg = c["config"]

    def variant(name: str, mut) -> None:
        v = copy.deepcopy(c)
        v["id"] = c["id"] + "|" + name
        mut(v)
        out[name.split(":")[0]].append(v)

    d = int(cfg["d_model"])
    for dd in (-64, 64):
        def m(v, dd=dd):
            nd = d + dd
            hd = d // int(cfg["n_heads"])
            v["config"].update({"d_model": nd, "n_heads": nd // hd})
        variant(f"d_model:{dd:+d}", m)
    for dl in (-1, 1):
        def m(v, dl=dl):
            v["config"]["n_physical_layers"] = int(cfg["n_physical_layers"]) + dl
        variant(f"layers:{dl:+d}", m)
    for dl in (-1, 1):
        def m(v, dl=dl):
            lp = cfg.get("loops_per_group")
            if lp:
                nl = [max(1, x + dl) for x in lp]
                v["config"].update({"loops_per_group": nl, "loops": max(nl)})
            else:
                v["config"]["loops"] = max(1, int(cfg["loops"]) + dl)
        variant(f"loops:{dl:+d}", m)
    for df in (-128, 128):
        def m(v, df=df):
            v["config"]["shared_ffn_hidden"] = int(cfg["shared_ffn_hidden"]) + df
        variant(f"shared_ffn:{df:+d}", m)
    if cfg.get("engram_v2"):
        base = cfg["engram_v2"]["rows"][0] / 98304
        for f in (.5, 2.0):
            def m(v, f=f):
                v["config"]["engram_v2"] = cc._engram_spec(base * f)
            variant(f"engram_mult:x{f:g}", m)

        def m(v):
            v["config"]["engram_v2"] = None
            v["extensions"] = {k: x for k, x in v["extensions"].items()
                               if not k.startswith("sd_") and k != "engram_storage"}
        variant("engram:off", m)
    if cfg.get("use_moe"):
        for de in (-128, 128):
            def m(v, de=de):
                v["config"]["expert_ffn_hidden"] = int(cfg["expert_ffn_hidden"]) + de
            variant(f"expert_ffn:{de:+d}", m)
        for ne in (int(cfg["num_experts"]) // 2, int(cfg["num_experts"]) * 2):
            def m(v, ne=ne):
                v["config"]["num_experts"] = ne
            variant(f"num_experts:{ne}", m)

        def m(v):
            v["config"]["top_k"] = int(cfg["top_k"]) + 1
        variant("top_k:+1", m)
    if cfg.get("head_rank") is None:
        def m(v):
            v["config"]["head_rank"] = 256
        variant("head_rank:256", m)
    for fmt in ("INT2", "INT8", "INT4_ROW_SCALE"):
        def m(v, fmt=fmt):
            v["weight_formats"]["resident"] = fmt
            v["scenario"] = "ANALYTIC-FROZEN-PREDICTION"
        variant(f"resident_fmt:{fmt}", m)
    if not cfg.get("core_resident", True):
        def m(v):
            e = v["extensions"]
            e["core_stream_policy"] = "group_depth1" if e.get("core_stream_policy") == "ring" else "ring"
            e.setdefault("core_spare_slots", 1)
        variant("stream_policy:flip", m)
    return out


def sensitivity(pick_cand: dict, cal: dict, sfit: dict, base: dict) -> list[dict]:
    rows = []
    for knob, vs in perturbations(pick_cand).items():
        for v in vs:
            try:
                res = sw.evaluate(sw.normalize_candidate(v), cal, sfit)
            except Exception as e:  # noqa: BLE001
                rows.append({"variant": v["id"].split("|")[1], "error": str(e)[:60]})
                continue
            row = sw.compact(res, "sens")
            dms = ms(row) - ms(base)
            du, da = P(row, "unique_total") - P(base, "unique_total"), P(row, "active_per_token") - P(base, "active_per_token")
            rows.append({"variant": v["id"].split("|")[1], "knob": knob, "ms": ms(row), "d_ms": dms,
                         "d_unique_M": du / 1e6, "d_active_M": da / 1e6,
                         "ms_per_M_active": dms / (da / 1e6) if abs(da) > 1e3 else None,
                         "ms_per_M_unique": dms / (du / 1e6) if abs(du) > 1e3 else None,
                         "strict_ok": cc._mem_ok(row), "stretch_ok": cc._mem_ok(row, True),
                         "rdram": row["memory"]["rdram_highwater_bytes"]})
    return rows


# ---- vocab (ANALYTIC-head-scaling) on frontier rows
def vocab_scaling(r: dict, vocab: int) -> dict:
    d = int(r["config"]["d_model"])
    f = vocab / cc.VOCAB
    head = r["compute"]["stage_ms_per_token"].get("head", {}).get("ms", 0.0)
    dp = (vocab - cc.VOCAB) * d
    bpp = cc.bytes_per_param(r["weight_formats"].get("resident", "INT4"))
    return {"vocab": vocab, "d_ms_head_only": head * (f - 1), "d_params": dp, "d_rdram_B": dp * bpp,
            "rdram_after": r["memory"]["rdram_highwater_bytes"] + dp * bpp,
            "label": "ANALYTIC-head-scaling (head GEMV ms linear in vocab; epilogue/argmax/embedding-gather terms not scaled)"}


# ---- term vetting
LABEL_CLASSES = (("MEASURED-PHYS calibrated stage", cc.LABEL), ("SIM-FIT in-sample (v2.3 captures)", "SIM-FIT from MEASURED-PHYS"),
                 ("SIM discrete-event (PWD5 MEASURED-PHYS)", "SIM discrete-event"),
                 ("SIM-EXTRAP", "SIM-EXTRAP"), ("ANALYTIC-FROZEN-PREDICTION", "ANALYTIC-FROZEN-PREDICTION"),
                 ("ANALYTIC-SCENARIO", "ANALYTIC-SCENARIO"), ("LOWER BOUND (pure MAC)", "LOWER BOUND"),
                 ("MEASURED-PHYS primitive (SD)", "MEASURED-PHYS"))


def label_class(lbl: str) -> str:
    for name, key in LABEL_CLASSES:
        if lbl.startswith(key) or key in lbl[:40]:
            return name
    return lbl[:40]


def domain_distance(r: dict) -> dict:
    """How far the row sits from the SOL5 calibrated shape (d=512, 3 layers, 4 loops, ffn 1024, ctx 128)."""
    c = r["config"]
    passes = int(c["n_physical_layers"]) * sum(cc._group_loops(c))
    return {"d_ratio": int(c["d_model"]) / cc.D0, "passes_ratio": passes / (cc.L0 * cc.LOOPS0),
            "ffn_ratio": int(c["shared_ffn_hidden"]) / cc.F0, "heads_ratio": int(c["n_heads"]) / cc.NH0}


def vet(frontier_rows: list[dict]) -> dict:
    by_label: Counter = Counter()
    by_stage: Counter = Counter()
    stage_label: dict[str, Counter] = defaultdict(Counter)
    dep: Counter = Counter()      # rows in which a stage carries >= 5% of ms
    total = 0.0
    for r in frontier_rows:
        t = ms(r)
        total += t
        for k, v in r["compute"]["stage_ms_per_token"].items():
            lc = label_class(v["evidence_label"])
            by_label[lc] += v["ms"]
            by_stage[k] += v["ms"]
            stage_label[k][lc] += v["ms"]
            if v["ms"] >= .05 * t:
                dep[k] += 1
    return {"rows": len(frontier_rows), "ms_by_label_share": {k: v / total for k, v in by_label.most_common()},
            "ms_by_stage_share": {k: v / total for k, v in by_stage.most_common()},
            "stage_dominant_label": {k: stage_label[k].most_common(1)[0][0] for k in by_stage},
            "rows_where_stage_ge_5pct": dict(dep.most_common())}


def term_ratios(r: dict) -> dict[str, float]:
    """Per-stage work ratio versus the SOL5 calibrated shape (d512, 3x4 passes, ffn1024, 8 heads, vocab 8192, head rank none)."""
    cfg = r["config"]
    c = cc.stage_counts(cfg)
    b = cc.base_counts()
    d = int(cfg["d_model"])
    return {"gemv": c["mac"] / b["mac"], "act": c["act_swiglu_elems"] / b["act_swiglu_elems"],
            "asoft": c["attn_calls"] * int(cfg["n_heads"]) / (b["attn_calls"] * cc.NH0),
            "head": c["head"]["mac"] / b["head"]["mac"], "epilogue": c["rows"] / b["rows"],
            "norm": c["norm_blocks"] / b["norm_blocks"], "quant": c["quant_elems"] / b["quant_elems"],
            "akey": c["attn_calls"] * d / (b["attn_calls"] * cc.D0), "aval": c["attn_calls"] * d / (b["attn_calls"] * cc.D0),
            "aquant": c["attn_calls"] * d / (b["attn_calls"] * cc.D0), "rope": c["rope_heads"] / b["rope_heads"],
            "embed": c["passes"] * d / (b["passes"] * cc.D0), "kvstore": c["kv_units"] / (cc.NHKV0 * (cc.D0 // cc.NH0) * cc.L0),
            "afin": c["attn_calls"] * int(cfg["n_heads"]) / (b["attn_calls"] * cc.NH0)}


def term_scores(rows: list[dict]) -> list[dict]:
    """Rank stages by ms share x |log2(work ratio)|: ms the frontier spends on a term, scaled by how far the term is
    from the one geometry that calibrated it. Non-count terms (Engram, SD, MoE, frozen kernels) are scored separately."""
    import math
    acc: dict[str, list] = defaultdict(lambda: [0.0, 0.0, 0, []])
    total = sum(ms(r) for r in rows)
    for r in rows:
        ratios = term_ratios(r)
        for k, v in r["compute"]["stage_ms_per_token"].items():
            if k in ratios:
                rt = max(ratios[k], 1e-6)
                a = acc[k]
                a[0] += v["ms"]
                a[1] += v["ms"] * abs(math.log2(rt))
                a[2] += v["ms"] >= .05 * ms(r)
                a[3].append(rt)
    out = []
    for k, (m, w, n, rts) in acc.items():
        rts.sort()
        out.append({"term": k, "ms_share": m / total, "score": w / total, "rows_ge5pct": n,
                    "ratio_p10": rts[len(rts) // 10], "ratio_med": rts[len(rts) // 2], "ratio_p90": rts[(9 * len(rts)) // 10]})
    return sorted(out, key=lambda x: -x["score"])


def other_term_dependence(rows: list[dict]) -> dict:
    n = len(rows)
    def frac(f):
        return sum(1 for r in rows if f(r)) / n
    return {
        "layers==1": frac(lambda r: int(r["config"]["n_physical_layers"]) == 1),
        "layers>=3": frac(lambda r: int(r["config"]["n_physical_layers"]) >= 3),
        "n_kv_heads==1": frac(lambda r: int(r["config"]["n_kv_heads"]) == 1),
        "head_dim==128": frac(lambda r: int(r["config"]["d_model"]) // int(r["config"]["n_heads"]) == 128),
        "d_model>=768": frac(lambda r: int(r["config"]["d_model"]) >= 768),
        "ffn>=2048": frac(lambda r: int(r["config"]["shared_ffn_hidden"]) >= 2048),
        "loops>=6": frac(lambda r: sum(cc._group_loops(r["config"])) / max(1, int(r["config"].get("n_groups", 1))) >= 6),
        "head_rank set": frac(lambda r: r["config"].get("head_rank") is not None),
        "engram on": frac(lambda r: bool(r["config"].get("engram_v2"))),
        "engram on SD": frac(lambda r: r["extensions"].get("engram_storage") == "sd"),
        "engram >= 6x": frac(lambda r: bool(r["config"].get("engram_v2")) and r["config"]["engram_v2"]["rows"][0] / 98304 >= 6),
        "MoE": frac(lambda r: bool(r["config"].get("use_moe"))),
        "streamed core": frac(lambda r: not r["config"].get("core_resident", True)),
        "ring": frac(lambda r: r["extensions"].get("core_stream_policy") == "ring"),
        "non-INT4 resident": frac(lambda r: r["weight_formats"].get("resident", "INT4") != "INT4"),
        "per-layer embedding": frac(lambda r: bool(r["extensions"].get("per_layer_embedding_dim"))),
        "LoRA": frac(lambda r: bool(r["extensions"].get("per_loop_lora_rank"))),
    }


def frontier_set(rows: list[dict], gate: int, stretch: bool, metric: str, int4_only: bool) -> list[dict]:
    pool = [r for r in rows if (not int4_only or sw.int4_eligible(r))]
    return sw.frontier_fast(pool, gate, stretch, metric)


def render_tables(a: dict, summary: dict) -> str:
    L: list[str] = []
    w = L.append
    w("### Sweep volume and rejections (SIM driver, seed %d)\n" % summary["seed"])
    w("| Item | Count |\n|---|---:|")
    w(f"| attempted draws | {summary['attempted']:,} |")
    w(f"| valid sampled rows kept (evaluated, within +10% stretch memory, <= 1500 ms) | {summary['valid_sampled']:,} |")
    w(f"| v3 anchors (all 787 v3 candidates, incl. every pick) | {summary['anchors']} |")
    for k, v in summary["rejected_before_eval"].items():
        w(f"| rejected before eval: {k} | {v:,} |")
    for k, v in summary["rejected_after_eval"].items():
        w(f"| rejected after eval: {k} | {v:,} |")
    w(f"| evaluation errors | {sum(summary['eval_errors'].values())} |")
    w(f"| runtime (sample + evaluate, one CPU core) | {summary['runtime_s']:.1f} s |\n")
    ss = a["sampled_summary"]
    w("Kept rows by sampler structure: " + ", ".join(f"{k.replace('sweep_', '')} {v:,}" for k, v in ss["by_family"].items())
      + f". Strict-memory feasible {ss['strict_feasible']:,}; stretch-only {ss['stretch_only']:,}; INT4-eligible (no frozen-kernel / "
        f"scenario label) {ss['int4_eligible']:,}.\n")
    w("### Frontier sizes (sweep + v3 anchors vs v3 alone) and binding resource\n")
    w("| Axis | Formats | Gate | Memory | Frontier rows (sweep+v3) | v3-only rows | Binding histogram (sweep+v3) | v3-only binding |\n|---|---|---:|---|---:|---:|---|---|")
    for k, f in a["frontiers"].items():
        m, fm, g, t = k.split("|")
        w(f"| {m.replace('_total', '').replace('_per_token', '')} | {fm} | {g} | {t} | {f['n']} | {f['v3_n']} | "
          f"{', '.join(f'{b} {n}' for b, n in sorted(f['binding_hist'].items(), key=lambda x: -x[1]))} | "
          f"{', '.join(f'{b} {n}' for b, n in sorted(f['v3_binding_hist'].items(), key=lambda x: -x[1]))} |")
    w("")
    for key, title in (("active_per_token|int4|667|strict", "INT4 active-params frontier, <= 667 ms, strict memory"),
                       ("active_per_token|int4|1000|strict", "INT4 active-params frontier, <= 1000 ms, strict memory"),
                       ("active_per_token|int4|1000|stretch", "INT4 active-params frontier, <= 1000 ms, stretch memory (+10%)"),
                       ("unique_total|int4|667|strict", "INT4 unique-params frontier, <= 667 ms, strict memory"),
                       ("unique_total|int4|1000|stretch", "INT4 unique-params frontier, <= 1000 ms, stretch memory (+10%)")):
        f = a["frontiers"][key]
        rows = f["rows"]
        step = max(1, len(rows) // 14)
        w(f"#### {title}: {f['n']} rows (every {step}th shown; `S`=sweep, `V`=v3 anchor)\n")
        w("| src | ms | unique M | active M | binding | RDRAM B | config |\n|---|---:|---:|---:|---|---:|---|")
        for r in rows[::step]:
            w(f"| {'V' if r['src'] == 'v3_anchor' else 'S'} | {r['ms']:.1f} | {r['unique_M']:.1f} | {r['active_M']:.1f} | {r['binding']} | {r['rdram']:,} | {r['cfg']} |")
        w("")
    w("### Rows that beat a v3 pick (INT4-eligible rows unless marked; SIM v2.3)\n")
    w("`joint` = no worse than the pick on unique params, active params (>= 0.99x) and ms (<= 1.0x) and >= 5% better on one of the three. "
      "`literal` = the owner-task wording on one params axis only (>= 5% more params at <= ms, or >= 0.99x params at >= 5% lower ms).\n")
    w("| v3 pick | tier | pick ms | pick unique / active M | joint (all / INT4) | literal-unique (all / INT4) | literal-active (all / INT4) |\n|---|---|---:|---|---:|---:|---:|")
    for pid, b in a["beats"].items():
        w(f"| `{pid}` | {b['tier']} | {b['pick_ms']:.1f} | {b['pick_unique_M']:.1f} / {b['pick_active_M']:.1f} | {b['joint']['count']} / {b['joint']['int4_count']} | "
          f"{b['unique_total']['count']} / {b['unique_total']['int4_count']} | {b['active_per_token']['count']} / {b['active_per_token']['int4_count']} |")
    w("")
    for pid, b in a["beats"].items():
        w(f"#### `{pid}` ({b['pick_ms']:.1f} ms, {b['pick_unique_M']:.1f}M unique, {b['pick_active_M']:.1f}M active, {b['tier']}): best joint beats\n")
        w("| kind | ms | unique M | active M | binding | RDRAM B | full config |\n|---|---:|---:|---:|---|---:|---|")
        int4 = [r for r in b["joint"]["rows"] if r["int4"]][:4]
        scen = [r for r in b["joint"]["rows"] if not r["int4"]][:2]
        for kind, rs in (("INT4", int4), (r["scenario"][:24] if False else "scenario", scen)):
            for r in rs:
                w(f"| {kind if r['int4'] else r['scenario'][:26]} | {r['ms']:.1f} | {r['unique_M']:.1f} | {r['active_M']:.1f} | {r['binding']} | {r['rdram']:,} | {r['cfg']} |")
        w("")
    w("### Sensitivity: marginal SIM ms per million params, one knob at a time around each v3 pick\n")
    w("`ms/MA` = delta ms per +1M active params/token (knobs that move compute); `ms/MU` = per +1M unique params. Memory columns: S = still strict-feasible, T = still stretch-feasible.\n")
    knobs = ["d_model:-64", "d_model:+64", "layers:-1", "layers:+1", "loops:-1", "loops:+1", "shared_ffn:-128", "shared_ffn:+128",
             "expert_ffn:-128", "expert_ffn:+128", "top_k:+1", "num_experts:16", "num_experts:64", "engram:off", "engram_mult:x2",
             "head_rank:256", "resident_fmt:INT2", "resident_fmt:INT4_ROW_SCALE", "resident_fmt:INT8", "stream_policy:flip"]
    short = {"A_engram_sd_14x": "A14x", "C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr": "C-MoE", "B_resident_f1408_engram_6x_sd": "B1408",
             "D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr": "D1024", "D_pingpong_g3_3_3_f1536_engram_6x_sd_ring_cr": "D1536"}
    w("| knob change | " + " | ".join(short.values()) + " |\n|---|" + "---|" * len(short))
    for kn in knobs:
        cells = []
        for pid in short:
            r = next((x for x in a["sensitivity"][pid] if x.get("variant") == kn), None)
            if r is None or "error" in r:
                cells.append("n/a")
                continue
            mem = ("S" if r["strict_ok"] else "-") + ("T" if r["stretch_ok"] else "-")
            per = (f"{r['ms_per_M_active']:.1f}/MA" if r.get("ms_per_M_active") is not None and "fmt" not in kn and "head" not in kn
                   else (f"{r['ms_per_M_unique']:.0f}/MU" if kn.startswith("num_exp") and r.get("ms_per_M_unique") else ""))
            cells.append(f"{r['d_ms']:+.1f} ms {per} {mem}")
        w(f"| {kn} | " + " | ".join(cells) + " |")
    w("")
    w("### Term vetting (INT4 frontier union, %d rows; all-format union, %d rows)\n" % (a["vet"]["frontier_union"]["rows"], a["vet"]["allfmt_union"]["rows"]))
    w("Share of frontier ms by evidence class (generator labels):\n")
    w("| Evidence class | INT4 frontier | all-format frontier |\n|---|---:|---:|")
    keys = list(dict.fromkeys(list(a["vet"]["frontier_union"]["ms_by_label_share"]) + list(a["vet"]["allfmt_union"]["ms_by_label_share"])))
    for k in keys:
        w(f"| {k} | {100 * a['vet']['frontier_union']['ms_by_label_share'].get(k, 0):.1f}% | {100 * a['vet']['allfmt_union']['ms_by_label_share'].get(k, 0):.1f}% |")
    w("\nStage ms share and distance from the SOL5 calibrated shape (work ratio vs d512 / 3x4 / ffn1024 / 8 heads / vocab 8192; p10-p90 across frontier rows; score = ms share x |log2 ratio|):\n")
    w("| stage | ms share (INT4 / all-fmt) | work ratio p10 / median / p90 (INT4) | score INT4 | score all-fmt | rows with >= 5% of ms (INT4) |\n|---|---:|---|---:|---:|---:|")
    sa = {t["term"]: t for t in a["vet"]["term_scores_allfmt_union"]}
    for t in a["vet"]["term_scores_int4_union"][:9]:
        o = sa.get(t["term"], {"ms_share": 0, "score": 0})
        w(f"| {t['term']} | {100 * t['ms_share']:.1f}% / {100 * o['ms_share']:.1f}% | {t['ratio_p10']:.2f} / {t['ratio_med']:.2f} / {t['ratio_p90']:.2f} | {t['score']:.3f} | {o['score']:.3f} | {t['rows_ge5pct']} |")
    w("\nKnob prevalence among frontier rows (fraction of frontier-union rows):\n")
    w("| feature | INT4 frontier | all-format frontier |\n|---|---:|---:|")
    for k, v in a["vet"]["other_dependence_int4_union"].items():
        w(f"| {k} | {100 * v:.0f}% | {100 * a['vet']['other_dependence_allfmt_union'][k]:.0f}% |")
    w("\n### Physical layers >= 3 (calibrated depth) or streamed core: INT4 active-params frontier\n")
    w("| gate | memory | rows | ms range | active M range | sample of config |\n|---|---|---:|---|---|---|")
    for k, rows in a["layers_ge3"].items():
        if not k.startswith("active"):
            continue
        _, g, t = k.split("|")
        w(f"| {g} | {t} | {len(rows)} | {rows[0]['ms']:.0f}-{rows[-1]['ms']:.0f} | {rows[0]['active_M']:.1f}-{rows[-1]['active_M']:.1f} | {rows[-1]['cfg']} |")
    w("\n### Vocabulary (ANALYTIC-head-scaling; not part of the sweep)\n")
    w("`stage_counts(vocab=)` exists, but `predict_stages` and `candidate_geometry` do not pass it (embedding/memory use the module constant VOCAB), so vocab cannot be a sweep knob without editing calibrated code. "
      "Instead, for each v3 pick: head-GEMV ms scaled linearly in vocab (epilogue/argmax/embedding-gather not scaled), tied-embedding params and RDRAM bytes added at the resident format.\n")
    w("| pick | vocab | +head ms | +params M | +RDRAM B | RDRAM after (limit 7,597,480) |\n|---|---:|---:|---:|---:|---:|")
    for pid, vs in a["vocab"].items():
        for v in vs:
            w(f"| {short[pid]} | {v['vocab']:,} | {v['d_ms_head_only']:+.1f} | {v['d_params'] / 1e6:+.2f} | {v['d_rdram_B']:+,.0f} | {v['rdram_after']:,.0f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=sw.ROOT / "codesign/results/sim-broad-sweep-v1")
    a = ap.parse_args()
    data = json.loads((a.dir / "rows.json").read_text())
    anchors, sampled = data["anchors"], data["sampled"]
    allrows = anchors + sampled
    cal, sfit = sw.load_calibration()
    v3cands = {c["id"]: c for c in json.loads((sw.V3_DIR / "candidates.json").read_text())["candidates"]}
    by_id = {r["id"]: r for r in anchors}
    out: dict[str, Any] = {"frontiers": {}, "beats": {}, "sensitivity": {}, "binding": {}, "vet": {}, "vocab": {}}
    for metric in ("unique_total", "active_per_token"):
        for int4 in (True, False):
            for gate, stretch in GATES:
                key = f"{metric}|{'int4' if int4 else 'allfmt'}|{gate}|{'stretch' if stretch else 'strict'}"
                fr = frontier_set(allrows, gate, stretch, metric, int4)
                v3 = frontier_set(anchors, gate, stretch, metric, int4)
                out["frontiers"][key] = {"n": len(fr), "v3_n": len(v3), "rows": [
                    {"id": r["id"], "src": r["source"], "ms": ms(r), "hi80": r["compute"]["hi80_ms"],
                     "unique_M": P(r, "unique_total") / 1e6, "active_M": P(r, "active_per_token") / 1e6,
                     "binding": r["binding"], "rdram": r["memory"]["rdram_highwater_bytes"],
                     "cfg": sw.short_config(r), "in_sample_ms": r["in_sample_ms"], "scenario": r["scenario_label"]} for r in fr],
                    "binding_hist": dict(Counter(r["binding"] for r in fr)),
                    "v3_binding_hist": dict(Counter(r["binding"] for r in v3))}
    for pid, tier in PICKS.items():
        pick = by_id[pid]
        out["beats"][pid] = {"pick_ms": ms(pick), "pick_unique_M": P(pick, "unique_total") / 1e6,
                             "pick_active_M": P(pick, "active_per_token") / 1e6, "tier": tier}
        for metric in ("unique_total", "active_per_token"):
            bl = beats(pick, sampled, metric, tier)
            out["beats"][pid][metric] = {
                "count": len(bl), "int4_count": sum(sw.int4_eligible(r) for r in bl),
                "rows": [{"id": r["id"], "ms": ms(r), "unique_M": P(r, "unique_total") / 1e6,
                          "active_M": P(r, "active_per_token") / 1e6, "int4": sw.int4_eligible(r),
                          "binding": r["binding"], "cfg": sw.short_config(r),
                          "scenario": r["scenario_label"]} for r in bl]}
        jb = joint_beats(pick, sampled, tier)
        out["beats"][pid]["joint"] = {
            "count": len(jb), "int4_count": sum(sw.int4_eligible(r) for r in jb),
            "rows": [{"id": r["id"], "ms": ms(r), "unique_M": P(r, "unique_total") / 1e6,
                      "active_M": P(r, "active_per_token") / 1e6, "int4": sw.int4_eligible(r),
                      "binding": r["binding"], "cfg": sw.short_config(r), "scenario": r["scenario_label"],
                      "rdram": r["memory"]["rdram_highwater_bytes"]} for r in jb]}
        base = pick
        out["sensitivity"][pid] = sensitivity(v3cands[pid], cal, sfit, base)
    # vetting + vocab on the union of 667/1000 strict+stretch INT4 frontiers (unique and active metrics)
    seen, union = set(), []
    for key, f in out["frontiers"].items():
        if "|int4|" not in key:
            continue
        for fr in f["rows"]:
            if fr["id"] not in seen:
                seen.add(fr["id"])
    id2row = {r["id"]: r for r in allrows}
    union = [id2row[i] for i in seen]
    out["vet"]["frontier_union"] = vet(union)
    out["vet"]["frontier_union"]["domain_distance_median"] = {
        k: sorted(domain_distance(r)[k] for r in union)[len(union) // 2] for k in ("d_ratio", "passes_ratio", "ffn_ratio", "heads_ratio")}
    out["vet"]["extrapolated_fraction"] = sum(r["extrapolated"] for r in union) / len(union)
    out["vet"]["v3_anchors_vs_sampled_extrapolated"] = {
        "sampled": sum(r["extrapolated"] for r in sampled) / len(sampled)}
    # same vetting on the all-format frontier union, and on frontiers restricted to physical layers >= 3 (calibrated depth)
    seen2 = {fr["id"] for key, f in out["frontiers"].items() if "|allfmt|" in key for fr in f["rows"]}
    out["vet"]["allfmt_union"] = vet([id2row[i] for i in seen2])
    out["vet"]["term_scores_int4_union"] = term_scores(union)
    out["vet"]["term_scores_allfmt_union"] = term_scores([id2row[i] for i in seen2])
    out["vet"]["other_dependence_int4_union"] = other_term_dependence(union)
    out["vet"]["other_dependence_allfmt_union"] = other_term_dependence([id2row[i] for i in seen2])
    out["layers_ge3"] = {}
    deep = [r for r in allrows if not r["config"].get("core_resident", True) or int(r["config"]["n_physical_layers"]) >= 3]
    for metric in ("unique_total", "active_per_token"):
        for gate, stretch in GATES:
            fr = frontier_set(deep, gate, stretch, metric, True)
            out["layers_ge3"][f"{metric}|{gate}|{'stretch' if stretch else 'strict'}"] = [
                {"id": r["id"], "ms": ms(r), "unique_M": P(r, "unique_total") / 1e6, "active_M": P(r, "active_per_token") / 1e6,
                 "binding": r["binding"], "cfg": sw.short_config(r)} for r in fr]
    out["vocab"] = {pid: [vocab_scaling(by_id[pid], v) for v in (12288, 16384)] for pid in PICKS}
    out["sampled_summary"] = {
        "rows": len(sampled), "by_family": dict(Counter(r["family"] for r in sampled)),
        "by_binding": dict(Counter(r["binding"] for r in sampled)),
        "strict_feasible": sum(cc._mem_ok(r) for r in sampled), "stretch_only": sum(cc._mem_ok(r, True) and not cc._mem_ok(r) for r in sampled),
        "int4_eligible": sum(sw.int4_eligible(r) for r in sampled)}
    summary = json.loads((a.dir / "sweep_summary.json").read_text())
    (a.dir / "tables.md").write_text(render_tables(out, summary))
    (a.dir / "analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: (v["n"], v["v3_n"]) for k, v in out["frontiers"].items()}, indent=1))
    print(json.dumps(out["sampled_summary"], indent=1))
    for pid in PICKS:
        b = out["beats"][pid]
        print(pid, "JOINT", b["joint"]["count"], b["joint"]["int4_count"])
        print(pid, b["pick_ms"], "unique beats:", b["unique_total"]["count"], b["unique_total"]["int4_count"],
              "active beats:", b["active_per_token"]["count"], b["active_per_token"]["int4_count"])


if __name__ == "__main__":
    main()
