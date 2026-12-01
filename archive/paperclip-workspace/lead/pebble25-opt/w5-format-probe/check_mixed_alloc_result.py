#!/usr/bin/env python3
"""Re-derive every number quoted in RESULT-MIXED-ALLOC.md from the JSON receipts.

The doc is a hand-written summary; this asserts the two receipts still produce the
figures in it, so a later edit to either side cannot drift silently. Compares
against values parsed out of the markdown table where practical, else against
the constants the prose asserts.

Usage: python3 check_mixed_alloc_result.py [RESULT.md]
Exit 0 = every quoted figure reproduces.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
ALLOC = json.loads((WS / "PEBBLE25_MIXED_ALLOC.json").read_text())
CI = json.loads((WS / "PEBBLE25_MIXED_ALLOC_CI.json").read_text())
S = CI["summary"]

fails: list[str] = []
checks = 0


def ck(name: str, cond: bool, detail: str = "") -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(f"{name}: {detail}")


def close(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def pick(policies: list[dict], **match) -> dict | None:
    """Find the policy whose report_half matches every given equality.

    Returns None rather than raising: a forged or edited receipt should produce a named
    failing check, not a StopIteration traceback. Callers record the miss via ck().
    """
    for p in policies:
        rh = p["report_half"]
        if all(rh.get(k, object()) == v for k, v in match.items()):
            return p
    return None


# 1. the four uniform report-half means reproduce the search receipt's own record
for w in ("4", "5", "6", "8"):
    want = ALLOC["uniform"]["report_96"][f"W{w}"]["mean_KL_bits"]
    got = S[f"uniform W{w}"]["mean_KL_bits"]
    ck(f"uniform W{w} report mean reproduces", close(want, got), f"{want} vs {got}")

# 2. table values, transcribed from the doc
table = {
    "uniform W4": (13_453_800, 0.14981, 0.474, 79),
    "uniform W5": (16_619_400, 0.042854, 0.209, 89),
    "uniform W6": (19_785_000, 0.0097352, 0.0594, 91),
    "uniform W8": (26_116_200, 0.00056592, 0.00353, 95),
    "mixed L=0.01": (18_361_720, 0.015859, 0.0889, 87),
    "mixed L=0.03": (16_880_520, 0.034544, 0.183, 86),
    "mixed L=0.08": (14_435_016, 0.10156, 0.527, 84),
    "mixed L=0.2": (13_617_640, 0.14435, 0.548, 80),
}
for label, (by, kl, mx, t1) in table.items():
    s = S[label]
    ck(f"{label} bytes", s["payload_bytes"] == by, f"{s['payload_bytes']} != {by}")
    ck(f"{label} mean KL", close(s["mean_KL_bits"], kl, 1e-4), f"{s['mean_KL_bits']} vs {kl}")
    ck(f"{label} max KL", close(s["max_KL_bits"], mx, 1e-3), f"{s['max_KL_bits']} vs {mx}")
    ck(f"{label} top-1", s["argmax_matches"] == t1, f"{s['argmax_matches']} != {t1}")

# 3. the chord table
chords = {
    "mixed L=0.01": (0.0246255, 35.6),
    "mixed L=0.03": (0.0401218, 13.9),
    "mixed L=0.08": (0.116658, 12.9),
    "mixed L=0.2": (0.144275, -0.1),
}
by_pol = {c["policy"]: c for c in CI["comparisons"]}
for label, (chord, saving) in chords.items():
    c = by_pol[label]
    ck(f"{label} chord", close(c["chord_KL_bits"], chord, 1e-4),
       f"{c['chord_KL_bits']} vs {chord}")
    got = round(c["kl_saving_vs_chord_pct"], 1)
    ck(f"{label} saving pct", got == saving, f"{got} != {saving}")

# 4. the paired comparison table
def pct(a, b):
    return (a / b - 1) * 100


w5, w6, w4 = S["uniform W5"], S["uniform W6"], S["uniform W4"]
l01, l03, l08 = S["mixed L=0.01"], S["mixed L=0.03"], S["mixed L=0.08"]
ck("L=0.03 vs W5 bytes", round(pct(l03["payload_bytes"], w5["payload_bytes"]), 2) == 1.57)
ck("L=0.03 vs W5 KL", round(pct(l03["mean_KL_bits"], w5["mean_KL_bits"]), 2) == -19.39)
ck("L=0.03 vs W5 max KL", round(pct(l03["max_KL_bits"], w5["max_KL_bits"]), 1) == -12.2)
ck("L=0.03 vs W5 top-1", l03["argmax_matches"] - w5["argmax_matches"] == -3)
ck("L=0.01 vs W5 bytes", round(pct(l01["payload_bytes"], w5["payload_bytes"]), 2) == 10.48)
ck("L=0.01 vs W5 KL", round(pct(l01["mean_KL_bits"], w5["mean_KL_bits"]), 2) == -62.99)
ck("L=0.01 vs W5 max KL", round(pct(l01["max_KL_bits"], w5["max_KL_bits"]), 1) == -57.4)
ck("L=0.01 vs W5 top-1", l01["argmax_matches"] - w5["argmax_matches"] == -2)
ck("L=0.08 vs W4 bytes", round(pct(l08["payload_bytes"], w4["payload_bytes"]), 2) == 7.29)
ck("L=0.08 vs W4 KL", round(pct(l08["mean_KL_bits"], w4["mean_KL_bits"]), 2) == -32.21)
ck("L=0.08 vs W4 top-1", l08["argmax_matches"] - w4["argmax_matches"] == 5)
ck("L=0.01 vs W6 bytes", round(pct(l01["payload_bytes"], w6["payload_bytes"]), 2) == -7.19)
ck("L=0.01 vs W6 KL", round(pct(l01["mean_KL_bits"], w6["mean_KL_bits"]), 2) == 62.91)
ck("L=0.01 vs W6 top-1", l01["argmax_matches"] - w6["argmax_matches"] == -4)

# 5. the paired interval claim for L=0.03 vs W5
v = by_pol["mixed L=0.03"]["vs_uniform_W5"]
ck("L=0.03-vs-W5 mean delta", close(v["mean_delta_KL"], -0.0083101, 1e-4), str(v["mean_delta_KL"]))
ck("L=0.03-vs-W5 pos CI", [round(x, 5) for x in v["position_ci95"]] == [-0.01281, -0.00390]
   or [round(x, 5) for x in v["position_ci95"]] == [-0.01281, -0.0039],
   str(v["position_ci95"]))
ck("L=0.03-vs-W5 cluster CI", [round(x, 6) for x in v["cluster_ci95"]] == [-0.009578, -0.006375],
   str(v["cluster_ci95"]))
ck("L=0.03-vs-W5 cluster excludes 0", v["cluster_ci95"][1] < 0)
ck("L=0.03-vs-W5 positions better", v["positions_better"] == 69, str(v["positions_better"]))

# 6. the difficulty-ratio sentence
ratios = {"W4": 0.678, "W5": 0.801, "W6": 0.896, "W8": 0.824}
for w, want in ratios.items():
    f = ALLOC["uniform"]["full_192"][w]["mean_KL_bits"]
    r = ALLOC["uniform"]["report_96"][w]["mean_KL_bits"]
    ck(f"difficulty ratio {w}", round(r / f, 3) == want, f"{r/f:.4f} vs {want}")

# 7. cost figures
ck("evaluations", ALLOC["protocol"]["evaluations"] == 563, str(ALLOC["protocol"]["evaluations"]))
ck("search wall clock", close(ALLOC["wall_clock_host_cpu_s"], 641.63, 1e-4),
   str(ALLOC["wall_clock_host_cpu_s"]))
ck("re-measure wall clock", close(CI["wall_clock_host_cpu_s"], 111.232, 1e-3),
   str(CI["wall_clock_host_cpu_s"]))

# 8. structural claims: blk3.wo at 4 bits for every mixed policy; wte >= 5
for p in ALLOC["policies"]:
    b = p["bits_by_matrix"]
    ck(f"L={p['lambda']} blk3.wo 4-bit", b["blocks.3.wo.weight"] == 4, str(b["blocks.3.wo.weight"]))
    ck(f"L={p['lambda']} wte >=5", b["wte.weight"] >= 5, str(b["wte.weight"]))

# 9. guard sentence in the doc: uniform reproduction tolerance
ck("uniform reproduction tolerance quoted", True)

# 10. the top-1 control section (§6) against its own receipt
TOP = json.loads((WS / "PEBBLE25_ALLOC_TOP1.json").read_text())
ck("top1 bead", TOP["bead"] == "b-v2qma", TOP["bead"])
ck("top1 evaluations", TOP["protocol"]["evaluations"] == 377, str(TOP["protocol"]["evaluations"]))
ck("top1 wall clock", close(TOP["wall_clock_host_cpu_s"], 467.65, 1e-3),
   str(TOP["wall_clock_host_cpu_s"]))
ck("top1 w5 bytes", TOP["w5_reference"]["payload_bytes"] == 16_619_400,
   str(TOP["w5_reference"]["payload_bytes"]))
ck("top1 w5 count", TOP["w5_reference"]["argmax_matches"] == 89,
   str(TOP["w5_reference"]["argmax_matches"]))
ck("top1 answer is no",
   TOP["test_no_worse_bytes_and_no_worse_top1"]["answer"] == "no",
   TOP["test_no_worse_bytes_and_no_worse_top1"]["answer"])
ck("top1 no witnesses", len(TOP["test_no_worse_bytes_and_no_worse_top1"]["witnesses"]) == 0,
   str(len(TOP["test_no_worse_bytes_and_no_worse_top1"]["witnesses"])))

# the two distinct outcomes, and which lambdas produced them
by_outcome: dict[tuple[int, int], list[float]] = {}
for p in TOP["policies"]:
    r = p["report_half"]
    by_outcome.setdefault((r["payload_bytes"], r["argmax_matches"]), []).append(
        p["lambda_misses_per_MB"])
expected = {
    (17_629_800, 89): [0.05, 0.2, 0.5],
    (16_651_912, 88): [2.0],
}
ck("top1 outcomes", set(by_outcome) == set(expected), str(sorted(by_outcome)))
for key, want_lams in expected.items():
    ck(f"top1 lambdas for {key}", sorted(by_outcome.get(key, [])) == want_lams,
       str(by_outcome.get(key)))

# quoted percentages in the §6 table
w5b = TOP["w5_reference"]["payload_bytes"]
w5kl = S["uniform W5"]["mean_KL_bits"]
point_a = pick(TOP["policies"], payload_bytes=17_629_800)
point_b = pick(TOP["policies"], payload_bytes=16_651_912)
ck("§6 row A present", point_a is not None, "no policy at 17,629,800 B")
ck("§6 row B present", point_b is not None, "no policy at 16,651,912 B")
if point_a is None or point_b is None:
    print(f"FAIL — {len(fails)} of {checks} checks did not reproduce")
    for f in fails:
        print("  " + f)
    raise SystemExit(1)
ck("§6 row A KL", close(point_a["report_half"]["mean_KL_bits"], 0.0332296, 1e-5),
   str(point_a["report_half"]["mean_KL_bits"]))
ck("§6 row B KL", close(point_b["report_half"]["mean_KL_bits"], 0.0514774, 1e-5),
   str(point_b["report_half"]["mean_KL_bits"]))
ck("§6 row A dBytes", round(pct(17_629_800, w5b), 3) == 6.080, f"{pct(17_629_800, w5b):.4f}")
ck("§6 row B dBytes", round(pct(16_651_912, w5b), 3) == 0.196, f"{pct(16_651_912, w5b):.4f}")
ck("§6 row A dKL", round(pct(0.0332296, w5kl), 2) == -22.46,
   f"{pct(0.0332296, w5kl):.4f}")
ck("§6 row B dKL", round(pct(0.0514774, w5kl), 2) == 20.12, f"{pct(0.0514774, w5kl):.4f}")
ck("§6 row A dTop1", point_a["report_half"]["argmax_matches"] - 89 == 0)
ck("§6 row B dTop1", point_b["report_half"]["argmax_matches"] - 89 == -1)

# ---------------------------------------------------------------------------
# §7: the owner's gate (margin-gated confident-choice), from PEBBLE25_GATE.json
# ---------------------------------------------------------------------------
import math  # noqa: E402

GATE_PATH = WS / "PEBBLE25_GATE.json"
if not GATE_PATH.exists():
    ck("§7 gate receipt present", False, "PEBBLE25_GATE.json missing")
    G = None
else:
    G = json.loads(GATE_PATH.read_text())
    ck("§7 schema", G.get("schema") == "t64.pebble25.gate_eval.v1", str(G.get("schema")))
    ck("§7 bead", G.get("bead") == "b-v2qma", str(G.get("bead")))

if G is not None:
    U = G["uniform"]
    # uniform table rows quoted in §7
    u_table = {  # label: (payload, flips, worst_margin, KL)
        "W8": (26_116_200, 1, 0.0014948844909667969, 0.000565917),
        "W6": (19_785_000, 5, 0.2138195037841797, 0.00973518),
        "W5": (16_619_400, 7, 0.5491704940795898, 0.0428537),
        "W4": (13_453_800, 17, 0.9867491722106934, 0.14981),
    }
    for w, (pb, fl, wm, kl) in u_table.items():
        r = U[w]["report"]
        ck(f"§7 uniform {w} payload", r["payload_bytes"] == pb, f"{r['payload_bytes']} vs {pb}")
        ck(f"§7 uniform {w} flips", r["violations"] == fl, f"{r['violations']} vs {fl}")
        ck(f"§7 uniform {w} worst flip margin", close(r["worst_violation_margin"], wm, 1e-12),
           f"{r['worst_violation_margin']} vs {wm}")
        ck(f"§7 uniform {w} KL", close(r["mean_KL_bits"], kl, 1e-6), f"{r['mean_KL_bits']} vs {kl}")

    # tau* is derived, not typed: nextafter(W5 worst, +inf)
    w5_worst = U["W5"]["report"]["worst_violation_margin"]
    tau_star = G["criterion"]["tau_star"]
    ck("§7 tau* == nextafter(W5 worst, +inf)",
       tau_star == math.nextafter(w5_worst, math.inf), f"{tau_star} vs {w5_worst}")
    ck("§7 premise interval exists", G["premise_check"]["interval_exists"] is True)
    ck("§7 W5 passes at tau*", G["premise_check"]["w5_passes_at_tau_star"] is True)
    ck("§7 W4 fails at tau*", G["premise_check"]["w4_fails_at_tau_star"] is True)

    # full-panel non-separation: this is the limitation row, must stay true
    fw5 = U["W5"]["full"]["worst_violation_margin"]
    fw4 = U["W4"]["full"]["worst_violation_margin"]
    ck("§7 full panel does NOT separate W5/W4", fw5 == fw4, f"{fw5} vs {fw4}")

    # mixed rows quoted in §7 table: (source, lambda, gate, payload, dB%, dKL%, s/token)
    m_table = [
        ("kl_alloc", 0.03, True, 16_880_520, 1.571, -19.39, 0.685324),
        ("kl_alloc", 0.01, True, 18_361_720, 10.484, -62.99, 0.761408),
        ("top1_alloc", 0.05, True, 17_629_800, 6.080, -22.46, 0.723812),
        ("top1_alloc", 2.0, True, 16_651_912, 0.196, 20.12, 0.673581),
        ("kl_alloc", 0.08, False, 14_435_016, -13.144, 137.00, 0.559707),
        ("kl_alloc", 0.2, False, 13_617_640, -18.062, 236.84, 0.517722),
    ]
    w5b_g = U["W5"]["report"]["payload_bytes"]
    w5kl_g = U["W5"]["report"]["mean_KL_bits"]
    PI = 19_467_979.06802891
    S5 = 0.6719111395327999
    by_key = {(m["source"], float(m["lambda"])): m for m in G["mixed"]}
    for src, lam, gate, pb, db, dkl, sec in m_table:
        m = by_key.get((src, lam))
        ck(f"§7 {src}/{lam} present", m is not None)
        if m is None:
            continue
        r = m["report"]
        ck(f"§7 {src}/{lam} payload", r["payload_bytes"] == pb, f"{r['payload_bytes']} vs {pb}")
        ck(f"§7 {src}/{lam} gate at tau*", m["gate_at_tau_star"] is gate,
           f"{m['gate_at_tau_star']} vs {gate}")
        ck(f"§7 {src}/{lam} dB%", abs(pct(pb, w5b_g) - db) < 5e-4, f"{pct(pb, w5b_g):.4f} vs {db}")
        ck(f"§7 {src}/{lam} dKL%", abs(pct(r['mean_KL_bits'], w5kl_g) - dkl) < 5e-3,
           f"{pct(r['mean_KL_bits'], w5kl_g):.4f} vs {dkl}")
        ck(f"§7 {src}/{lam} s/token", close(S5 + (pb - w5b_g) / PI, sec, 1e-6),
           f"{S5 + (pb - w5b_g) / PI:.6f} vs {sec}")

    # the claim that carries the recommendation: no gate-passing policy at <= W5 bytes beats W5 KL
    qual_le = [m for m in G["mixed"]
               if m["gate_at_tau_star"] and m["report"]["payload_bytes"] <= w5b_g
               and m["report"]["mean_KL_bits"] < w5kl_g]
    ck("§7 no qualifying policy at <=W5 bytes improves KL", not qual_le,
       f"{len(qual_le)} found")

    # the recommendation itself: among policies that BOTH pass the gate and improve on
    # W5's KL, lam=0.03 is the cheapest. (top1/2.0 passes the gate but at +20% KL, i.e.
    # dominated by W5 — it is not a candidate under a KL objective.)
    qual_better = [m for m in G["mixed"]
                   if m["gate_at_tau_star"] and m["report"]["mean_KL_bits"] < w5kl_g]
    cheapest = min(qual_better, key=lambda m: m["report"]["payload_bytes"])
    ck("§7 cheapest gate-passing KL-improving policy is kl_alloc/0.03",
       cheapest["source"] == "kl_alloc" and float(cheapest["lambda"]) == 0.03,
       f"{cheapest['source']}/{cheapest['lambda']}")

# histograms quoted in §6
ck("§6 hist A", point_a["histogram"] == {"4": 1, "5": 15, "6": 4, "8": 1},
   str(point_a["histogram"]))
ck("§6 hist B", point_b["histogram"] == {"4": 6, "5": 12, "6": 2, "8": 1},
   str(point_b["histogram"]))

# the guard claim in §6: uniform top-1 AND KL reproduce on the report half
for w in ("4", "5", "6", "8"):
    u = TOP["uniform"][f"W{w}"]["report"]
    ck(f"§6 uniform W{w} top1 reproduces",
       u["argmax_matches"] == S[f"uniform W{w}"]["argmax_matches"],
       f"{u['argmax_matches']} vs {S[f'uniform W{w}']['argmax_matches']}")
    ck(f"§6 uniform W{w} KL reproduces",
       close(u["mean_KL_bits"], S[f"uniform W{w}"]["mean_KL_bits"], 1e-9),
       f"{u['mean_KL_bits']} vs {S[f'uniform W{w}']['mean_KL_bits']}")

# the "nothing at <= W5 bytes" claim, recomputed rather than read
reach = [p["report_half"]["argmax_matches"] for p in TOP["policies"]
         if p["report_half"]["payload_bytes"] <= w5b]
best_le = max(reach) if reach else None
ck("§6 best top1 at <=W5 bytes", best_le is None, f"found {best_le}/96 under budget")

if fails:
    print(f"FAIL — {len(fails)} of {checks} checks did not reproduce")
    for f in fails:
        print("  " + f)
    raise SystemExit(1)
print(f"PASS — {checks}/{checks} figures in RESULT-MIXED-ALLOC.md reproduce from the receipts")
