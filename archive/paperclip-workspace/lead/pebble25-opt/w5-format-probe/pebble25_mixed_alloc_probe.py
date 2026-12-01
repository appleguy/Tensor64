#!/usr/bin/env python3
"""Pebble-25M: best per-matrix bit allocation at a fixed PI budget.

Uniform widths are a choice, not an optimum. The Web lane's mixed candidates already
beat uniform at similar bytes, so "the W5 row" is only interesting if uniform W5 is
the best thing 16.619 MB can buy. This asks that question with a real train/test
split, because the first version of it did not and the answer was a lie.

PROTOCOL (fixed before the run; the first attempt's protocol is recorded as withdrawn)

  * Eight prompts: the two EVALUATION prompts behind the published anchors plus six
    fresh ones declared here before any run.
  * SEARCH HALF  = prompts 0,2,4,6 (96 positions). Drives the allocation.
  * REPORT HALF = prompts 1,3,5,7 (96 positions). Never touched by the search.
    Prompts are disjoint between halves; both halves contain one anchor prompt.
  * Allowed widths per matrix: 4, 5, 6, 8 bits.
  * Objective: measured teacher-forced mean KL in bits on the search half, coordinate
    descent on KL + lambda * (payload MB), lambda in bits per MB. Quantised tensors
    are computed once, so an evaluation is one weight swap plus four forwards.
  * Every reported policy is re-measured on the report half. The search value is kept
    only to show the descent moved.

WITHDRWN FIRST ATTEMPT: searching against the three GPTQ calibration prompts (72
positions) looked spectacular - search KL 2.9e-2 -> 5.1e-2 report against uniform W5's
5.35e-2 - but the out-of-search gain was ~5% for +1.8% bytes, and one lambda came out
*worse* than uniform at fewer bytes. 72 positions cannot rank a 21-matrix allocation.
That run's numbers are not used.

Guards (exit 1): FP32 row KL 0.0 / perfect; the four uniform policies must reproduce
the published 192-position values to 2% relative on the full panel.

Host CPU only. No GPU, console, SC64, admission, ROM, timing or N64 claim.

Usage: python3 pebble25_mixed_alloc_probe.py [--out JSON] [--lambdas a,b,c]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(WS))
sys.path.insert(1, str(SRC))

import pebble25_mixed_quant as ex                              # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402

torch.set_num_threads(4)

PANEL = [
    ("anchors", "A museum guide explained why old railway stations remain important. Even when a railway closes, the building can become a library or a meeting hall. A visitor asked the guide what people had learned from the past."),
    ("anchors", "Task: Write a friendly and clear sentence about a small robot helping a lost traveler. The traveler was near the sea and wanted to find the road home. Describe what the robot did next."),
    ("fresh", "The old lighthouse keeper wrote down the weather every morning. On Tuesday the wind turned and the gulls flew inland. He closed the book and"),
    ("fresh", "Question: A shop sells pencils in boxes of eight. If a teacher buys five boxes and gives away twelve pencils, how many pencils are left? Answer:"),
    ("fresh", "A function that reverses a list can be written in a few lines. First it creates an empty result, then it walks the input from the end. Here is the code:"),
    ("fresh", "The river was shallow enough to walk across, but the stones were slippery. Halfway over, the boy stopped and looked back at the bank because"),
    ("fresh", "Three things a good notebook should have: a cover that does not bend, pages that do not tear, and a way to find what you wrote. The most important is"),
    ("fresh", "When the town library closed for repairs, the librarian moved the children's books into the church hall. On the first morning, the smallest children"),
]
SEARCH_IDX = [0, 2, 4, 6]
REPORT_IDX = [1, 3, 5, 7]
WIDTHS = (4, 5, 6, 8)
N_NEW = ex.MAX_NEW
UNIFORM_PUBLISHED = {"W8": 6.86978e-4, "W6": 1.08675e-2, "W5": 5.35289e-2, "W4": 2.21019e-1}
UNIFORM_RTOL = 0.02


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def kl_bits(p: np.ndarray, q: np.ndarray) -> float:
    lp, lq = log_softmax(p), log_softmax(q)
    return float(np.sum(np.exp(lp) * (lp - lq)) / np.log(2.0))


def greedy_decode(model, tok, text, params, orig, quant, bits):
    ex.apply_variant(params, orig, quant, {n: bits for n in params})
    ids = tok.encode(text, add_special_tokens=False).ids
    tokens, rows = [], []
    with torch.inference_mode():
        logits, cache = model(torch.tensor([ids], dtype=torch.long))
        for j in range(N_NEW):
            row = logits[0, -1].float()
            rows.append(row.numpy().astype(np.float32))
            tokens.append(int(row.argmax()))
            if j < N_NEW - 1:
                logits, cache = model(torch.tensor([[tokens[-1]]], dtype=torch.long),
                                      cache=cache,
                                      position_ids=torch.tensor([[len(ids) + j]]))
    return {"tokens": tokens, "logits": np.stack(rows), "ids": ids}


def aligned_rows(model, cases, params, orig, quant, policy):
    ex.apply_variant(params, orig, quant, policy)
    out = []
    with torch.inference_mode():
        for c in cases:
            logits, _ = model(c["input_tokens"])
            out.append(logits[0, c["start_index"]:c["start_index"] + N_NEW]
                       .float().numpy().astype(np.float32))
    return out


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    lambdas = [0.01, 0.03, 0.08, 0.2]      # bits per MB
    if "--lambdas" in sys.argv:
        lambdas = [float(x) for x in sys.argv[sys.argv.index("--lambdas") + 1].split(",")]

    model, tok, cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    print(f"model loaded, {len(names)} matrices ({time.monotonic() - t0:.1f} s)", flush=True)

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    observations = collect_activations(model, cal, params)
    # apply_variant/policy_bytes index quant[(n,bits)][0] and [1]: keep (tensor, stat).
    quant: dict[tuple[str, int], tuple] = {}
    for name, w in orig.items():
        for bits in WIDTHS:
            deq, stat, _storage = quantize_gptq_group64(
                w, observations[name], bits, damp_pct=0.01, return_storage=True)
            quant[(name, bits)] = (deq, stat)
    print(f"quantized 21 x 4 widths ({time.monotonic() - t0:.1f} s)", flush=True)

    fp32_policy = {n: 32 for n in names}
    runs = [greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    ref = aligned_rows(model, cases, params, orig, quant, fp32_policy)
    print(f"8 prompts decoded, references built ({time.monotonic() - t0:.1f} s)", flush=True)

    cache: dict[tuple[str, tuple[int, ...]], dict] = {}

    def evaluate(policy: dict[str, int], idx: list[int], tag: str) -> dict:
        key = (tag, tuple(policy[n] for n in names))
        if key in cache:
            return cache[key]
        sub = [cases[i] for i in idx]
        sub_ref = [ref[i] for i in idx]
        rows = aligned_rows(model, sub, params, orig, quant, policy)
        kls, match = [], []
        for ci in range(len(sub)):
            for s in range(N_NEW):
                kls.append(kl_bits(sub_ref[ci][s], rows[ci][s]))
                match.append(int(sub_ref[ci][s].argmax() == rows[ci][s].argmax()))
        out = {"mean_KL_bits": float(np.mean(kls)), "argmax_match_rate": float(np.mean(match)),
               "argmax_matches": int(sum(match)), "positions": len(kls),
               "payload_bytes": ex.policy_bytes(orig, quant, policy)}
        cache[key] = out
        return out

    fp32_eval = evaluate(fp32_policy, REPORT_IDX, "report")
    assert fp32_eval["mean_KL_bits"] == 0.0 and fp32_eval["argmax_matches"] == 96, fp32_eval
    full_idx = list(range(len(PANEL)))

    uniform_full: dict[str, dict] = {}
    uniform_report: dict[str, dict] = {}
    problems = []
    for label, bits in (("W8", 8), ("W6", 6), ("W5", 5), ("W4", 4)):
        pol = {n: bits for n in names}
        uniform_full[label] = evaluate(pol, full_idx, "full")
        uniform_report[label] = evaluate(pol, REPORT_IDX, "report")
        want = UNIFORM_PUBLISHED[label]
        rel = abs(uniform_full[label]["mean_KL_bits"] - want) / want
        print(f"uniform {label}: full192 KL {uniform_full[label]['mean_KL_bits']:.6g} "
              f"(published {want:.6g}, rel {rel:.1e}) | report96 KL "
              f"{uniform_report[label]['mean_KL_bits']:.6g} top1 "
              f"{uniform_report[label]['argmax_matches']}/96 payload "
              f"{uniform_report[label]['payload_bytes']:,} B", flush=True)
        if rel > UNIFORM_RTOL:
            problems.append({"guard": "uniform reproduction", "width": label,
                             "published": want, "got": uniform_full[label]["mean_KL_bits"]})
    if problems:
        print("GUARD FAILURE:", json.dumps(problems, indent=2), flush=True)
        return 1

    # --- coordinate descent, search half only
    policies: list[dict] = []
    for lam in lambdas:
        state = {n: 4 for n in names}
        cur = evaluate(state, SEARCH_IDX, "search")
        passes = 0
        while passes < 4:
            passes += 1
            improved = False
            for name in names:
                for bits in WIDTHS:
                    if bits == state[name]:
                        continue
                    trial = dict(state)
                    trial[name] = bits
                    ev = evaluate(trial, SEARCH_IDX, "search")
                    # lambda is bits per MB; KL is O(1e-2), payload O(1e6) bytes.
                    if (ev["mean_KL_bits"] + lam * ev["payload_bytes"] / 1e6
                            < cur["mean_KL_bits"] + lam * cur["payload_bytes"] / 1e6 - 1e-12):
                        state, cur, improved = trial, ev, True
            print(f"lambda {lam}: pass {passes} -> search KL {cur['mean_KL_bits']:.6g} "
                  f"payload {cur['payload_bytes']:,} B ({time.monotonic() - t0:.1f} s)", flush=True)
            if not improved:
                break
        rep = evaluate(state, REPORT_IDX, "report")
        policies.append({"lambda": lam, "passes": passes, "bits_by_matrix": state,
                         "search_half": cur, "report_half": rep,
                         "histogram": {str(b): sum(1 for v in state.values() if v == b)
                                       for b in WIDTHS}})
        print(f"lambda {lam}: REPORT KL {rep['mean_KL_bits']:.6g} top1 "
              f"{rep['argmax_matches']}/96 payload {rep['payload_bytes']:,} B", flush=True)

    ex.apply_variant(params, orig, quant, fp32_policy)

    record = {
        "schema": "t64.pebble25.mixed_allocation/2",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "classification": ("HOST-CPU teacher-forced KL on the pinned 25M checkpoint; per-matrix "
                           "GPTQ group64 width allocation with a held-out prompt split; "
                           "no N64/RSP/PI/ROM/timing claim"),
        "checkpoint_sha256": ex.SHA,
        "revision": ex.PIN,
        "protocol": {
            "search_half": "panel prompts 0,2,4,6 = 96 positions",
            "report_half": "panel prompts 1,3,5,7 = 96 positions, never used by the search",
            "panel": [{"kind": k, "sha256": hashlib.sha256(t.encode()).hexdigest()} for k, t in PANEL],
            "objective": "measured mean KL bits; coordinate descent on KL + lambda * (payload MB)",
            "lambdas_bits_per_MB": lambdas,
            "allowed_bits": list(WIDTHS),
            "evaluations": len(cache),
        },
        "withdrawn_first_attempt": {
            "what": "searched against the 3 GPTQ calibration prompts (72 positions), no split",
            "why_wrong": ("72 positions cannot rank a 21-matrix allocation: the search KL improved "
                          "3-8x while the out-of-search KL moved ~5% for +1.8% bytes, and one "
                          "lambda came out worse than uniform W5 at fewer bytes"),
            "numbers_not_used": True,
        },
        "harness": {
            "module": str(SRC / "pebble25_mixed_quant.py"),
            "module_sha256": hashlib.sha256((SRC / "pebble25_mixed_quant.py").read_bytes()).hexdigest(),
            "quantizer_sha256": hashlib.sha256((WS / "gptq_group64.py").read_bytes()).hexdigest(),
            "damp_pct": 0.01,
        },
        "uniform": {"full_192": uniform_full, "report_96": uniform_report},
        "policies": policies,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 3),
        "not_claimed": [
            "any N64, RSP, PI, ROM or hardware timing",
            "that KL is the right acceptance criterion (still the open owner question)",
            "global optimality - coordinate descent can sit in a local minimum",
            "generalisation beyond these eight declared prompts",
        ],
    }
    if out_path:
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out_path}")

    print(f"\n{'policy':16s} {'MB':>8s} {'search96':>10s} {'REPORT96':>10s} {'top1':>9s}  bits4/5/6/8")
    for label in ("W4", "W5", "W6", "W8"):
        r = uniform_report[label]
        print(f"{'uniform '+label:16s} {r['payload_bytes']/1e6:8.3f} "
              f"{'':>10s} {r['mean_KL_bits']:10.6g} {r['argmax_matches']:4d}/{r['positions']:<4d}  "
              f"{'unif' if label != 'W8' else 'unif'}")
    for p in policies:
        r, s = p["report_half"], p["search_half"]
        h = p["histogram"]
        print(f"{'mixed L='+str(p['lambda']):16s} {r['payload_bytes']/1e6:8.3f} "
              f"{s['mean_KL_bits']:10.6g} {r['mean_KL_bits']:10.6g} "
              f"{r['argmax_matches']:4d}/{r['positions']:<4d}  {h['4']}/{h['5']}/{h['6']}/{h['8']}")
    print(f"evaluations {len(cache)}, wall clock (host CPU): {record['wall_clock_host_cpu_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
