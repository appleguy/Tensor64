#!/usr/bin/env python3
"""Pebble-25M: what does 4/5/6/8-bit GPTQ group64 do to generated tokens?

`PEBBLE25_W5_FIDELITY.json` prices each width in teacher-forced KL bits. KL is the
right fidelity metric and a poor decision metric: nobody can say whether 3.89e-2
bits matters. This probe gives the two numbers a person can act on.

TWO MEASUREMENTS, and they must not be confused:

1. PREFIX-MATCHED (the sound one). Every width is scored on the *same* token
   sequence: the prompt plus FP32's own 24-token greedy continuation. So all
   models see an identical prefix at every position and the distributions are
   comparable. This yields per-position KL in bits and top-1 agreement over
   `n_panels x 24` aligned positions.

2. FREE-RUNNING (the trajectory one). Each width decodes its own 24 tokens.
   Only *positions* are comparable here, never distributions: once a width
   diverges, the next step is conditioned on a different prefix, so a
   distributional distance computed after that point measures the prefix, not
   the quantisation. Convergence after divergence is likewise not "recovery" -
   it is two different contexts landing on the same argmax.
   A first version of this probe computed step KL over the whole free-running
   trace and got a mean of ~14 bits at divergence steps against the anchors'
   0.0089. That number was wrong for exactly this reason and is not reported.

   At the single first-divergence step per case the prefix is still shared, so
   two diagnostics are legitimate there: FP32's own top-1 margin (was the choice
   confident or a coin flip?) and the rank the quantized model gave FP32's token.

Guards (exit 1 on failure):
  * the anchor subset (the two EVALUATION prompts, 48 positions) must reproduce
    the published W8/W6/W4 evaluation KL to <1e-3 relative through this path;
  * the FP32 row must be exactly zero KL and 1.0 agreement with itself.

Prompt panel: declared here, before any result was seen. The two EVALUATION
prompts behind the published anchors, plus six fresh prompts never used for
calibration or anchor scoring - uncontaminated, but NOT blind held-out.

Host CPU only. No GPU, console, SC64, admission, ROM, timing or N64 claim. Greedy
divergence is a reproducibility bound, not a quality judgement.

Usage: python3 pebble25_generation_probe.py [--out JSON] [--npz PATH]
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

WIDTHS = [("FP32", 32), ("W8", 8), ("W6", 6), ("W5", 5), ("W4", 4)]
N_NEW = ex.MAX_NEW
ANCHORS = {"W8": 0.0005881230802200905, "W6": 0.008883069380537203, "W4": 0.16488061474354454}
ANCHOR_RTOL = 1e-3
COINFLIP_MARGIN = 0.25


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def kl_bits(p: np.ndarray, q: np.ndarray) -> float:
    lp, lq = log_softmax(p), log_softmax(q)
    return float(np.sum(np.exp(lp) * (lp - lq)) / np.log(2.0))


def greedy_decode(model, tok, text, params, orig, q, bits):
    """Greedy decode, same protocol as teacher_cases: prefill, then one token at
    a time with an explicit position id."""
    ex.apply_variant(params, orig, q, {n: bits for n in params})
    ids = tok.encode(text, add_special_tokens=False).ids
    assert 1 <= len(ids) <= ex.MAX_CONTEXT - N_NEW, len(ids)
    tokens: list[int] = []
    top2: list[tuple[int, int, float]] = []
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        logits, cache = model(torch.tensor([ids], dtype=torch.long))
        for j in range(N_NEW):
            row = logits[0, -1].float()
            vals, idx = torch.topk(row, 2)
            top2.append((int(idx[0]), int(idx[1]), float(vals[0] - vals[1])))
            rows.append(row.numpy().astype(np.float32))
            tokens.append(int(row.argmax()))
            if j < N_NEW - 1:
                logits, cache = model(torch.tensor([[tokens[-1]]], dtype=torch.long),
                                      cache=cache,
                                      position_ids=torch.tensor([[len(ids) + j]]))
    return {"tokens": tokens, "top2": top2, "logits": np.stack(rows),
            "prompt_tokens": len(ids), "ids": ids}


def aligned_rows(model, cases, params, orig, q, bits):
    """Logits at the 24 continuation positions of an already-fixed token sequence,
    which is teacher forcing on FP32's trajectory for every width."""
    ex.apply_variant(params, orig, q, {n: bits for n in params})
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
    npz_path = Path(sys.argv[sys.argv.index("--npz") + 1]) if "--npz" in sys.argv else None

    model, tok, cfg = ex.model_load()
    params = ex.matrices(model)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    print(f"model loaded ({time.monotonic() - t0:.1f} s), {len(params)} matrices", flush=True)

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    observations = collect_activations(model, cal, params)
    q: dict = {}
    for name, w in orig.items():
        for bits in (4, 5, 6, 8):
            deq, stat, _storage = quantize_gptq_group64(
                w, observations[name], bits, damp_pct=0.01, return_storage=True)
            q[(name, bits)] = (deq, stat)
    print(f"quantized 4/5/6/8 bits ({time.monotonic() - t0:.1f} s)", flush=True)

    # ---- pass 1: free-running trajectories
    runs: dict[str, list[dict]] = {}
    for label, bits in WIDTHS:
        runs[label] = [dict(greedy_decode(model, tok, text, params, orig, q, bits),
                            kind=kind, prompt=text,
                            prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
                       for kind, text in PANEL]
        print(f"{label}: free-running {len(PANEL)} x {N_NEW} "
              f"({time.monotonic() - t0:.1f} s)", flush=True)

    # ---- pass 2: prefix-matched, every width on FP32's trajectory
    base = runs["FP32"]
    cases = []
    for ci, r in enumerate(base):
        full = r["ids"] + r["tokens"]
        assert len(full) <= ex.MAX_CONTEXT
        cases.append({"input_tokens": torch.tensor([full], dtype=torch.long),
                      "start_index": len(r["ids"]) - 1, "case": ci, "kind": r["kind"]})
    ref_rows = aligned_rows(model, cases, params, orig, q, 32)

    matched: dict[str, list[np.ndarray]] = {"FP32": ref_rows}
    for label, bits in WIDTHS:
        if label == "FP32":
            continue
        matched[label] = aligned_rows(model, cases, params, orig, q, bits)
        print(f"{label}: prefix-matched {len(cases)} x {N_NEW} "
              f"({time.monotonic() - t0:.1f} s)", flush=True)

    ex.apply_variant(params, orig, q, {n: 32 for n in params})   # leave FP32 in place

    # ---- analysis
    anchor_idx = [i for i, c in enumerate(cases) if c["kind"] == "anchors"]
    summary: dict[str, dict] = {}
    per_case_by_width: dict[str, list[dict]] = {}
    npz_payload: dict[str, np.ndarray] = {}
    for label, _ in WIDTHS:
        if label != "FP32":
            for ci in range(len(cases)):
                npz_payload[f"matched/{label}/case{ci}"] = matched[label][ci]
        for ci in range(len(cases)):
            npz_payload[f"free/{label}/case{ci}"] = runs[label][ci]["logits"]

        kls: list[float] = []
        pm_match: list[int] = []
        first_divs: list[int] = []
        exact = 0
        div_ranks: list[int] = []
        div_margins: list[float] = []
        div_steps_total = 0
        traj_agree = 0
        traj_steps = 0
        case_rows: list[dict] = []
        for ci, (b, c) in enumerate(zip(base, runs[label])):
            bt, ct = b["tokens"], c["tokens"]
            step_match = [int(x == y) for x, y in zip(bt, ct)]
            traj_agree += sum(step_match)
            traj_steps += len(step_match)
            div = next((i for i, m in enumerate(step_match) if not m), None)
            first_divs.append(N_NEW if div is None else div)
            exact += div is None
            if div is not None:
                div_steps_total += sum(1 for m in step_match if not m)
                row_p = matched[label][ci][div]
                row_b = ref_rows[ci][div]
                order = np.argsort(-row_p)
                rank = int(np.where(order == bt[div])[0][0]) + 1
                div_ranks.append(rank)
                div_margins.append(b["top2"][div][2])
            step_kl = [kl_bits(ref_rows[ci][s], matched[label][ci][s]) for s in range(N_NEW)]
            step_pm = [int(ref_rows[ci][s].argmax() == matched[label][ci][s].argmax())
                       for s in range(N_NEW)]
            kls.extend(step_kl)
            pm_match.extend(step_pm)
            case_rows.append({
                "case": ci, "kind": c["kind"], "prompt_sha256": c["prompt_sha256"],
                "tokens": ct, "fp32_tokens": bt,
                "first_divergence": div, "trajectory_steps_equal": sum(step_match),
                "prefix_matched_mean_KL_bits": float(np.mean(step_kl)),
                "prefix_matched_argmax_matches": sum(step_pm),
                "prefix_matched_step_KL_bits": step_kl,
            })
        assert len(pm_match) == len(cases) * N_NEW, (len(pm_match), len(pm_match))
        assert len(kls) == len(pm_match)

        pm_kl = kls

        def agg(idx: list[int]) -> dict:
            k = [pm_kl[i] for i in idx]
            m = [pm_match[i] for i in idx]
            return {"n_positions": len(k), "mean_KL_bits": float(np.mean(k)),
                    "max_KL_bits": float(np.max(k)), "argmax_match_rate": float(np.mean(m)),
                    "argmax_matches": int(sum(m))}

        every = list(range(len(pm_kl)))
        assert len(every) == len(cases) * N_NEW
        summary[label] = {
            "prefix_matched": {
                "all_8_prompts": agg(every),
                "anchor_prompts_only": agg([i for ci in anchor_idx
                                            for i in range(ci * N_NEW, (ci + 1) * N_NEW)]),
                "fresh_prompts_only": agg([i for ci in range(len(cases))
                                           if cases[ci]["kind"] == "fresh"
                                           for i in range(ci * N_NEW, (ci + 1) * N_NEW)]),
            },
            "free_running": {
                "exact_sequences": exact,
                "of_sequences": len(cases),
                "first_divergence_per_case": first_divs,
                "median_first_divergence": float(np.median(first_divs)),
                "min_first_divergence": int(min(first_divs)),
                "divergences_at_first_divergence_step": len(div_ranks),
                "fp32_margin_at_first_divergence": {
                    "values": div_margins,
                    "coinflip_below": COINFLIP_MARGIN,
                    "coinflip_count": sum(1 for m in div_margins if m < COINFLIP_MARGIN),
                },
                "fp32_token_rank_in_policy_at_first_divergence": {
                    "values": div_ranks,
                    "rank_2": sum(1 for r in div_ranks if r == 2),
                    "rank_le_5": sum(1 for r in div_ranks if r <= 5),
                    "rank_gt_50": sum(1 for r in div_ranks if r > 50),
                },
            },
        }
        summary[label]["free_running"]["token_agreement_rate"] = traj_agree / traj_steps
        summary[label]["free_running"]["token_agreement_count"] = [traj_agree, traj_steps]
        summary[label]["free_running"]["divergence_steps_total"] = div_steps_total
        per_case_by_width[label] = case_rows

    # ---- guards
    problems = []
    fp32_all = summary["FP32"]["prefix_matched"]["all_8_prompts"]
    if fp32_all["mean_KL_bits"] != 0.0 or fp32_all["argmax_match_rate"] != 1.0:
        problems.append({"guard": "fp32 identity", "got": fp32_all})
    if summary["FP32"]["free_running"]["exact_sequences"] != len(cases):
        problems.append({"guard": "fp32 trajectories", "got": "not all exact"})
    anchors_got = {}
    for label, anchor in ANCHORS.items():
        got = summary[label]["prefix_matched"]["anchor_prompts_only"]["mean_KL_bits"]
        anchors_got[label] = got
        if abs(got - anchor) > ANCHOR_RTOL * anchor:
            problems.append({"guard": "published anchor", "width": label,
                             "anchor": anchor, "got": got})
    if problems:
        print("GUARD FAILURE:", json.dumps(problems, indent=2), flush=True)
        print("numbers are NOT comparable to the published curve; exiting 1")
        return 1

    record = {
        "schema": "t64.pebble25.generation_divergence/2",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "classification": ("HOST-CPU, pinned 25M checkpoint, GPTQ group64 weights: "
                           "prefix-matched fidelity plus free-running greedy divergence; "
                           "no N64/RSP/PI/ROM/timing claim"),
        "checkpoint_sha256": ex.SHA,
        "revision": ex.PIN,
        "harness": {
            "module": str(SRC / "pebble25_mixed_quant.py"),
            "module_sha256": hashlib.sha256((SRC / "pebble25_mixed_quant.py").read_bytes()).hexdigest(),
            "vendored_quantizer": str(WS / "gptq_group64.py"),
            "vendored_quantizer_sha256": hashlib.sha256((WS / "gptq_group64.py").read_bytes()).hexdigest(),
            "decode_path": "prefill then one token per step with explicit position_ids, as teacher_cases",
            "tokens_per_case": N_NEW,
            "panel_sizes": {"anchors": sum(1 for k, _ in PANEL if k == "anchors"),
                            "fresh": sum(1 for k, _ in PANEL if k == "fresh")},
            "panel_note": ("fresh prompts declared in this file before the first run; never used "
                           "for GPTQ calibration or anchor scoring. Uncontaminated, not blind "
                           "held-out."),
            "coinflip_margin_threshold_logit_units": COINFLIP_MARGIN,
            "prefix_matched_definition": ("all widths scored on prompt + FP32's own 24-token "
                                          "greedy continuation, so every position shares one prefix"),
        },
        "anchors_published": ANCHORS,
        "anchors_reproduced_on_anchor_subset": anchors_got,
        "anchor_metric": "teacher-forced mean KL bits over 2 prompts x 24 positions",
        "summary": summary,
        "per_case": per_case_by_width,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 3),
        "withdrawn": {
            "what": "first version of this probe reported per-step KL and rank at EVERY free-running divergence step",
            "why_wrong": ("after the first divergence the two models are conditioned on different "
                          "prefixes, so distribution distances measure the prefix, not the "
                          "quantisation; it produced a mean of ~14 KL bits at divergence steps "
                          "against an anchor value of 0.0089"),
            "replaced_by": "prefix-matched pass plus first-divergence-only diagnostics",
        },
        "not_claimed": [
            "any N64, RSP, PI, ROM or hardware timing",
            "language quality, task accuracy or any judgement of the output text",
            "that greedy token divergence is a quality metric - it is a reproducibility bound",
            "that eight prompts represent anything beyond themselves",
        ],
    }
    if npz_path:
        np.savez_compressed(npz_path, **npz_payload)
    if out_path:
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out_path}")

    print(f"\n{'width':6s} | {'matched KL':>10s} {'max':>8s} {'top1':>7s} (192 pos)"
          f" | {'exact':>5s} {'traj':>6s} {'medDev':>6s} | first-div: margin, rank")
    for label, _ in WIDTHS:
        a = summary[label]["prefix_matched"]["all_8_prompts"]
        f = summary[label]["free_running"]
        m = f["fp32_margin_at_first_divergence"]
        r = f["fp32_token_rank_in_policy_at_first_divergence"]
        print(f"{label:6s} | {a['mean_KL_bits']:10.6g} {a['max_KL_bits']:8.4g} "
              f"{a['argmax_match_rate']:7.3f}        | {f['exact_sequences']}/{f['of_sequences']:<3d} "
              f"{f['token_agreement_rate']*100:5.1f}% {f['median_first_divergence']:6.1f} | "
              f"coinflip {m['coinflip_count']}/{len(m['values'])}, "
              f"rank2 {r['rank_2']}, >50 {r['rank_gt_50']}")
    print(f"wall clock (host CPU, labelled): {record['wall_clock_host_cpu_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
