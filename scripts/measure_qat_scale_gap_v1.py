#!/usr/bin/env python3
"""CPU-only HOST / UNCLEAN scale-contract measurements; no corpus/console/GPU.

Read the frozen exporter records in place. Save results under Tensor64-Private.
A2 is optional at the CLI so fixture evidence is independently reproducible.
"""
import argparse
import gc
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from scripts import export_cdb3_x5v6_v1 as ex
from scripts.test_export_cdb3_x5v6_v1 import random_model

PROMPTS = [[2, 17, 233, 4097], [8191, 31, 1024, 7, 73]]


@torch.inference_mode()
def fixture_case(model, decoder, prompt, steps):
    captured = {}
    original = model._route

    def capture(router, h, *args, **kwargs):
        result = original(router, h, *args, **kwargs)
        captured[router] = result[0].reshape(-1).tolist()
        return result

    model._route = capture
    decoder.reset()
    prefix = list(prompt)
    host_routes, host_prefill = [], []
    for token in prefix:
        logits, routes = decoder.step(token)
        host_prefill.append(logits)
        host_routes.append(routes)
    records = []
    try:
        for step in range(steps):
            captured.clear()
            ref, _ = model(torch.tensor([prefix]))
            mismatches = [(p, r, captured[r][p], host_routes[p][r])
                          for p in range(len(prefix)) for r in range(10)
                          if captured[r][p] != host_routes[p][r]]
            a, b = int(ref[0, -1].argmax()), int(logits.argmax())
            records.append(dict(step=step, source_token=a, host_token=b,
                                max_logit_abs_error=float((ref[0, -1] - logits).abs().max()),
                                route_mismatches=mismatches))
            if step == 0:
                prefill_gap = float((ref[0] - torch.stack(host_prefill)).abs().max())
            if step + 1 < steps:
                prefix.append(a)
                logits, routes = decoder.step(a)
                host_routes.append(routes)
    finally:
        model._route = original
    first_token = next((r["step"] for r in records if r["source_token"] != r["host_token"]), None)
    first_route = next((r["step"] for r in records if r["route_mismatches"]), None)
    # Also compare independent free-running greedy sequences after a disagreement.
    decoder.reset()
    for token in prompt:
        logits, _ = decoder.step(token)
    host_tokens = []
    for step in range(steps):
        token = int(logits.argmax())
        host_tokens.append(token)
        if step + 1 < steps:
            logits, _ = decoder.step(token)
    source_tokens = [r["source_token"] for r in records]
    prefix_match = next((i for i, (a, b) in enumerate(zip(source_tokens, host_tokens)) if a != b), steps)
    return dict(prompt=prompt, steps=steps, prefill_max_logit_abs_error=prefill_gap,
                max_logit_abs_error=max(r["max_logit_abs_error"] for r in records),
                matching_greedy_prefix=prefix_match, first_greedy_divergence_step=first_token,
                first_route_divergence_step=first_route, source_tokens=source_tokens,
                host_free_running_tokens=host_tokens, per_step=records)


def fixture(frozen, steps):
    model = random_model(1996)
    decoder = ex.HostDecoder(frozen / "records")
    manifest = decoder.manifest if hasattr(decoder, "manifest") else ex.read_records(frozen / "records")[0]
    source_hash = ex.state_dict_sha256(model.state_dict())
    if source_hash != manifest["source_state_dict_sha256"]:
        raise AssertionError("regenerated source does not match frozen fixture")
    results = {}
    for mode in ("fp32", "q15"):
        model.set_qat_scale(mode)
        results[mode] = [fixture_case(model, decoder, p, steps) for p in PROMPTS]
    for r in results["q15"]:
        if (r["matching_greedy_prefix"] != steps or r["first_route_divergence_step"] is not None
                or max(r["max_logit_abs_error"], r["prefill_max_logit_abs_error"]) > 3e-6):
            raise AssertionError(f"Q15 source/record parity failed: {r}")
    return dict(source_state_dict_sha256=source_hash, frozen_records=str(frozen / "records"),
                tolerance=3e-6, comparison=results)


@torch.inference_mode()
def a2_case(model, prompt, steps):
    sequences = {mode: list(prompt) for mode in ("fp32", "q15")}
    records = []
    for step in range(steps):
        logits = {}
        # Logit gap on a common FP32-scale prefix; greedy sequences run independently.
        common = torch.tensor([sequences["fp32"]])
        for mode in sequences:
            model.set_qat_scale(mode)
            logits[mode] = model(common)[0][0, -1]
        tokens = {"fp32": int(logits["fp32"].argmax())}
        if sequences["fp32"] == sequences["q15"]:
            tokens["q15"] = int(logits["q15"].argmax())
        else:
            tokens["q15"] = int(model(torch.tensor([sequences["q15"]]))[0][0, -1].argmax())
        records.append(dict(step=step, max_logit_abs_gap=float((logits["fp32"] - logits["q15"]).abs().max()),
                            fp32_token=tokens["fp32"], q15_token=tokens["q15"]))
        for mode in sequences:
            sequences[mode].append(tokens[mode])
    first = next((r["step"] for r in records if r["fp32_token"] != r["q15_token"]), None)
    return dict(prompt=prompt, steps=steps, first_greedy_divergence_step=first,
                max_logit_abs_gap=max(r["max_logit_abs_gap"] for r in records), per_step=records)


def a2(path, steps):
    checkpoint_hash = ex.file_sha256(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"])).cpu().eval()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat()
    model.collect_stats = False
    if model.engram is not None:
        model.engram.collect_stats = False
    result = dict(checkpoint=str(path), checkpoint_sha256=checkpoint_hash,
                  checkpoint_step=ck.get("step"), tokens_seen=ck.get("tokens_seen"),
                  arch_config=ck["arch_config"], evidence="HOST / UNCLEAN; informational",
                  cases=[a2_case(model, p, steps) for p in PROMPTS])
    if ex.file_sha256(path) != checkpoint_hash:
        raise AssertionError("A2 checkpoint changed during measurement")
    return result


def microbench(iterations):
    """One tile-QAT linear forward+backward; same weights/inputs/gradient, CPU."""
    from experiments.t64_quality.model import fake_quantize_tile_int4
    torch.manual_seed(1996)
    w = (torch.randn(512, 512) * 0.02).requires_grad_()
    x = torch.randn(16, 512, requires_grad=True)
    grad = torch.randn(16, 512)
    samples = {mode: [] for mode in ("fp32", "q15")}
    for i in range(iterations + 5):
        for mode in (("fp32", "q15") if i % 2 == 0 else ("q15", "fp32")):
            w.grad = x.grad = None
            start = time.perf_counter()
            y = torch.nn.functional.linear(x, fake_quantize_tile_int4(w, scale_mode=mode))
            y.backward(grad)
            elapsed = (time.perf_counter() - start) * 1000
            if i >= 5:
                samples[mode].append(elapsed)
    medians = {mode: statistics.median(values) for mode, values in samples.items()}
    return dict(scope="CPU QAT linear forward+backward, 512x512 weights, 16 tokens; not full training",
                iterations=iterations, threads=torch.get_num_threads(), median_ms=medians,
                q15_overhead_percent=100 * (medians["q15"] / medians["fp32"] - 1), samples_ms=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--a2-checkpoint", type=Path)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bench-iterations", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.threads, args.steps, args.bench_iterations) < 1:
        p.error("threads, steps and bench-iterations must be positive")
    torch.set_num_threads(args.threads)
    result = dict(evidence="HOST / UNCLEAN", residuals=ex.RESIDUALS,
                  torch_version=torch.__version__, host=platform.platform(),
                  threads=args.threads, microbench=microbench(args.bench_iterations))
    if args.fixture:
        result["fixture"] = fixture(args.fixture, args.steps)
        print("frozen fixture Q15 parity passed (all routes and greedy tokens)", flush=True)
    gc.collect()
    if args.a2_checkpoint:
        result["a2"] = a2(args.a2_checkpoint, args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"result": str(args.out), "evidence": result["evidence"]}), flush=True)


if __name__ == "__main__":
    main()
