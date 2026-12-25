"""Benchmark the ragged Triton expert block (forward + backward) under launch configs, and check bit-equality.

    python ragged_bench.py --l1 TRAINER_L1_DIR --out RESULT.json [--tokens 16384 --iters 20]

Loads the given trainer's ragged.py and runs Ragged.apply at the long-run expert shape by default (128 experts x 128 hidden,
half-shared up 64, top-16, width 512; --experts/--hidden/--shared-up/--topk for others) on random routing. For each mode it sets ragged.PAIR_CFG / HG_SPLIT / OUT_CFG /
WG_CFG (see T64_RAGGED_TUNE in ragged.py), times forward and forward + backward with CUDA events, and compares the output
and every gradient (inputs, router mix, the three fp32 expert gradients) with the base mode, bit for bit.
Author: tensor64-trainspeed (Claude Opus 5.5), session 4e74c277-7124-4b6e-b5cd-f45ae4217188.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch

B = ((4, 32), None, (128, 4), (64, 64, 4))  # the current launch configs
MODES = {  # name: (PAIR_CFG (warps, BK), HG_SPLIT (dot warps, dot BK, epilogue rows, epilogue warps) or None,
           #        OUT_CFG (BN, warps), WG_CFG (BN, BK, warps))
    "base": B,
    "legacy-8w": ((8, 16), (8, 32, 16, 4), B[2], B[3]),   # historical "tune", superseded
    "split-w4-bk32": (B[0], (4, 32, 16, 4)) + B[2:],
    "split-w4-epi8": (B[0], (4, 16, 8, 4)) + B[2:],
    "split-w8-bk16-epi8": (B[0], (8, 16, 8, 4)) + B[2:],
    "pair8x32": ((8, 32),) + B[1:],
    "split-bk16": (B[0], (8, 16, 16, 4)) + B[2:],
    "split-epi8": (B[0], (8, 32, 8, 4)) + B[2:],
    "split-epi32w8": (B[0], (8, 32, 32, 8)) + B[2:],
    "split-w4": (B[0], (4, 16, 16, 4)) + B[2:],
    "out-w8": B[:2] + ((128, 8), B[3]),
    "out-bn64": B[:2] + ((64, 4), B[3]),
    "wg-128x32w8": B[:3] + ((128, 32, 8),),
    "wg-64x32w4": B[:3] + ((64, 32, 4),),
    "wg-128x64w8": B[:3] + ((128, 64, 8),),
    "wg-32x64w4": B[:3] + ((32, 64, 4),),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--calls-per-refresh", type=int, help="Visits per stack per update for estimating cache cost")
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--shared-up", type=int, default=64, help="hybrid half-shared up width (T64_HYBRID_SHARED)")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--modes", help="Comma-separated launch configs. adopted uses the trainer's own device settings.")
    ap.add_argument("--compact-combined", action="store_true", help="Compare adopted compact and the combined wide SM86 tiles")
    ap.add_argument("--layouts", help="Compare 0,compact,transpose or 0,retain (wide) on adopted tiles with the live BF16 weight cache")
    ap.add_argument("--device", default="cuda", help="cpu only with TRITON_INTERPRET=1 (logic check, no timing)")
    a = ap.parse_args()
    if a.calls_per_refresh is not None and a.calls_per_refresh <= 0:
        ap.error("--calls-per-refresh must be positive")
    spec = importlib.util.spec_from_file_location("ragged", Path(a.l1) / "ragged.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    dev = torch.device(a.device)
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev)
    cap = torch.cuda.get_device_capability(dev) if dev.type == "cuda" else None
    configs = dict(MODES, tune=R.TUNED_CFG[(8, 9)], tune86=R.TUNED_CFG[(8, 6)],
                   adopted=R.TUNED_CFG.get(cap, R.DEFAULT_CFG))
    if a.compact_combined:
        if a.layouts or a.modes or cap != (8, 6) or (a.experts, a.hidden, a.shared_up, a.topk) != (64, 256, 128, 8):
            ap.error("combined tiles require wide compact SM86")
        R._cap, R._W_CACHE = cap, True
        pair, split, out, wg = configs["adopted"]
        configs["combined"] = ((8, 32), split, (128, 4), wg)
        cases = [("compact", "adopted", "compact"), ("compact-tiles", "combined", "compact")]
    elif a.layouts:
        if a.modes or not hasattr(R, "_LAYOUT") or cap not in R.TUNED_CFG:
            ap.error("--layouts requires the layout-capable trainer and a tuned GPU, without --modes")
        base, *layouts = a.layouts.split(",")
        if base != "0" or not layouts or not set(layouts) <= {"compact", "transpose", "retain"}:
            ap.error("Start with 0 and choose compact, transpose or retain")
        if "retain" in a.layouts and a.topk != 8:
            ap.error("Route retention is available for the wide top-8 shape")
        if (a.experts, a.hidden, a.shared_up, a.topk) not in ((64, 256, 128, 8), (128, 128, 64, 16)):
            ap.error("Unsupported compact layout shape")
        R._cap = cap
        R._W_CACHE = True
        cases = [("adopted-" + layout, "adopted", layout) for layout in a.layouts.split(",")]
    else:
        names = a.modes.split(",") if a.modes else list(MODES) + ["tune", "tune86"]
        cases = [(name, name, getattr(R, "_LAYOUT", "0")) for name in names]
    g = torch.Generator(device="cpu").manual_seed(0)
    n, k, E, H, P, D = a.tokens, a.topk, a.experts, a.hidden, a.shared_up, 512
    u1 = torch.randn(n, D, generator=g).to(dev).requires_grad_()
    u2 = torch.randn(n, D, generator=g).to(dev).requires_grad_()
    s = torch.randn(n, P, generator=g).to(dev).requires_grad_()
    expert = torch.rand(n, E, generator=g).argsort(dim=1)[:, :k].to(dev)
    mix = torch.rand(n, k, generator=g).to(dev)
    mix = (mix / mix.sum(1, keepdim=True)).requires_grad_()
    gate = torch.nn.Parameter((torch.randn(E, H, D, generator=g) * 0.044).to(dev))
    up = torch.nn.Parameter((torch.randn(E, P, D, generator=g) * 0.044).to(dev))
    down = torch.nn.Parameter((torch.randn(E, D, H, generator=g) * 0.088).to(dev))
    dy = torch.randn(n, D, generator=g).to(dev) * 1e-3
    t, _ = R.plan(expert, E)

    def run(backward=True):
        for x in (u1, u2, s, mix, gate, up, down):
            x.grad = None
        y = R.Ragged.apply(u1, u2, s, mix, (gate, up, down), t, None)
        if backward:
            y.backward(dy)
        return y

    def timed(call):
        if dev.type != "cuda":
            return 0.0
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(a.iters):
            call()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / a.iters

    def refresh():
        # The original BF16 copies are already warm. Charge the extra copies
        # once per changed gate/up pair, separately from the reusable hot path.
        R._wt_cache.clear()
        R._bfw_transposed(gate)
        R._bfw_transposed(up)

    result = dict(gpu=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu-interpreter", tokens=n, topk=k, experts=E, hidden=H, shared_up=P,
                  iters=a.iters, modes={}, capability=cap, warmup=3, bf16_cache=R._W_CACHE,
                  reference=cases[0][0], calls_per_refresh=a.calls_per_refresh)
    ref = None
    for name, config, layout in cases:
        R._LAYOUT = layout
        R.PAIR_CFG, R.HG_SPLIT, R.OUT_CFG, R.WG_CFG = configs[config]
        y = run()
        if (a.layouts or a.compact_combined) and bool(y.grad_fn.compact) != (layout == "compact"):
            raise RuntimeError("Requested layout was not selected by the trainer")
        if a.layouts and bool(getattr(y.grad_fn, "transpose_weights", False)) != (layout == "transpose"):
            raise RuntimeError("Unexpected weight layout in the trainer")
        if a.layouts and bool(getattr(y.grad_fn, "retain_routes", False)) != (layout == "retain"):
            raise RuntimeError("Unexpected saved-route policy in the trainer")
        got = dict(y=y.detach().clone(), **{nm: x.grad.detach().clone() for nm, x in
                   dict(u1=u1, u2=u2, s=s, mix=mix, gate=gate, up=up, down=down).items()})
        if ref is None:
            ref = got
        same = {nm: bool(torch.equal(v, ref[nm])) for nm, v in got.items()}
        diff = {nm: float((v.float() - ref[nm].float()).abs().max() / ref[nm].float().abs().max().clamp_min(1e-30))
                for nm, v in got.items() if not same[nm]}
        fwd, both = timed(lambda: run(False)), timed(run)
        refresh_ms = timed(refresh) if layout == "transpose" else 0.0
        result["modes"][name] = dict(layout=layout, pair_cfg=R.PAIR_CFG, hg_split=R.HG_SPLIT, out_cfg=R.OUT_CFG, wg_cfg=R.WG_CFG, fwd_ms=round(fwd, 4),
                                     bwd_ms=round(both - fwd, 4), total_ms=round(both, 4),
                                     extra_refresh_ms=round(refresh_ms, 4),
                                     extra_cached_bytes=(gate.numel() + up.numel()) * 2 if layout == "transpose" else 0,
                                     route_bytes_per_visit=n * k * D * 2 if layout == "retain" else 0,
                                     bit_identical=all(same.values()), rel_diff=diff)
        if a.calls_per_refresh:
            result["modes"][name]["estimated_ms_with_refresh"] = round(both + refresh_ms / a.calls_per_refresh, 4)
        print(name, result["modes"][name], flush=True)
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
