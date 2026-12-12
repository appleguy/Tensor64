"""One command that measures every kernel choice and saves a winner.

    python -m trainer_core.benchmark --model c2k117m --profile 3090 \
        --mix-json <mix.json> --val-bin <val.bin> --steps 20 --out-dir <dir>

For each registered op it runs the reference and every fast variant, writes one
JSONL row per choice (config hash, card, driver, torch, clocks, watts, tok/s,
peak memory, loss check) and saves the fastest loss-matching choice per op in
`<out-dir>/<benchmark-name>-winners.json`. Review the result before adopting
any choice in a training recipe.

A candidate must match its timed reference losses within `--loss-tol`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import torch

from . import config as C
from . import registry as R
from .train import Engine, parse_pins


def _gpu_sample(uuid: str | None) -> dict:
    if not uuid:
        return {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version,clocks.sm,power.draw",
             "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        name, driver, clock, power = (field.strip() for field in out.split(","))
        return dict(gpu=name, driver=driver, clocks_sm_mhz=clock, power_w=power)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def _plan_for(op: str, name: str, res: C.Resolved, baseline: dict) -> dict:
    plan = R.resolve_plan(res, pins=baseline)
    for k in plan:
        if k not in baseline:
            plan[k] = dict(plan[k], variant=R.REGISTRY.reference(k), name="reference",
                           reason="benchmark reference")
    if name != "reference":
        v = R.REGISTRY.get(op, name)
        plan[op] = dict(plan[op], variant=v, name=name, reason="benchmark candidate")
    return plan


def run_choice(res: C.Resolved, ops_plan: dict, mix, steps: int, *, warmup_steps: int,
               seed: int, compile_override: bool, device: str, gpu_uuid: str | None) -> dict:
    if device == "cuda":
        torch.cuda.empty_cache()
    t_build = time.perf_counter()
    eng = Engine(res, ops_plan, mix, seed=seed, compile_override=compile_override)
    build_s = time.perf_counter() - t_build
    total_steps = steps + warmup_steps
    for i in range(warmup_steps):
        eng.train_step(i, total_steps)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    before = _gpu_sample(gpu_uuid)
    t0 = time.perf_counter()
    losses = []
    for i in range(warmup_steps, total_steps):
        st = eng.train_step(i, total_steps)
        losses.append(st["loss"])
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    after = _gpu_sample(gpu_uuid)
    peak = (torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None
    tok = steps * eng.tokens_per_step
    row = dict(steps=steps, wall_s=round(wall, 2), tok_s=round(tok / max(1e-9, wall), 1),
               loss=round(sum(losses) / len(losses), 5),
               losses=losses,
               peak_mem_mib=round(peak, 1) if peak else None,
               power_w_start=before.get("power_w"), power_w_end=after.get("power_w"),
               clocks_sm_mhz_end=after.get("clocks_sm_mhz"), build_s=round(build_s, 1))
    del eng
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mix-json", required=True)
    ap.add_argument("--val-bin", default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--ops", default=",".join(R.OPS))
    ap.add_argument("--variants", default="", help="restrict to op=variant,op=variant")
    ap.add_argument("--baseline-pin", action="append", default=[], metavar="OP=VARIANT",
                    help="hold an operator at the same variant in every arm")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss-tol", type=float, default=0.02)
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)
    if a.steps < 1 or a.warmup_steps < 0 or not math.isfinite(a.loss_tol) or a.loss_tol < 0:
        ap.error("steps must be positive, and warmup steps and loss tolerance must be finite and nonnegative")
    R._load_kernels()

    model = C.load_model(a.model)
    profile = C.load_profile(a.profile)
    res = C.Resolved(model, profile)
    mix = json.loads(Path(a.mix_json).read_text())
    device = res.profile["device"]
    compile_override = False if a.no_compile else None
    ops = [o.strip() for o in a.ops.split(",") if o.strip()]
    baseline = parse_pins(a.baseline_pin)
    if set(ops) & baseline.keys():
        ap.error("baseline pins must be outside --ops")
    only = {}
    for item in filter(None, (s.strip() for s in a.variants.split(","))):
        k, v = item.split("=", 1)
        only[k] = v

    out_dir = Path(a.out_dir or (C.HERE / "benchmarks"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / f"benchmark-{res.shape_key}-{res.card}-torch{C.torch_tag()}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    gpu_uuid = None
    if device == "cuda":
        gpu_uuid = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "uuid", None)
        gpu_uuid = str(gpu_uuid) if gpu_uuid else None
    meta = _gpu_sample(gpu_uuid)
    base = dict(config_hash=res.config_hash, profile_hash=res.profile_hash, shape_key=res.shape_key,
                model=res.model_name, card=res.card, device=device, torch=torch.__version__,
                clocks=profile.get("clocks"), driver=meta.get("driver"), gpu=meta.get("gpu"),
                gpu_uuid=gpu_uuid, baseline_pins=baseline, steps=a.steps,
                warmup_steps=a.warmup_steps, seed=a.seed)
    rows = []
    by_op = {}
    for op in ops:
        candidates = [only[op]] if op in only else [v.name for v in R.REGISTRY.variants(op)]
        variants = ["reference", *(name for name in candidates if name != "reference")]
        ref_row = None
        for name in variants:
            plan = _plan_for(op, name, res, baseline)
            try:
                row = run_choice(res, plan, mix, a.steps, warmup_steps=a.warmup_steps,
                                 seed=a.seed, compile_override=compile_override, device=device,
                                 gpu_uuid=gpu_uuid)
                status = "ok"
            except Exception as exc:  # a broken fast variant must not lose the reference
                row = dict(steps=a.steps, status="error", error=f"{type(exc).__name__}: {exc}")
                status = "error"
            row.update(base, op=op, variant=name, status=status,
                       loss_ok=None, loss_ref=None, speedup=None)
            if name == "reference" and status == "ok":
                ref_row = row
            if ref_row is not None and status == "ok":
                row["loss_ref"] = ref_row["loss"]
                row["loss_ok"] = all(
                    math.isfinite(loss) and math.isfinite(ref)
                    and abs(loss - ref) <= a.loss_tol * max(1e-9, abs(ref))
                    for loss, ref in zip(row["losses"], ref_row["losses"], strict=True)
                )
                row["speedup"] = round(row["tok_s"] / max(1e-9, ref_row["tok_s"]), 3)
            rows.append(row)
            with open(rows_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row.get(k) for k in ("op", "variant", "status", "tok_s", "loss",
                                                      "loss_ok", "peak_mem_mib")}), flush=True)
        good = [r for r in rows if r["op"] == op and r.get("loss_ok") is True]
        if good:
            best = max(good, key=lambda r: r.get("tok_s") or 0)
            by_op[op] = dict(choice=best["variant"], tok_s=best.get("tok_s"),
                             loss=best.get("loss"), steps=best.get("steps"),
                             speedup=best.get("speedup"), torch=torch.__version__,
                             card=res.card, shape_key=res.shape_key,
                             config_hash=res.config_hash,
                             ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    path = None
    if by_op:
        path = R.save_winners(res.shape_key, res.card, by_op,
                              path=rows_path.with_suffix(".winners.json"),
                              meta=dict(rows=str(rows_path), model=res.model_name,
                                        config_hash=res.config_hash, gpu_uuid=gpu_uuid, **meta))
    print(json.dumps({"rows": str(rows_path), "winners": str(path) if path else None,
                      "ops": {k: v["choice"] for k, v in by_op.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
