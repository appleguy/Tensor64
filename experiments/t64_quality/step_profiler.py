"""Opt-in one-step torch.profiler capture for the T64-CS trainer (see train_t64cs.py --torch-profile-dir)."""
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function


class StepProfiler:
    def __init__(self, model, opt, out_dir):
        self.model, self.opt, self.out = model, opt, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.handles = []
        self.prof = None

    def _wrap(self, mod, name):
        ctx = {}

        def pre(m, a):
            ctx["rf"] = record_function(name)
            ctx["rf"].__enter__()

        def post(m, a, o):
            ctx.pop("rf").__exit__(None, None, None)

        self.handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]

    def start(self):
        m = self.model
        self._wrap(m.embedding, "MOD/embedding")
        if m.engram is not None:
            self._wrap(m.engram, "MOD/engram")
        self._wrap(m.final_norm, "MOD/final_norm")
        for i, b in enumerate(m.blocks):
            self._wrap(b, f"MOD/block{i}")
            self._wrap(b.attn_norm, "MOD/attn_norm")
            self._wrap(b.shared_ffn, "MOD/ffn")
            self._wrap(b.ffn_norm, "MOD/ffn_norm")
            if getattr(b, "experts", None) is not None:
                self._wrap(b.experts, "MOD/experts")
        from experiments.t64_quality import t64cs_hybrid as H
        self._H, self._attn0, self._step0 = H, H.attention, self.opt.step

        def attn(*a, **k):
            with record_function("MOD/attention"):
                return self._attn0(*a, **k)

        def ostep(*a, **k):
            with record_function("MOD/optimizer_step"):
                return self._step0(*a, **k)

        H.attention = attn
        self.opt.step = ostep
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_flops=True)
        self.prof.__enter__()

    def stop(self, step):
        torch.cuda.synchronize()
        wall = time.perf_counter() - self.t0
        self.prof.__exit__(None, None, None)
        for h in self.handles:
            h.remove()
        self._H.attention = self._attn0
        self.opt.step = self._step0
        prof = self.prof
        prof.export_chrome_trace(str(self.out / f"trace_step{step}.json"))
        ev = prof.key_averages()
        rows = []
        for e in ev:
            cuda_t = getattr(e, "self_device_time_total", None)
            if cuda_t is None:
                cuda_t = getattr(e, "self_cuda_time_total", 0)
            rows.append({"name": e.key, "count": e.count, "self_cuda_us": cuda_t,
                         "self_cpu_us": e.self_cpu_time_total, "cpu_total_us": e.cpu_time_total,
                         "estimated_flops": int(getattr(e, "flops", 0) or 0)})
        kern = sorted([r for r in rows if r["self_cuda_us"] > 0 and not r["name"].startswith("MOD/")],
                      key=lambda r: -r["self_cuda_us"])
        total_cuda = sum(r["self_cuda_us"] for r in kern)
        mods = {r["name"]: {"count": r["count"], "cpu_total_ms": r["cpu_total_us"] / 1e3} for r in rows if r["name"].startswith("MOD/")}
        summary = {"step": step, "wall_ms": wall * 1e3, "total_kernel_cuda_ms": total_cuda / 1e3,
                   "estimated_flops": sum(r["estimated_flops"] for r in rows),
                   "flops_note": "torch profiler estimate; excludes unsupported/fused operations, not a complete hardware FLOP count",
                   "gpu_busy_frac_of_wall": total_cuda / 1e6 / wall,
                   "top_kernels": kern[:40], "modules_cpu_ms": mods,
                   "all_rows": sorted(rows, key=lambda r: -r["self_cuda_us"])[:200]}
        (self.out / f"summary_step{step}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"[profile] wall {wall*1e3:.0f} ms, kernel CUDA {total_cuda/1e3:.0f} ms, busy {summary['gpu_busy_frac_of_wall']:.3f}; wrote {self.out}", flush=True)
