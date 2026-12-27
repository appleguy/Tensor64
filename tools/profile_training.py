"""Profile a real training.fit run with a Lightning callback.

    python profile_training.py --out DIR [--skip N --clean N --events N --trace N] -- <training.fit args>

PYTHONPATH must include the matching training package, as for training.fit. Updates run in this order:
  skip    warm-up (compiles), ignored
  clean   no instrumentation: the reference seconds per update
  events  CUDA events at phase boundaries: the time split
  trace   torch.profiler (CPU + CUDA): kernels, ops, GPU busy
  memory  2 updates, peak allocation per phase (the trainer's logged peak_bytes is wrong for these two)
Then the trainer is asked to stop; no checkpoint is written. Results: DIR/summary.json, DIR/summary.md,
DIR/trace.json.gz, DIR/smi.csv.

    python profile_training.py --analyze DIR    # DIR/ops.md: GPU time by op and shape, host syncs, idle gaps

Set T64S_PAIR_STATE=1 on both diagnostic launches to compare canonical model
and optimizer states outside the timed windows with trainspeed/compare_updates.py.

Author: tensor64-profiler (Claude Sonnet 5.6).
"""
from __future__ import annotations

import argparse
import bisect
import functools
from contextlib import ExitStack, contextmanager
import gzip
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def launch_facts(events):
    """For each cuda_runtime call: (phase by launch time, enclosing host ops). Autograd-thread launches get the phase too."""
    spans = sorted((e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("t64:")
                    and e["name"] != "t64:ranked_step"), key=lambda e: e["ts"])
    starts = [e["ts"] for e in spans]

    def phase_at(ts):
        i = bisect.bisect_right(starts, ts) - 1
        while i >= 0 and i > bisect.bisect_right(starts, ts) - 4:
            if spans[i]["ts"] + spans[i]["dur"] >= ts:
                return spans[i]["name"][4:]
            i -= 1
        return "outside phases"

    threads = defaultdict(list)
    for e in events:
        if e.get("cat") in ("cpu_op", "cuda_runtime", "cuda_driver"):
            threads[e.get("tid")].append(e)
    calls = {}      # correlation -> (runtime event, phase, chain of enclosing cpu_op events, outermost first)
    for evs in threads.values():
        stack = []
        for e in sorted(evs, key=lambda x: (x["ts"], -x["dur"])):
            while stack and e["ts"] >= stack[-1]["ts"] + stack[-1]["dur"]:
                stack.pop()
            if e["cat"] == "cpu_op":
                stack.append(e)
            else:
                calls[e.get("args", {}).get("correlation")] = (e, phase_at(e["ts"]), tuple(stack))
    return calls


def analyze(out, updates=None, rows=30):
    """Offline second look at DIR/trace.json.gz: GPU time by launching operation and shape, host syncs, GPU idle. Writes DIR/ops.md."""
    with gzip.open(out / "trace.json.gz", "rt") as f:
        events = [e for e in json.load(f)["traceEvents"] if e.get("ph") == "X"]
    n = updates or sum(1 for e in events if e.get("cat") == "user_annotation" and e["name"] == "t64:muon")
    calls = launch_facts(events)
    dev = sorted((e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    phase_ms, by_op, by_node = defaultdict(float), defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    for e in dev:
        call = calls.get(e.get("args", {}).get("correlation"))
        phase, chain = (call[1], call[2]) if call else ("unmatched", ())
        phase_ms[phase] += e["dur"]
        leaf = chain[-1] if chain else None
        a = leaf.get("args", {}) if leaf else {}
        shape = f"{a.get('Input Dims', '')} {a.get('Input type', '')}"[:110]
        kind = "kernel" if e["cat"] == "kernel" else e["name"][:30]
        rec = by_op[(phase, leaf["name"] if leaf else "?", shape, kind)]
        rec[0] += e["dur"]
        rec[1] += 1
        node = next((c["name"] for c in chain if "evaluate_function" in c["name"]), chain[0]["name"] if chain else "?")
        rec = by_node[(phase, node.replace("autograd::engine::evaluate_function: ", "grad of "))]
        rec[0] += e["dur"]
        rec[1] += 1
    syncs = defaultdict(lambda: [0.0, 0])
    for call, phase, chain in calls.values():
        if "Synchronize" in call["name"]:
            rec = syncs[(phase, call["name"], " > ".join(c["name"][:60] for c in chain[-4:]) or "(no op)")]
            rec[0] += call["dur"]
            rec[1] += 1
    busy, end, gaps = 0.0, dev[0]["ts"], []
    for e in dev:
        a, b = e["ts"], e["ts"] + e["dur"]
        if a > end:
            gaps.append(a - end)
        busy += max(0.0, b - max(a, end))
        end = max(end, b)
    top = lambda d, k: sorted(d.items(), key=lambda x: -x[1][0])[:k]
    md = [f"# Trace analysis: {out} ({n} updates, per update; CPU times are under the profiler)", "",
          "## GPU ms by phase (by launch time)", ""]
    md += [f"- {p}: {v / 1000 / n:.1f} ms" for p, v in sorted(phase_ms.items(), key=lambda x: -x[1])]
    md += ["", "## GPU ms by launching op and input shape", "", "| ms | kernels | phase | op | input dims, types | |",
           "|---:|---:|---|---|---|---|"]
    md += [f"| {v / 1000 / n:.1f} | {c / n:.0f} | {p} | `{op[:60]}` | {shape} | {'' if kind == 'kernel' else kind} |"
           for (p, op, shape, kind), (v, c) in top(by_op, rows)]
    md += ["", "## GPU ms by autograd node (backward) or outermost op", "", "| ms | kernels | phase | node |", "|---:|---:|---|---|"]
    md += [f"| {v / 1000 / n:.1f} | {c / n:.0f} | {p} | `{node[:80]}` |" for (p, node), (v, c) in top(by_node, rows)]
    md += ["", "## Host calls that wait for the GPU", "", "| ms | calls | phase | call | inside |", "|---:|---:|---|---|---|"]
    md += [f"| {v / 1000 / n:.1f} | {c / n:.1f} | {p} | {name} | `{chain}` |"
           for (p, name, chain), (v, c) in top(syncs, 15)]
    idle = sum(gaps)
    md += ["", f"## GPU idle inside the window: {idle / 1000 / n:.0f} ms/update ({100 * idle / (idle + busy):.1f}%)", ""]
    for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, float("inf"))):
        g = [x for x in gaps if lo <= x < hi]
        md.append(f"- gaps {lo}-{hi} us: {len(g) / n:.0f}/update, {sum(g) / 1000 / n:.1f} ms")
    (out / "ops.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def state_fingerprint(state):
    """Stream named tensors and optimizer metadata without writing a checkpoint."""
    import torch

    def emit(value):
        if isinstance(value, dict):
            write(["mapping", len(value)])
            for key in sorted(value, key=str):
                write(key)
                emit(value[key])
        elif isinstance(value, (list, tuple)):
            write([type(value).__name__, len(value)])
            for child in value:
                emit(child)
        elif torch.is_tensor(value):
            write(["tensor", str(value.dtype), list(value.shape)])
            # Bound the host transfer even for the dense embedding table.
            tensor = value.detach()
            if not tensor.is_contiguous():
                tensor = tensor.cpu().contiguous()
            for part in tensor.reshape(-1).split(4 << 20):
                if part.numel():
                    stream.write(memoryview(part.cpu().contiguous().view(torch.uint8).numpy()))
        else:
            write(value)

    def write(item):
        stream.write(json.dumps(item, sort_keys=True).encode() + b"\n")

    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            emit(state)
        result = proc.stdout.read()
        if proc.wait():
            raise RuntimeError("zhash failed on the diagnostic state stream")
        return result.decode().split()[0]


def snapshot(module):
    # RowAdam exposes the canonical dense tensors even in compact training.
    return dict(model=state_fingerprint(module.model.state_dict()),
                dense=state_fingerprint(module.dense.state_dict()),
                sparse=state_fingerprint(module.sparse.state_dict()))


def runtime_settings(module):
    model = module.lib.model
    arch = getattr(model, "DENSE_ARCH", "")
    ragged = sys.modules.get(model.__package__ + ".ragged") if not arch else None
    if not arch and ragged is None:
        raise RuntimeError("The paired MoE profile did not load the ragged trainer")
    files = [Path(model.__file__), Path(module.lib.train.__file__), Path(__file__)]
    if ragged is not None:
        files.append(Path(ragged.__file__))
    elif arch == "s2" and model.__package__ + ".tiled" in sys.modules:
        files.append(Path(sys.modules[model.__package__ + ".tiled"].__file__))
    helper = files[0].with_name("muon_syrk.py")
    if helper.is_file():
        files.append(helper)
    rt = dict(context=model.CONTEXT, compact=module.sparse.compact,
              head_gate=any(n.endswith(".attention.gate_weight") for n, _ in module.model.named_parameters()),
              layout=getattr(ragged, "_LAYOUT", "0"),
              # The training path imports this helper only when a bucket is eligible.
              syrk_loaded=model.__package__ + ".muon_syrk" in sys.modules,
              sources={p.name: subprocess.check_output(["zhash", str(p)], text=True).split()[0]
                       for p in files})
    if arch:
        # Passes and expert defaults do not describe these models. The gains
        # are per visit even when multiple visits share the same block.
        rt.update(dense_arch=arch, stored_blocks=len(module.model.dense),
                  block_visits=module.model.ffn_gain.shape[0])
        if arch == "s2":
            rt.update(experts=model.EXPERTS, hidden=model.EXPERT_HIDDEN, topk=model.TOPK, tile=model.TILE)
    else:
        rt.update(experts=model.EXPERTS, hidden=model.EXPERT_HIDDEN, shared=model.HYBRID_SHARED,
                  topk=model.TOPK, passes=model.PASSES, visit=model.COMPILE_VISIT, bf16_cache=ragged._W_CACHE,
                  tiles=[ragged.PAIR_CFG, ragged.HG_SPLIT, ragged.OUT_CFG, ragged.WG_CFG],
                  fused_silu_requested=getattr(ragged, "_FUSED_SILU", False))
    return rt


class Probe:
    def __init__(self, a):
        self.out = a.out
        bounds, at = {}, 0
        for name, n in (("skip", a.skip), ("clean", a.clean), ("events", a.events), ("trace", a.trace), ("memory", 2)):
            bounds[name] = (at + 1, at + n)
            at += n
        self.bounds, self.last = bounds, at
        self.mode = "skip"
        self.step = 0
        self.steps = []           # events mode: one dict per update
        self.cur = None
        self.walls = {}           # step -> perf_counter at training_step entry
        self.seconds = defaultdict(list)     # mode -> trainer's own seconds
        self.tokens = defaultdict(list)
        self.memory = []
        self.prof = None
        self.smi = None
        self.windows = {}         # mode -> [unix start, unix end]
        self.done = False
        self.info = {}
        self.pair_state = os.environ.get("T64S_PAIR_STATE") == "1"
        self.offset = 0
        self.cleanup = ExitStack()
        self.active = {}

    def mode_of(self, step):
        for name, (lo, hi) in self.bounds.items():
            if lo <= step <= hi:
                return name
        return "after"

    # -- regions ---------------------------------------------------------
    def event(self):
        import torch
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    @contextmanager
    def phase(self, name):
        import torch
        if self.mode == "events" and self.cur is not None:
            start, c0 = self.event(), time.perf_counter()
            try:
                yield
            finally:
                self.cur["regions"].append((name, start, self.event(), time.perf_counter() - c0))
        elif self.mode == "trace":
            with torch.profiler.record_function("t64:" + name):
                yield
        elif self.mode == "memory" and name != "ranked_step":
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            try:
                yield
            finally:
                self.memory.append((self.step, name, before, torch.cuda.max_memory_allocated()))
        else:
            yield

    def optimizer_hooks(self, optimizer, name):
        def before(*_):
            self.enter(name)

        def after(*_):
            self.leave(name)

        self.cleanup.callback(optimizer.register_step_pre_hook(before).remove)
        self.cleanup.callback(optimizer.register_step_post_hook(after).remove)

    def enter(self, name):
        phase = self.active[name] = self.phase(name)
        phase.__enter__()

    def leave(self, name):
        self.active.pop(name).__exit__(None, None, None)

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        @functools.wraps(fn)
        def wrapped(*args, **kw):
            with self.phase(name):
                return fn(*args, **kw)

        self.cleanup.callback(setattr, owner, attr, fn)
        setattr(owner, attr, wrapped)

    # -- forward hooks on the one top-level model ------------------------
    def forward_pre(self, module, args):
        import torch
        if self.mode == "events" and self.cur is not None:
            self.cur["open"] = (self.event(), time.perf_counter())
        elif self.mode == "trace":
            self.cur_rf = torch.profiler.record_function("t64:forward")
            self.cur_rf.__enter__()
        elif self.mode == "memory":
            torch.cuda.reset_peak_memory_stats()
            self.cur_mem = torch.cuda.memory_allocated()

    def forward_post(self, module, args, output):
        import torch
        if self.mode == "events" and self.cur is not None:
            start, c0 = self.cur.pop("open")
            self.cur["regions"].append(("forward", start, self.event(), time.perf_counter() - c0))
        elif self.mode == "trace":
            self.cur_rf.__exit__(None, None, None)
        elif self.mode == "memory":
            self.memory.append((self.step, "forward", self.cur_mem, torch.cuda.max_memory_allocated()))

    # -- update boundaries -----------------------------------------------
    def begin(self, module):
        import torch
        self.step = module.progress["step"] + 1 - self.offset
        mode = self.mode_of(self.step)
        if mode != self.mode:
            torch.cuda.synchronize()
            if self.mode == "clean":
                self.clean_elapsed = time.perf_counter() - self.walls[self.bounds["clean"][0]]
            now = time.time()
            if self.mode in self.windows:
                self.windows[self.mode][1] = now
            self.windows[mode] = [now, now]
            if mode == "trace":
                self.prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True)
                self.prof.start()
            elif self.mode == "trace":
                self.prof.stop()
            self.mode = mode
            print(f"t64 profile: update {self.step} mode {mode}", flush=True)
        self.walls[self.step] = time.perf_counter()
        self.cur = None
        if mode == "events":
            self.cur = dict(step=self.step, start=self.event(), regions=[])
            self.steps.append(self.cur)

    def end(self, module):
        import torch
        rec = module.history[-1]
        self.seconds[self.mode].append(rec["seconds"])
        self.tokens[self.mode].append(rec["valid_targets"])
        if self.cur is not None:
            self.cur["end"] = self.event()
        if self.step >= self.last and not self.done:
            self.done = True
            torch.cuda.synchronize()
            self.windows[self.mode][1] = time.time()
            module.trainer.should_stop = True

    # -- results ----------------------------------------------------------
    def state_bytes(self, module):
        size = lambda t: t.numel() * t.element_size()
        model = module.model
        table = model.engram.rows.weight
        out = {"model weights (without n-gram table)": sum(size(p) for p in model.parameters() if p is not table),
               "n-gram table": size(table),
               "buffers": sum(size(b) for b in model.buffers())}
        out["n-gram optimizer (m, v, t)"] = sum(size(t) for t in (module.sparse.m, module.sparse.v, module.sparse.t))
        for name, opt in (("muon state", module.dense.muon), ("adamw state", module.dense.adamw)):
            out[name] = sum(size(v) for s in opt.state.values() for v in s.values()
                            if hasattr(v, "numel") and v.is_cuda)
        out["dense gradients held between updates"] = sum(
            size(p.grad) for p in model.parameters() if p is not table and p.grad is not None)
        return out

    def collect(self, module):
        import torch
        med = statistics.median
        r = dict(self.info)
        r["updates"] = dict(self.bounds)
        r["global_rows"], r["micro_rows"] = module.rows, module.micro
        r["seconds_per_update"] = {m: med(v) for m, v in self.seconds.items()}
        r["valid_targets_per_update"] = med(self.tokens["clean"])
        walls = {}
        for m, (lo, hi) in self.bounds.items():
            v = [self.walls[s + 1] - self.walls[s] for s in range(lo, hi) if s + 1 in self.walls]
            if v:
                walls[m] = med(v)
        r["wall_seconds_per_update"] = walls
        r["tokens_per_second_clean"] = r["valid_targets_per_update"] / walls["clean"]
        r["peak_allocated_bytes"] = max(h["peak_bytes"] for h in module.history[: self.bounds["trace"][1]])
        r["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        r["state_bytes"] = self.state_bytes(module)
        if self.pair_state:
            r["runtime"] = runtime_settings(module)
            r["final_state"] = snapshot(module)
            # End before starting event instrumentation, including inter-step work.
            r["clean_elapsed_s"] = self.clean_elapsed
            r["clean_targets_per_s"] = sum(self.tokens["clean"]) / self.clean_elapsed

        # time split from the event updates, medians over updates, ms
        split, cpu, counts = defaultdict(list), defaultdict(list), {}
        for i, s in enumerate(self.steps):
            base = s["start"]
            at = lambda e: base.elapsed_time(e)
            total = at(s["end"])
            sums, c, n = defaultdict(float), defaultdict(float), defaultdict(int)
            spans = [(name, at(a), at(b), dt) for name, a, b, dt in s["regions"]]
            for name, a, b, dt in spans:
                sums[name] += b - a
                c[name] += dt * 1000
                n[name] += 1
            ranked = next(x for x in spans if x[0] == "ranked_step")
            sums.pop("ranked_step")
            sums["data: read rows + hash"] = ranked[1]
            back = [x for x in spans if x[0] == "backward"]
            muon = [x for x in spans if x[0] == "muon"]
            if back and muon:
                sums["grad norm, clip, coalesce, host sync"] = muon[0][1] - back[-1][2]
            sums["other (host-to-device, zero_grad, bookkeeping)"] = total - sum(sums.values())
            if i + 1 < len(self.steps):
                sums["between updates (Lightning, step log, MLflow)"] = base.elapsed_time(self.steps[i + 1]["start"]) - total
            for k, v in sums.items():
                split[k].append(v)
            for k, v in c.items():
                cpu[k].append(v)
            counts = dict(n)
        r["time_split_ms"] = {k: statistics.mean(v) for k, v in split.items()}
        r["host_dispatch_ms"] = {k: statistics.mean(v) for k, v in cpu.items()}
        r["calls_per_update"] = counts

        mem = {}
        for _, name, before, peak in self.memory:
            b, p = mem.get(name, (0, 0))
            mem[name] = (max(b, before), max(p, peak))
        r["memory_by_phase_bytes"] = {k: dict(allocated_before=b, peak=p) for k, (b, p) in mem.items()}

        r.update(self.trace_facts())
        if self.pair_state:
            calls = r["candidate_calls_per_update"]
            rt = r["runtime"]
            r["requested_layout"] = rt["layout"]
            if "dense_arch" not in rt:
                # The compiled reduction has no stable kernel name. It is created
                # lazily on the first CUDA backward that actually consumes routes.
                ragged = sys.modules[module.lib.model.__package__ + ".ragged"]
                rt["layout"] = ("retain" if getattr(ragged, "_route_vjp_compiled", None) is not None else
                                "compact" if calls["_compact_mul"] else
                                "transpose" if calls["_transpose_tiles"] else "0")
                rt["fused_silu"] = bool(rt["fused_silu_requested"] and calls["_compact_mul"] and rt["layout"] == "compact")
                if calls["_weight_grad"] and hasattr(ragged, "weight_grad_parts"):
                    rt["weight_grad_parts"] = ragged.weight_grad_parts(rt["layout"] == "compact", rt["experts"],
                                                                        rt["hidden"], rt["topk"])
            rt["engine"] = module.identity["engine"]
            r["requested_engine"] = module.identity["requested_engine"]
            r["effective_muon"] = "syrk" if calls["_syrk"] else "torch"
        self.smi_facts(r)
        (self.out / "summary.json").write_text(json.dumps(r, indent=1) + "\n")
        (self.out / "summary.md").write_text(markdown(r))
        self.log_mlflow(module, r)
        print("t64 profile: wrote " + str(self.out / "summary.md"), flush=True)

    def trace_facts(self):
        path = self.out / "trace.json"
        self.prof.export_chrome_trace(str(path))
        events = [e for e in json.loads(path.read_text())["traceEvents"] if e.get("ph") == "X"]
        with path.open("rb") as src, gzip.open(str(path) + ".gz", "wb", compresslevel=4) as dst:
            dst.write(src.read())
        path.unlink()
        n = self.bounds["trace"][1] - self.bounds["trace"][0] + 1
        dev = sorted((e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
        calls = launch_facts(events)
        kern, kcount, phase_kern = defaultdict(float), defaultdict(int), defaultdict(lambda: defaultdict(float))
        busy, end, first, gaps = 0.0, None, None, []
        for e in dev:
            a, b = e["ts"], e["ts"] + e["dur"]
            kern[e["name"]] += e["dur"]
            kcount[e["name"]] += 1
            call = calls.get(e.get("args", {}).get("correlation"))
            phase = call[1] if call else "outside phases"
            phase_kern[phase][e["name"]] += e["dur"]
            if end is None:
                first, end = a, b
                busy += e["dur"]
                continue
            if a > end:
                gaps.append(a - end)
                busy += b - a
                end = b
            elif b > end:
                busy += b - end
                end = b
        cpu_self = defaultdict(float)
        # self time of host ops: duration minus directly nested ops, per thread
        threads = defaultdict(list)
        for e in events:
            if e.get("cat") in ("cpu_op", "cuda_runtime", "cuda_driver", "python_function", "user_annotation"):
                threads[e.get("tid")].append(e)
        for evs in threads.values():
            stack = []
            for e in sorted(evs, key=lambda x: (x["ts"], -x["dur"])):
                while stack and e["ts"] >= stack[-1]["ts"] + stack[-1]["dur"]:
                    stack.pop()
                if stack:
                    cpu_self[stack[-1]["name"]] -= e["dur"]
                cpu_self[e["name"]] += e["dur"]
                stack.append(e)
        top = lambda d, k: [[name[:140], v / 1000 / n] for name, v in sorted(d.items(), key=lambda x: -x[1])[:k]]
        return {"gpu_busy_fraction_trace": busy / (end - first) if dev else None,
                "gpu_idle_gaps_over_1ms_per_update": sum(1 for g in gaps if g > 1000) / n,
                "gpu_idle_ms_in_gaps_over_1ms_per_update": sum(g for g in gaps if g > 1000) / 1000 / n,
                "kernels_per_update": len(dev) / n,
                "candidate_calls_per_update": {
                    key: sum(count for name, count in kcount.items() if key in name) / n
                    for key in ("_compact_mul", "_transpose_tiles", "_syrk", "_weight_grad")},
                "top_kernels_ms_per_update": [[a, b, kcount[next(k for k in kern if k[:140] == a)] / n] for a, b in top(kern, 30)],
                "kernels_by_phase_ms_per_update": {p: top(d, 6) for p, d in phase_kern.items()},
                "phase_kernel_total_ms_per_update": {p: sum(d.values()) / 1000 / n for p, d in phase_kern.items()},
                "top_host_self_ms_per_update": top(cpu_self, 20)}

    def smi_facts(self, r):
        if self.smi is None:
            return
        self.smi.terminate()
        self.smi.wait()
        from datetime import datetime
        rows = []
        for line in (self.out / "smi.csv").read_text().splitlines():
            f = [x.strip() for x in line.split(",")]
            try:
                t = datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                rows.append((t, *map(float, f[1:])))
            except (ValueError, IndexError):
                continue
        lo, hi = self.windows["clean"]
        w = [x for x in rows if lo <= x[0] <= hi]
        if w:
            keys = ("util_gpu_pct", "util_mem_pct", "mem_used_mib", "power_w", "sm_clock_mhz", "temp_c")
            r["nvidia_smi_clean"] = {k: statistics.mean(x[i + 1] for x in w) for i, k in enumerate(keys)}
            r["nvidia_smi_clean"]["samples"] = len(w)

    def log_mlflow(self, module, r):
        logger = module.trainer.logger
        if logger is None:
            return
        try:
            from training import mlflow_hook
            r["mlflow_run_id"] = logger.run_id
            (self.out / "summary.json").write_text(json.dumps(r, indent=1) + "\n")
            (self.out / "summary.md").write_text(markdown(r))
            mlflow_hook.finish_profile(logger, self.out, r)
        except Exception as ex:     # noqa: BLE001
            print(f"t64 profile: MLflow artifacts missing: {ex!r}", file=sys.stderr)


def markdown(r):
    s, w = r["seconds_per_update"], r["wall_seconds_per_update"]
    gib = lambda b: f"{b / 2**30:.2f} GiB"
    out = [f"# Profile: {r.get('gpu')} ({r.get('host')}), micro {r['micro_rows']} of {r['global_rows']} rows",
           f"MLflow run {r.get('mlflow_run_id')}; torch {r.get('torch')}", "",
           f"- seconds/update (trainer timer): {s['clean']:.3f} clean, {s.get('events', 0):.3f} with events, "
           f"{s.get('trace', 0):.3f} under torch.profiler",
           f"- wall seconds/update (start to start): {w['clean']:.3f} clean; "
           f"**{r['tokens_per_second_clean']:,.0f} tokens/s** ({r['valid_targets_per_update']:,.0f} targets/update)",
           f"- GPU kernel busy (trace): {100 * (r['gpu_busy_fraction_trace'] or 0):.1f}%; idle gaps >1 ms: "
           f"{r['gpu_idle_gaps_over_1ms_per_update']:.0f}/update, {r['gpu_idle_ms_in_gaps_over_1ms_per_update']:.0f} ms; "
           f"{r['kernels_per_update']:.0f} kernels/update",
           f"- peak allocated {gib(r['peak_allocated_bytes'])}, reserved {gib(r['peak_reserved_bytes'])}"]
    if "nvidia_smi_clean" in r:
        m = r["nvidia_smi_clean"]
        out.append(f"- nvidia-smi, clean window: util {m['util_gpu_pct']:.0f}%, memory controller {m['util_mem_pct']:.0f}%, "
                   f"{m['power_w']:.0f} W, SM {m['sm_clock_mhz']:.0f} MHz, {m['temp_c']:.0f} C")
    out += ["", "## Time split per update (CUDA events)", "", "| phase | ms | % | host dispatch ms | calls |", "|---|---:|---:|---:|---:|"]
    total = sum(r["time_split_ms"].values())
    for k, v in sorted(r["time_split_ms"].items(), key=lambda x: -x[1]):
        d = r["host_dispatch_ms"].get(k)
        out.append(f"| {k} | {v:.1f} | {100 * v / total:.1f} | {'' if d is None else f'{d:.1f}'} | {r['calls_per_update'].get(k, '')} |")
    out += ["", "## Costliest GPU kernels (ms per update)", "", "| kernel | ms | calls |", "|---|---:|---:|"]
    out += [f"| `{n}` | {v:.1f} | {c:.0f} |" for n, v, c in r["top_kernels_ms_per_update"]]
    out += ["", "## Kernels by phase (ms per update)", ""]
    for p, v in sorted(r["phase_kernel_total_ms_per_update"].items(), key=lambda x: -x[1]):
        top = "; ".join(f"`{n[:70]}` {ms:.1f}" for n, ms in r["kernels_by_phase_ms_per_update"][p][:4])
        out.append(f"- **{p}** {v:.0f} ms: {top}")
    out += ["", "## Host self time under the profiler (ms per update)", ""]
    out += [f"- `{n}` {v:.1f}" for n, v in r["top_host_self_ms_per_update"][:12]]
    out += ["", "## GPU memory", "", "| held state | size |", "|---|---:|"]
    out += [f"| {k} | {gib(v)} |" for k, v in r["state_bytes"].items()]
    out += ["", "| phase | allocated before | peak inside |", "|---|---:|---:|"]
    out += [f"| {k} | {gib(v['allocated_before'])} | {gib(v['peak'])} |" for k, v in r["memory_by_phase_bytes"].items()]
    return "\n".join(out) + "\n"


def profile_callback(probe):
    import torch
    from lightning.pytorch import Callback

    class UpdateProfile(Callback):
        def on_train_start(self, trainer, module):
            probe.offset = module.progress["step"]
            if probe.pair_state:
                probe.info.update(start_step=probe.offset, start_cursor=module.progress["cursor"],
                                  initial_state=snapshot(module), capability=list(torch.cuda.get_device_capability()),
                                  checkpoint=(module.restart or {}).get("checkpoint_sha256"))
            probe.optimizer_hooks(module.dense.muon, "muon")
            probe.optimizer_hooks(module.dense.adamw, "adamw")
            probe.cleanup.callback(module.model.register_forward_pre_hook(probe.forward_pre).remove)
            probe.cleanup.callback(module.model.register_forward_hook(probe.forward_post).remove)
            probe.wrap(module.lib.distributed, "masked_ce", "loss")
            probe.wrap(module.lib.distributed, "ranked_step", "ranked_step")
            probe.wrap(module.sparse, "update", "n-gram row optimizer")
            probe.wrap(module.model, "balance", "routing balance")
            p = torch.cuda.get_device_properties(0)
            probe.info.update(gpu=p.name, gpu_uuid=str(p.uuid), host=os.uname().nodename, torch=torch.__version__,
                              affinity_cpus=len(os.sched_getaffinity(0)), argv=sys.argv[1:],
                              env={k: v for k, v in os.environ.items() if k.startswith(("T64_", "TORCH", "PYTORCH_"))})
            uuid = str(p.uuid) if str(p.uuid).startswith("GPU-") else "GPU-" + str(p.uuid)
            probe.smi = subprocess.Popen(
                ["nvidia-smi", "--id=" + uuid, "-lms", "200", "--format=csv,noheader,nounits",
                 "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu"],
                stdout=(probe.out / "smi.csv").open("w"))

        def on_before_backward(self, trainer, pl_module, loss):
            probe.enter("backward")

        def on_after_backward(self, trainer, pl_module):
            probe.leave("backward")

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            probe.begin(pl_module)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            probe.end(pl_module)

        def on_train_end(self, trainer, pl_module):
            if probe.done:
                probe.collect(pl_module)

        def teardown(self, trainer, pl_module, stage):
            probe.cleanup.close()
            if probe.smi is not None and probe.smi.poll() is None:
                probe.smi.terminate()
                probe.smi.wait()

    return UpdateProfile()


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["--analyze"]:      # --analyze DIR: no run, only re-read a saved trace
        return analyze(Path(argv[1]))
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, type=Path, help="profile results folder")
    p.add_argument("--skip", type=int, default=32)
    p.add_argument("--clean", type=int, default=48)
    p.add_argument("--events", type=int, default=48)
    p.add_argument("--trace", type=int, default=4)
    a = p.parse_args(argv[:cut])
    a.out.mkdir(parents=True, exist_ok=True)
    probe = Probe(a)
    from training import fit
    fit_args = fit.parser().parse_args(argv[cut + 1:])
    fit.run(fit_args, callbacks=[profile_callback(probe)],
            diagnostic_updates=probe.last if fit_args.pinned_parent else None)
    if not probe.done or not (a.out / "summary.json").exists():
        raise SystemExit("t64 profile: the run ended before the profile window did")


if __name__ == "__main__":
    main()
