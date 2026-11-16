#!/usr/bin/env python3
"""Rank D640 trainer time by part from torch.profiler chrome traces.

Pairs with `train_t64cs_d640.py --torch-profile-dir` (see step_profiler.py), which wraps the model
modules in `MOD/*` record_function ranges and exports trace_step<N>.json. Every GPU kernel in the
trace is attributed to the innermost enclosing MOD range, so nested hooks cannot double-count; a
kernel that falls outside every MOD range lands in `outside-modules` (optimizer step, QAT inside
linear layers, rope/gate/moe-dispatch code with no hook, data-loader work). Output is a JSON summary
plus a ranked text table whose entries name the levers measured in prior trainer-perf notes.

Usage:
  python -m experiments.t64_quality.profile_parts DIR_OR_TRACE... [--out parts.json] [--top 3]
Stdlib only: no torch import, so the same file runs on the host that holds the trace.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MOD_PREFIX = "MOD/"
US_PER_MS = 1.0e3

# Part -> levers to consider, keyed by the MOD range name (longest matching prefix wins).
PART_LEVERS: Dict[str, Tuple[str, str]] = {
    "MOD/attention": ("flash/sdpa fused attention, jit-eltwise rope", "attn kernel time inside T64Q1Attention"),
    "MOD/ffn": ("jit-eltwise swiglu/rms fusion", "shared SwiGLU FFN"),
    "MOD/experts": ("fused MoE (grouped GEMM), compact dispatch", "streamed expert pool"),
    "MOD/engram": ("sparse/coalesced engram grads, --perf-q15-cache", "Engram lookup + backward"),
    "MOD/embedding": ("tied input head, fp8/bf16 embedding", "token embedding"),
    "MOD/final_norm": ("jit-eltwise rms", "final RMSNorm"),
    "MOD/optimizer_step": ("fused/foreach AdamW, engram sparse optimizer", "optimizer step"),
    "MOD/block": ("MoE dispatch + rope/gate residual inside the block", "block-level time not in a child hook"),
    "outside-modules": ("--perf-q15-cache, --perf-async-save, pinned_prefetch, compile flags",
                        "kernels with no enclosing MOD range (QAT-in-linear, dispatch, copies)"),
}


class TraceError(ValueError):
    pass


def load_events(path: Path) -> List[dict]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TraceError(f"{path}: {exc}") from exc
    events = raw.get("traceEvents") if isinstance(raw, dict) else raw
    if not isinstance(events, list):
        raise TraceError(f"{path}: no traceEvents list")
    return [e for e in events if isinstance(e, dict)]


def _ac2g_launchers(events: Iterable[dict]) -> Dict[Tuple[object, float], Tuple[object, float]]:
    """Map GPU kernel (tid, rounded_ts) -> CPU launcher (tid, ts) via ac2g flow events."""
    starts: Dict[object, Tuple[object, float]] = {}
    finishes: List[dict] = []
    for e in events:
        if e.get("cat") == "ac2g" and "id" in e and "ts" in e:
            if e.get("ph") == "s":
                starts[e["id"]] = (e.get("tid"), float(e["ts"]))
            elif e.get("ph") == "f":
                finishes.append(e)
    out: Dict[Tuple[object, float], Tuple[object, float]] = {}
    for fe in finishes:
        s = starts.get(fe["id"])
        if s is not None:
            out[(fe.get("tid"), round(float(fe["ts"]), 3))] = s
    return out


def _ranges(events: Iterable[dict], prefix: str = MOD_PREFIX) -> List[dict]:
    """Return complete {name, ts, dur, tid} ranges, pairing B/E stacks per thread."""
    out: List[dict] = []
    stacks: Dict[object, List[dict]] = {}
    for e in events:
        ph, name = e.get("ph"), str(e.get("name", ""))
        if ph == "X" and name.startswith(prefix) and "ts" in e:
            out.append({"name": name, "ts": float(e["ts"]), "dur": float(e.get("dur", 0)), "tid": e.get("tid")})
        elif ph == "B" and name.startswith(prefix):
            stacks.setdefault(e.get("tid"), []).append({"name": name, "ts": float(e.get("ts", 0.0)), "tid": e.get("tid")})
        elif ph == "E":
            stack = stacks.get(e.get("tid"))
            if stack:
                top = stack.pop()
                out.append({"name": top["name"], "ts": top["ts"], "dur": max(0.0, float(e.get("ts", 0.0)) - top["ts"]), "tid": top["tid"]})
    return out


def _kernels(events: Iterable[dict]) -> List[dict]:
    return [{"name": str(e["name"]), "ts": float(e["ts"]), "dur": float(e.get("dur", 0)), "tid": e.get("tid")}
            for e in events
            if e.get("ph") == "X" and e.get("cat") == "kernel" and "ts" in e and e.get("dur")]


def classify_kernel(name: str) -> str:
    nl = name.lower()
    if "flash" in nl or "sdpa" in nl or "fmha" in nl:
        return "attention_flash"
    if "adam" in nl or "multi_tensor" in nl:
        return "optimizer_adamw"
    if "cutlass" in nl or "gemm" in nl or "cublas" in nl or "wmma" in nl or "bmm" in nl:
        return "gemm_linear_moe"
    if "triton" in nl:
        return "triton_fused"
    if "elementwise" in nl or "unrolled" in nl or "vectorized" in nl:
        return "elementwise"
    if "reduce" in nl:
        return "reduce_norm"
    if "index" in nl or "gather" in nl or "scatter" in nl or "sort" in nl or "radix" in nl:
        return "index_moe_engram"
    return "other"


def attribute(
    kernels: Sequence[dict],
    ranges: Sequence[dict],
    launchers: Optional[Dict[Tuple[object, float], Tuple[object, float]]] = None,
) -> Tuple[Dict[str, List[dict]], List[dict]]:
    """Innermost enclosing range per kernel (via ac2g CPU launch when present, else ts overlap)."""
    parts: Dict[str, List[dict]] = {}
    outside: List[dict] = []
    by_tid: Dict[object, List[dict]] = {}
    for r in ranges:
        by_tid.setdefault(r.get("tid"), []).append(r)
    for k in kernels:
        best: Optional[dict] = None
        launch = launchers.get((k.get("tid"), round(k["ts"], 3))) if launchers else None
        if launch is not None:
            ltid, lts = launch
            for r in by_tid.get(ltid, ()):
                if r["ts"] <= lts < r["ts"] + r["dur"] and (best is None or r["dur"] < best["dur"]):
                    best = r
        else:
            for r in ranges:
                if r["ts"] <= k["ts"] < r["ts"] + r["dur"] and (best is None or r["dur"] < best["dur"]):
                    best = r
        if best is None:
            outside.append(k)
        else:
            parts.setdefault(best["name"], []).append(k)
    if outside:
        parts["outside-modules"] = outside
    return parts, outside


def _bucket(part: str) -> str:
    best = ""
    for key in PART_LEVERS:
        if part.startswith(key) and len(key) > len(best):
            best = key
    return best or part


def summarize_trace(path: Path, top: int = 3) -> dict:
    events = load_events(path)
    kernels = _kernels(events)
    if not kernels:
        raise TraceError(f"{path}: trace has no kernel events (CUDA capture only)")
    parts, _ = attribute(kernels, _ranges(events), _ac2g_launchers(events))
    total_us = sum(k["dur"] for k in kernels)
    kclasses: Dict[str, float] = {}
    for k in kernels:
        cls = classify_kernel(k["name"])
        kclasses[cls] = kclasses.get(cls, 0.0) + k["dur"] / US_PER_MS
    spans = [(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in events if "ts" in e]
    span_us = (max(end for _, end in spans) - min(start for start, _ in spans)) if spans else 0.0
    rows = []
    for name, ks in parts.items():
        us = sum(k["dur"] for k in ks)
        counts: Dict[str, List[float]] = {}
        for k in ks:
            counts.setdefault(k["name"], [0, 0.0])
            counts[k["name"]][0] += 1
            counts[k["name"]][1] += k["dur"]
        hot = sorted(((n, c, t) for n, (c, t) in counts.items()), key=lambda x: -x[2])[:top]
        key = _bucket(name)
        lever, note = PART_LEVERS.get(key, ("", ""))
        rows.append({
            "part": name, "bucket": key, "kernel_ms": us / US_PER_MS,
            "share": us / total_us if total_us else 0.0, "kernels": len(ks),
            "top_kernels": [{"name": n, "count": c, "ms": t / US_PER_MS} for n, c, t in hot],
            "lever": lever, "note": note,
        })
    rows.sort(key=lambda r: -r["kernel_ms"])
    return {
        "trace": str(path), "span_ms": span_us / US_PER_MS,
        "kernel_total_ms": total_us / US_PER_MS,
        "gpu_busy_frac_of_span": (total_us / span_us) if span_us else 0.0,
        "kernel_classes_ms": dict(sorted(kclasses.items(), key=lambda x: -x[1])),
        "parts": rows,
    }


def merge(summaries: Sequence[dict]) -> dict:
    if not summaries:
        raise TraceError("nothing to merge")
    total = sum(s["kernel_total_ms"] for s in summaries) or 1.0
    acc: Dict[str, dict] = {}
    for s in summaries:
        for r in s["parts"]:
            cur = acc.setdefault(r["part"], {
                "part": r["part"], "bucket": r["bucket"], "kernel_ms": 0.0,
                "kernels": 0, "hot": {}, "lever": r["lever"], "note": r["note"],
            })
            cur["kernel_ms"] += r["kernel_ms"]
            cur["kernels"] += r["kernels"]
            for k in r["top_kernels"]:
                h = cur["hot"].setdefault(k["name"], [0, 0.0])
                h[0] += k["count"]
                h[1] += k["ms"]
    rows = []
    for cur in acc.values():
        cur["share"] = cur["kernel_ms"] / total
        cur["top_kernels"] = [{"name": n, "count": c, "ms": t}
                              for n, (c, t) in sorted(cur["hot"].items(), key=lambda x: -x[1][1])[:3]]
        del cur["hot"]
        rows.append(cur)
    rows.sort(key=lambda r: -r["kernel_ms"])
    return {
        "traces": [s["trace"] for s in summaries],
        "span_ms": sum(s["span_ms"] for s in summaries),
        "kernel_total_ms": sum(s["kernel_total_ms"] for s in summaries),
        "gpu_busy_frac_of_span": (sum(s["kernel_total_ms"] for s in summaries)
                                  / (sum(s["span_ms"] for s in summaries) or 1.0)),
        "parts": rows,
    }


def render(summary: dict) -> str:
    lines = [
        f"traces={len(summary.get('traces', [summary.get('trace')]))} span={summary['span_ms']:.1f} ms "
        f"gpu_busy={summary['gpu_busy_frac_of_span']:.3f}",
        f"{'part':28s} {'ms':>10s} {'share':>7s} {'n':>6s}  lever",
    ]
    for r in summary["parts"]:
        lines.append(f"{r['part']:28s} {r['kernel_ms']:10.1f} {r['share']*100:6.1f}% {r['kernels']:6d}  {r['lever']}")
        for k in r["top_kernels"]:
            lines.append(f"    {k['name'][:56]:56s} {k['ms']:8.1f} ms x{k['count']}")
    return "\n".join(lines)


def collect(paths: Sequence[Path]) -> List[Path]:
    traces: List[Path] = []
    for p in paths:
        if p.is_dir():
            traces.extend(sorted(p.rglob("trace_step*.json")))
        elif p.suffix == ".json":
            traces.append(p)
        else:
            raise TraceError(f"{p}: expected a trace dir or .json")
    if not traces:
        raise TraceError("no trace_step*.json found")
    return traces


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path, help="trace_step*.json files or a profile dir")
    ap.add_argument("--out", type=Path, default=None, help="write the merged JSON summary here")
    ap.add_argument("--top", type=int, default=3, help="kernel rows per part (default 3)")
    args = ap.parse_args(argv)
    summaries = [summarize_trace(t, top=args.top) for t in collect(args.paths)]
    summary = summaries[0] if len(summaries) == 1 else merge(summaries)
    print(render(summary))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
