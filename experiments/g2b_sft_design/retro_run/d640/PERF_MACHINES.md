# D640 training speed: machines, Runpod, and the part-split profiler

Bead t-train.28. Live run = WRX80 GPU2 RTX 4090, compiled, 131,072 tok/step at ~1,593 steps/h.

## Capture and rank (works on any CUDA box, non-live GPU ok)

```
zsh launch.sh   # then, in the trainer args: --torch-profile-dir DIR --torch-profile-step 20 --torch-profile-steps 1
python -m experiments.t64_quality.profile_parts DIR --out DIR/parts.json
```

- `--torch-profile-step` is now an offset from this process's first step (`profile_steps()`), so a
  resumed run still writes `trace_step<N>.json`; before the fix the window was absolute and never
  fired on any resume (live run had restarted many times).
- `step_profiler.py` wraps embedding/engram/final_norm/block/attn/ffn/experts/optimizer in `MOD/*`
  ranges. `profile_parts.py` attributes each GPU kernel to the innermost enclosing range (nested hooks
  cannot double-count), puts unhooked kernels in `outside-modules` (QAT-in-linear, dispatch, copies),
  and prints parts ranked by kernel ms with the top kernels and the matching lever per part.

## Machine table (D640, 131,072 tok/step, QAT q15 + Engram v2 + MoE)

| Machine / Runpod SKU | tok/s | h per 1B tok | $ per 1B tok | avail | what it takes |
|---|---:|---:|---:|---|---|
| WRX80 RTX 4090 (live) | 58,200 MEASURED | 4.8 | local | held | current run |
| W680 RTX 3090 (local) | ~48,700 ESTIMATE | 5.7 | local (W680 lease) | free, 24 GB | `supervisor lease acquire w680/gpu/0`; short slices only, 22.9 GiB fits |
| Mac Pro M2 Ultra (MPS eager) | 4,593 MEASURED | 60.5 | local | free | `bench_toks.sh`; Inductor Metal codegen fails, so eager only |
| 2x RTX 3090 in one box | ~1.6x PCIe / ~1.9x NVLink ESTIMATE | 3.6 / 3.0 | local | owner buy | DP over 2 ranks, one box |
| Runpod RTX 3090 community | ~48,700 ESTIMATE | 5.7 | $1.25 | common | pod on 24 GB, needs `--perf-coalesce` off (22.9 GiB) |
| Runpod RTX 3090 secure | ~48,700 ESTIMATE | 5.7 | $2.85 | common | same |
| Runpod RTX 4090 community | 58,200 MEASURED-equivalent | 4.8 | $1.62 | intermittent | pod on 24 GB |
| Runpod RTX 4090 secure | 58,200 | 4.8 | $4.25 | good | pod on 24 GB |
| Runpod RTX 5090 community | ~93,000 ESTIMATE | 3.0 | $2.06 | intermittent | 32 GB; cheapest cloud throughput |
| Runpod RTX 5090 secure | ~93,000 ESTIMATE | 3.0 | $3.55 | good | 32 GB |
| Runpod H100 PCIe community | ~105,000 ESTIMATE | 2.7 | $5.26 | common | CPU-side dispatch caps gains |
| Runpod A100 40GB community | ~80,000 ESTIMATE | 3.5 | $3.47 | common | older BW, no fp8 |

Rates checked 2026-11-16 on runpod.io pricing / gpueconomy (4090 $0.34 community, $0.89 secure; 3090
$0.22 / $0.50; 5090 $0.69 / $1.19; H100 PCIe $1.99 / $2.89; A100 40GB $1.00). Estimates scale the
measured 4090 number by HBM bandwidth (D640 is memory-bound: Engram table traffic dominates), capped
by the CPU-side dispatch limit seen in `docs/research_notes/kernel_opt_20261023/RESULTS.md`.

## Verdict

- Cloud does not make a single stream faster than the free local 4090: Runpod 4090 = same tok/s at
  $1.62-4.25 per 1B tokens. A 5090 pod is the only cloud SKU that buys real throughput (~1.6x at
  $2.06/1B community) and its 32 GB room also fits `--perf-coalesce=2`.
- Data parallel across hosts is slower than one GPU unless Engram gradients are excluded: the Engram
  tables are 96% of the parameters and their gradients are dense all-reduce traffic. In one box the
  owner's dual-3090 estimate stands: 1.9x NVLink, 1.6x PCIe.
- Next resume, safe: nothing new is required (pinned-prefetch, fused-ce chunked, moe-fast compact,
  engram-vector-hash, defer-stats, s2-no-sync are already in `run_d640.sh`). Low-risk adds that keep
  the loss bitwise identical: `--perf-q15-cache` (CPU-verified, +0.5 GB) and
  `--perf-route-fullgraph --compile-fullgraph` (removes the Q15 `int()` graph break on logged
  microbatches). Both need the perf2 trainer and a GPU A/B before adopting.
