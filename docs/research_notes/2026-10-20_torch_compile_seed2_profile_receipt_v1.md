# Receipt: torch.compile seed 2, compiled profile, and 4090 concurrency (2026-10-20)

Task: `2026-10-20_task_torch_compile_seed2_and_profile_v1.md`. GPU 0 only, scratch-only trainer/data/checkpoints under `T:\z-scratch\t64q1\torch_upgrade_20261020\`, torch 2.14.1 + triton-windows 3.8.0, no spend or cloud. The whole-model compile parity gate passes; the concurrent-job test found no useful aggregate speedup under native Windows WDDM.

## Part 1 — 200M-token parity, second seed

Ran the existing W5P X0 / L255 recipe to 200,015,872 tokens (1,526 steps), seed 1997, eager and `--compile model`. Same argv, venv and scratch as seed 1996; only train seed changed. `val-seed 1996` rescore used the same fixed evaluation sets. Checkpoints were hashed with `zhash`:

| seed 1997 arm | final checkpoint SHA-256 | curve max gap vs own eager | val general / simplewiki / facts |
|---|---|---:|---|
| eager | `bb489d0443025ad43244923e9207c421214fb8300e3cecdad62715683592e034` | — | 3.4344 / 3.2047 / 0.7481 |
| compile | `a994711f6a7c2e0e6e32614b30ddfc19dabc0ca1f80514a1aea65690a827eecc` | 0.0251 | 3.4306 / 3.2068 / 0.7472 |
| absolute val delta | — | — | 0.0038 / 0.0021 / 0.0009 |

The ten checkpoints are below. `E` is eager seed-pair noise, `G96`/`G97` are compile-vs-eager gaps within each seed.

| step | E(s) | G1996(s) | G1997(s) |
|---:|---:|---:|---:|
| 150 | 0.1809 | 0.0588 | 0.0137 |
| 300 | 0.2047 | 0.0316 | 0.0251 |
| 450 | 0.2973 | 0.0003 | 0.0014 |
| 600 | 0.2891 | 0.0066 | 0.0021 |
| 750 | 0.2709 | 0.0066 | 0.0070 |
| 900 | 0.1129 | 0.0039 | 0.0097 |
| 1050 | 0.3028 | 0.0033 | 0.0074 |
| 1200 | 0.2074 | 0.0035 | 0.0015 |
| 1350 | 0.2357 | 0.0045 | 0.0116 |
| 1500 | 0.3978 | 0.0077 | 0.0026 |

`max(G-E)` is -0.1090 for seed 1996 and -0.1032 for seed 1997; later-seven mean G is 0.00516 and 0.00599 respectively. Seed-1996 rescore was eager 3.4326 / 3.1992 / 0.7515 and compile 3.4331 / 3.1986 / 0.7511 (absolute deltas 0.0005 / 0.0006 / 0.0004). Thus the pre-registered curve verdict is **NOISE-EXPLAINED** for both seeds, including the legacy plain max G1996=0.0588 transient at step 150; both seeds pass the fixed-val gate. **Part 1 verdict: PASS.**

Mean steady throughput over steps 250–1200 for the 200M runs: seed-1996 eager 173,605 tok/s and compile 270,546 tok/s; seed-1997 eager 177,590 and compile 272,586 tok/s. Peak allocated was 8.81 GB eager and 7.64 GB compiled. Ratio by seed: 1.56x and 1.53x.

## Part 2 — compiled profile and speed probes

The comparable 100-step baseline from the prior receipt is eager 170,142 tok/s (loss@100 5.7457, peak 8.81 GB) and compiled 264,294 tok/s (loss@100 5.7443, peak 7.12 GB, first step 31.9 s, five recompiles). The compiled profiler run captures one optimizer step after warmup, eight micro-batches, before QAT. The profiler-instrumented run is not a throughput baseline: its wall is 3,159.8 ms, summed CUDA kernel time 1,549.6 ms, and derived launch/host gap 1,610.2 ms (51.0% of wall). Profiler hooks materially slow the step; use the profile to rank slices, not as native wall-time attribution.

Top self-CUDA entries (ms, calls):

| kernel/op (abbreviated) | ms | calls |
|---|---:|---:|
| CompiledFxGraph | 139.922 | 96 |
| CompiledFxGraph | 82.960 | 96 |
| Ampere bf16 GEMM | 76.307 | 544 |
| CUTLASS bf16 GEMM + ReLU | 75.871 | 296 |
| CompiledFxGraph | 67.525 | 72 |
| `mm [16384x512,512x1024]` | 63.759 | 288 |
| Ampere bf16 GEMM 128x64 | 60.320 | 200 |
| `mm [16384x1024,1024x512]` | 57.610 | 288 |
| Ampere bf16 GEMM | 47.480 | 352 |
| `mm [16384x512,512x512]` | 44.753 | 420 |
| `mm [1024x16384,16384x512]` | 40.657 | 192 |
| CompiledFxGraph | 38.152 | 72 |
| efficient-attention backward | 37.195 | 96 |
| CUTLASS FMHA backward (same attention work) | 37.195 | 96 |
| CompiledFxGraph | 29.575 | 24 |
| vectorized elementwise-add kernel | 28.781 | 1,150 |
| `mm [512x16384,16384x512]` | 20.198 | 208 |
| `mm [512x16384,16384x1024]` | 20.034 | 96 |
| Ampere bf16 GEMM | 19.513 | 208 |

Profile totals: GEMM operators 297.44 ms; selected elementwise/copy ops 86.67 ms. Largest remaining identifiable slices after GEMM are attention backward (37.20 ms), vectorized elementwise adds (28.78 ms), and copy/add/copy-back traffic (about 21.7 ms). `aten::item` / `_local_scalar_dense` recorded 14 scalar materializations totaling about 51 ms (paired rows describe the same synchronizations); 74 `cudaStreamSynchronize` API events total 76.5 microseconds. The trace had 4,554 `cudaLaunchKernel` and 3,384 `cuLaunchKernel` CPU calls. GPU kernel time was 49.0% of profiled wall. Do not interpret the trace's 1.61 s gap as the unprofiled launch gap.

Analytic FLOPs/token for this L255 W5P X0 recipe (`d=512`, `H=1024`, vocab 8192, three physical layers, four loops, 8 query heads / 2 KV heads, sequence 256): let `P=3`, `L=4`, `S=256`, `d_kv=128`. Forward MAC/token is `P*L*(2*d*d + 3*d*H) + P*(2*d*d_kv) + d*V + 2*d*(2*4*64) + P*L*2*8*64*(S+1)/2 = 31,856,640`. This includes one shared K/V projection per physical layer, tied vocab head, two-order/four-head Engram-v2 K/V projections, and causal attention score/value products. Training dense-matmul work is approximately three forward passes, or 191,139,840 FLOP/token (191.14 MFLOP/token), excluding normalization/elementwise, lookup/hash, QAT and optimizer work. Against 165 TFLOP/s dense bf16, eager 170,142 tok/s is 32.52 TFLOP/s / **19.7% MFU**; compiled 264,294 is 50.52 TFLOP/s / **30.6% MFU**. These are analytic estimates, not measured tensor-core utilization.

| compiled probe | steady tok/s, steps 20–80 | loss@100 | peak GB | first-step s | graph-break / recompile markers | result |
|---|---:|---:|---:|---:|---:|---|
| baseline `--compile model` (seed 1996) | 264,294 | 5.7443 | 7.12 | 31.9 | 2 / 5 | reference |
| `--defer-stats` | 291,271 | 5.7568 | 7.62 | 5.77 | 2 / 8 | +10.2% vs this run's baseline; loss delta +0.0125 |
| `max-autotune-no-cudagraphs` | 291,271 | 5.7217 | 7.12 | 235.88 | 2 / 5 | startup dominated; no evidence of useful gain |
| `reduce-overhead` | — | — | — | — | — | failed before loss@100: CUDA-graph gradient buffer was overwritten by the next accumulation run |
| `fullgraph=True` | — | — | — | — | throws on graph break | failed at Engram telemetry `.cpu().tolist()`; no loss@100 |
| `dynamic=False` | 271,183 | 5.7190 | 7.64 | 5.47 | 2 / 5 | +2.6%; loss delta -0.0253 |
| micro-batch 128 x accum 4 | 291,271 | 5.4601 | 12.36 | 32.41 | 2 / 5 | +10.2%; order/rounding changed |
| micro-batch 32 x accum 16 | 224,695 | 5.5297 | 4.49 | 31.55 | 2 / 5 | -15.0%; lower memory only |

Rate values in this table use the task's step-20-to-step-80 timestamp delta, which is noisy at this short duration; the repeated 291,271 values are timestamp resolution, not a claim of identical steady performance. The one-step profiler also emits compile wrapper rows; do not interpret `CompiledFxGraph` entries as individual CUDA kernels.

From this profile, next test (ranked): (1) remove Engram telemetry scalar materialization from the compiled forward; it is the confirmed graph break and 14 scalar sync sites, and `--defer-stats` is already a positive speed-only result; (2) after telemetry is deferred, isolate stable fullgraph regions and remeasure without profiler hooks, since `fullgraph=True` currently stops exactly at telemetry; (3) evaluate residual/copy fusion or bf16 residual storage only after a clean uninstrumented profile confirms these memory operations remain material, because compiled graph fusion already reduces their share. Do not prioritize CUDA graphs until stable gradient buffers across accumulation are implemented.

## Part 3 — concurrent jobs on one RTX 4090 (native Windows WDDM)

Each group started together from one `Start-Process` loop, all jobs BelowNormal and at most four CPU threads each (N=3 used two each). Rates are computed on the common overlap from step 20 through step 80. GPU samples were collected about every 2.1 s. The N=1 reference runs used the same session and command as the concurrent groups.

| group | per-process tok/s | aggregate tok/s | S vs same-mode N=1 | readout | per-process peak GB | total GPU memory peak / 24,564 MiB | mean util / max | mean / max power W |
|---|---:|---:|---:|---|---|---:|---:|---:|
| N=1 eager | 174,763 | 174,763 | 1.000 | reference | 8.81 | 9,842 MiB | 66.0% / 93% | 190.2 / 257.5 |
| N=1 compile | 291,271 | 291,271 | 1.000 | reference | 7.64 | 8,576 MiB | 48.4% / 92% | 157.9 / 270.8 |
| N=2 eager | 93,623; 92,495 | 186,118 | **1.065** | **NEUTRAL** | 8.81 each | 19,684 MiB | 80.8% / 99% | 222.1 / 265.6 |
| N=2 compile | 151,237 each | 302,474 | **1.039** | **NEUTRAL** | 7.64 each | 16,476 MiB | 65.8% / 98% | 199.8 / 279.6 |
| N=3 compile | 100,825; 102,134; 100,825 | 303,783 | **1.043** | **NEUTRAL** | 7.61–7.64 | 24,080 MiB | 76.0% / 98% | 217.7 / 279.7 |

N=2 per-process throughput is about 0.52–0.53 of N=1 (near pure time slicing); N=3 is about 0.35 (near one third). No run hit OOM. N=3 compile peaked at 24,080/24,564 MiB, leaving only 484 MiB; N=3 eager was therefore skipped because compiled N=3 did not leave safe headroom. These findings apply only to this native Windows WDDM configuration; they do not imply anything about Linux or MPS.

## Provenance and decision

Run/checkpoint logs and profiler artifacts are under `T:\z-scratch\t64q1\torch_upgrade_20261020\logs`, `runs`, and `profiles\compiled`; the scratch copy of the trainer alone received compile-mode/fullgraph/dynamic flags. Seed-2 run names were `eager1997` and `compile1997`; Part 3 run names are listed in the table. The Part 3 telemetry files are `logs\gpu_samples_{ref_eager_n1,ref_compile_n1,n2_eager,n2_compile,n3_compile}.csv`. GPU 0 was gated before each group; no queue job overlapped. Lane-0 release marker was written after the final group.

No speed-only probe or concurrency result is promoted as a recipe change by this task. Whole-model `torch.compile` passes the two-seed 200M parity gate and remains adopted for new comparison waves under the existing program decision; queue integration remains separate work.
