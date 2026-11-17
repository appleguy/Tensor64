# D640 trainer speed and RunPod cost decision — 2026-11-17

## Decision in one line
Keep the live recipe on WRX80 GPU2/RTX 3090 at 270 W; prioritize a checkpoint-fenced B32xGA16 coalescing A/B and compile recompile-limit 32, do not combine dissimilar GPUs in a synchronous step; use RunPod secure 4090 only for burst runs after measured end-to-end D640 rate; do not purchase/launch on spot until availability and interruption/resume are verified.

## Ranked trainer backlog (speedups are expected hypotheses unless explicitly marked measured)
Reference: D640 on WRX80 RTX 3090, current owner-selected 270 W, 51,391.6 tokens/s (measured 605 s hold); 350 W control ~54,312 tokens/s. D640 performance lane’s 100-step profiler is not steady-state. No new GPU jobs were allowed for this research.

| Rank | Candidate / implementation state | Expected step/token speed | Effort & risk | Evidence / decision |
|---|---|---:|---|---|
| 1 | Coalesce B16×GA32 → B32×GA16 (`--perf-coalesce 2`); implemented opt-in, sampler/RNG draws preserved | +8–30% (hypothesis, not measured on GPU) | Medium; checkpoint-fenced test for OOM, MoE balance and loss | GPU2 has ~3.4 GiB nominal headroom, so must gate. CPU Q15 MoE 4-step numerical test passes BF16-scale tolerance; loss max abs diff .000314, parameter max abs diff .002394, not bitwise. |
| 2 | Raise Dynamo recompile cap 8→32 (`--perf-recompile-limit 32`) | 0–12% hypothesis | Low-medium; longer cold compile / VRAM | Existing profile warns at cap 8 on router guards; steady rate effect unmeasured. Recompile behavior and first-run compile cost must be checked. |
| 3 | CUDA-graph/reduce-overhead capture after static, fullgraph-safe MoE/router | +5–25% hypothesis | High; custom QAT/MoE capture, buffers and VRAM | Profiler shows 116,779 short launches/step, but no measured steady GPU speedup and graph-break audit unresolved. |
| 4 | Fuse/cache Q15 scale-round + router auxiliary reductions | +3–15% hypothesis | High; exact backward/QAT semantics and stale-cache risk | Needs model-specific proof; profile attributes 244 ms to round-containing kernels but not uniquely to QAT. |
| 5 | Checkpoint async overlap | +1–3% end-to-end upper hypothesis | Medium-high; crash-safe serialization/backpressure | Two observed ~11.17 GB saves took ~25–27 s (~2.2% in 20 min); no async implementation. |
| 6 | Batch-level CUDA pipeline/pinned-slot reuse | 0–5% hypothesis | Medium | Existing pinned-prefetch, deferred stats/telemetry, compact MoE, chunked CE and fused AdamW are already enabled; profile says AdamW 31.9 ms, not a likely top lever. |
| Defer | FP8 / Muon / custom MoE dispatch / sequence packing / more dataloader workers | Not responsibly quantified for this architecture | High compatibility/quality or model-semantic risk | External benchmarks show hardware/workload-dependent gains, not D640 matched loss-equality. Do not stack on top of existing optimized path before the two highest-ranked A/Bs. |

## Measured evidence and benchmark limits
- **D640:** 3090 at 270 W measured 51,391.6 tokens/s / 269.1 W; 350 W clean interior 54,312.3 tokens/s. 270 W is owner-selected for throughput bias despite maximum board tokens/J at 220 W. This is direct real-run measurement, not an optimizer flag comparison.
- **D640 profile:** cold/profiled step 20 ~39.8 s is invalid as steady-state; compiler interval ~21.9 s, with recompiles at limit 8. 100% SM observed in ten one-second samples. Profile counts are diagnostic, not steady throughput.
- **Small-model external primary benchmark:** LLMQ reports Qwen2.5 1.5B, per-GPU RTX4090 14k BF16/20k FP8 tok/s; 4×4090 52k BF16/71k FP8; FP8 gains 42–46% at single GPU and 36% at 4 GPUs in their setup. These are not D640 measurements, and the 4-GPU benchmark is not RunPod-specific. [Paper](https://openreview.net/pdf?id=nEev1u9Kzm), [benchmark code/results](https://github.com/IST-DASLab/llmq).

## Fleet recommendation
- **WRX80 RTX3090 (GPU2 only for this research):** use as current throughput baseline and keep 270 W per owner selection. The profiler says data I/O is not limiting (~13 kB/s; zero I/O delay), while process consumed ~1 CPU core; existing pinned prefetch is on.
- **WRX80 RTX4090 GPUs 0/1:** owner-reserved, do not touch. For future work, test a single 4090 against 3090 as an independent job; do not infer its D640 speed from theoretical tensor rates.
- **W680 RTX3090 + RTX3070:** use GPUs as independent experiment/validation workers if CPU, thermals and memory permit. Avoid heterogeneous synchronous DDP: slower 3070, PCIe all-reduce and only 8GB VRAM become straggler/replication constraints; no matched D640 dual-card measurements found. A sequential 3090 baseline or multiple independent runs is better evidence/cost.
- **M5:** use for data preparation, tokenizer checks, CPU-side evaluation and smoke/debug; not as a CUDA training participant. PyTorch MPS support is a distinct backend and does not make CUDA trainer kernels or custom MoE Triton paths portable.
- **“E-core dataloader”:** WRX80 CPU is AMD Threadripper Pro, not a hybrid Intel P/E-core CPU. Pinning a loader to Apple M5 efficiency cores would be a separate preprocessing service, not a useful assumption for an already-saturated WRX80 training job.

## RunPod owner table (price snapshot 2026-11-17)
RunPod lists on-demand GPU-hour prices; Community and Secure tiers differ, availability is region-dependent. No live SKU availability/quote, RunPod benchmark, spot rate, or spot status verified. Current pricing page says RTX5090 Secure $1.39/h; product page Community $0.69/h. H100 PCIe Secure $2.89/Community $1.99; H200 $5.29/$3.59; B200 $7.99/$5.98; RTX4090 $0.89/$0.34. Treat Community capacity/security/SKU availability as conditional. [RunPod current pricing page](https://www.runpod.io/pricing) (updated Nov 12); [4090](https://www.runpod.io/gpu-models/rtx-4090), [5090](https://www.runpod.io/gpu-models/rtx-5090), [H100](https://www.runpod.io/gpu-models/h100), [H200](https://www.runpod.io/gpu-models/h200), [B200](https://www.runpod.io/gpu-models/b200).

At measured D640 baseline 51,391.6 tokens/s, one billion tokens takes 5.403 h. The following is a **flat-throughput sensitivity only**, not claim that each GPU runs D640 at the same speed; actual cost/token requires a matched D640 benchmark per GPU. Cloud is billed per GPU-hour, and setup, storage, transfer, retries and interruption costs are excluded.

| RunPod GPU | On-demand Secure / Community $/GPU-h | $/1B tokens at flat 51.4k tok/s (Secure / Community) | Owner action |
|---|---:|---:|---|
| RTX4090 24GB | $0.89 / $0.34 | $4.81 / $1.84 | Preferred first cloud pilot after checkpoint/restore smoke; lowest listed Secure cost; validate 24GB headroom. |
| RTX5090 32GB | $1.39 / $0.69 | $7.51 / $3.73 | Consider if measured D640 speed exceeds 4090 by >1.56× (Secure price ratio); no matched D640 result. |
| H100 PCIe 80GB | $2.89 / $1.99 | $15.62 / $10.75 | Buy for capacity/large batch only if matched throughput ≥3.25× 4090 to win cost/token at Secure rate. |
| H200 141GB | $5.29 / $3.59 | $28.59 / $19.40 | Only if memory/concurrency unlocks a measured ≥5.94× speed advantage at Secure rate. |
| B200 180GB | $7.99 / $5.98 | $43.18 / $32.31 | Defer: capacity seems excessive for ~100M active; require ≥8.98× speed advantage to beat 4090 Secure cost/token. |

For reference, LLMQ’s *four* RTX4090 1.5B benchmark (52k BF16 / 71k FP8 tokens/s aggregate) translates at four Secure 4090s ($3.56/h) to $19.02 / $13.94 per 1B tokens, respectively. This is a small-model research benchmark, not D640 and not an actual RunPod run. Spot: do not budget it; RunPod’s public docs conflict between spot availability claims and API migration docs, and no exact rate/stock was verified. Use on-demand price decision until owner accepts interruption risk and a live quote is checked.

## Owner decision table
| Decision | Recommendation | Gate / evidence missing |
|---|---|---|
| Immediate local training | Keep GPU2/3090 at 270 W; preserve GPU0/1 restrictions | Continue owner’s checkpoint-fenced A/B only; no restart authorized by this research. |
| First speed experiment | Coalescing ×2 versus ×1, then recompile cap 32 vs 8 | Same checkpoint/data/seed; steady-state throughput and loss/gradient acceptance; VRAM peak and exact training-token parity. |
| Cloud experiment | One Secure 4090, capped short pilot with checkpoint restore and rate telemetry | Owner cost selector, confirmed region/stock/quote, checkpoint upload/storage costs. |
| 5090/H100/H200/B200 | Defer until measured matched D640 rate changes cost/token or required model fit | No D640-specific public rate; only price and unlike small-model benchmarks. |
| Fleet pooling | Parallel independent jobs, not mixed-card synchronous DDP | Need per-GPU D640 rates and a separate measured communication/straggler study. |

## Open finalization gate
The required FINAL Extra High ChatGPT Web round through PaperclipWeb/Remote Desktop Commander was not run: no Remote Desktop Commander or PaperclipWeb tool is exposed in this session, and the project is frozen/read-only under host policy. Do not describe this synthesis as final-web-reviewed or mark the goal complete. Resume when the designated Web execution tool is available; then fold its reply and queue the t64-train-perf integration.
