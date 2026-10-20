# Training performance program v1 (T64 Lead, standing; opened 2026-10-20 ~13:05 PDT)

Owner ask (verbatim, 2026-10-20 ~13:0x, mid-turn): "Great, please make sure to continue working on optimizations. This is a significant win to just be calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running part of your responsibility."

This is a standing responsibility of the T64 Lead, not a task that completes. This file is the live backlog and status table (overwrite in place; every adopted or rejected lever also gets one `ULTRA_DECISION_LEDGER.md` entry). Goal text: `/Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt`. Cursor owner-asks table points here.

## 1. What we are optimizing (two different quantities)
- **Step throughput** (tokens/s at a fixed recipe): compile and kernel work. Measured, parity-gated, safe to bank.
- **Time-to-quality** (tokens or GPU-hours to reach a target bits/byte): optimizer, schedule, data order, architecture efficiency. Bigger upside in the literature, but it changes the recipe, so every lever needs its own paired arms. Tracked separately (section 5).
Rule: report both; never call a step-throughput gain a quality gain.

## 2. Workloads and current numbers (WRX80, RTX 4090 unless noted)
| workload | params | eager tok/s | compiled tok/s | source |
|---|---|---|---|---|
| L255-recipe dense/looped arm (T08 etc.; W5P X0) | 112 M | 170-175 k | 264-276 k (1.55-1.59x, torch 2.14.1 + triton-windows) | receipts a523948, 93be926 |
| MoE arms (W5E X3 8x512, X4 32x512) | ~114-150 M | 80-102 k (queue logs 10-20 12:5x) | not measured (dynamic routing not exercised) | queue progress.jsonl |
| 817 M arm (X2) | 817 M | not recorded here | not measured | plan note |
| eval scoring (bpb_rescore, MC600, G1 diag) | n/a | 6.5 min/arm (G1 diag) | n/a | cursor 11:03 |
Approximate hardware position (ESTIMATE, to be pinned by the profile task; analytic FLOPs/token taken from the tokenizer geometry entry, head = 12.7 % of step FLOPs => ~0.2 GFLOP/token): eager ~35 TFLOP/s ~ 21 % of the 4090's ~165 TFLOP/s dense bf16 peak; compiled ~55 TFLOP/s ~ 33 %. Big GEMM shapes already run at ~128 TFLOP/s (profile receipt), so GEMM-only speed would be ~3.7x eager; compiled is ~43 % of that. Realistic remaining headroom: 1.2-1.4x, not 2x. Per O-056, every long job logs measured throughput against this ceiling.

## 3. Measurement protocol (one protocol for every lever)
1. Idle 4090 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, GPU 0 or 1; never the 3090, never while a queue job runs on that card); <= 8 CPU threads BelowNormal; no spend.
2. Speed: 100-step run of the L255 recipe argv (profile receipt), steady tok/s over steps 20-80, peak GB, first-step seconds, recompile and graph-break counts. Confirm any candidate at 200M tokens.
3. Parity, strictest applicable gate: bitwise (loss, val, grad_norm identical) => adopt as default. Not bitwise => fixed-val NLL deltas inside the seed floors (general 0.0057 nats/token, simplewiki/facts 0.02) AND the train-loss curve gap at the 10 checkpoints <= the eager seed-pair gap at the same step (pre-registered 2026-10-20 12:5x, replaces the flat 0.05 limit which the 100-step seed pair (0.044 at step 100) already shows is tighter than eager noise).
4. Comparison arms never mix stacks: an experiment's arms all run eager or all run compiled. New waves may start compiled once the lever is adopted; a baseline that matters gets re-run on the same stack.
5. Profile before guessing: torch.profiler on one optimizer step, per-kernel table, GPU-busy %, GEMM share and TFLOP/s, host-sync count.

## 4. Lever backlog (ranked by expected gain x confidence / cost; update status in place)
| id | lever | evidence / expectation | parity risk | status |
|---|---|---|---|---|
| L1 | `torch.compile` whole model | measured 1.55x (100 step), 1.59x (200M); val NLL parity PASS; curve gate +0.0588 at step 150 vs flat 0.05 | non-bitwise | **PASS 14:3x** (ledger 'SEED-2 PARITY VERDICT'): 1.57x / 1.53x, peak 7.64 vs 8.81 GB; curve NOISE-EXPLAINED both seeds, val gate PASS both seeds. ADOPTED for NEW waves; queue integration (flag on main, 2.14.1 venv for queue rows, compile cost) OPEN |
| L2 | Engram telemetry off the host: keep stats as GPU tensors, read once per log step, so no `.tolist()` graph breaks | `--defer-stats` +7.1 % under compile, bitwise in eager (+2.3 %); 5 breaks remain | none if stats only | TODO after L3 |
| L3 | profile the COMPILED step (what is left: GEMM share, unfused elementwise, copies, host syncs) | unknown; decides L4-L8 order | none | in the seed-2 task, part 2 |
| L4 | compile mode variants: `max-autotune-no-cudagraphs`, `reduce-overhead` (CUDA graphs), `fullgraph=True`, `dynamic=False` | profile bounded launch gap at ~5 % eager; compile shifts it | non-bitwise | in the seed-2 task, part 2 (speed only) |
| L5 | bf16 residual stream / activations (residual is fp32 under autocast; eager profile: mul 17 %, copy_ 13 %, add_ 6.6 % of kernel time, all memory-bound) | compile fuses much of this already; remaining bandwidth share decides | real numerics change; needs a paired short run and QAT check | TODO after L3 |
| L6 | micro-batch x accum re-tune under compile (peak 7.1-7.6 GB of 24) | eager sweet spot 64x8; compile changes the memory/launch trade | order/rounding only | in the seed-2 task, part 2 |
| L7 | MoE dispatch: static-shape sync-free dispatch (7a, code task zd affb, CPU phase), then compile on MoE arms and grouped GEMM (7b). Read-only review found 6 boolean-mask indexings (nonzero host syncs, compile graph breaks), an (N*k,E) int64 one_hot and 4 `float()` stats syncs per forward; capacity padding (cf 1.5) makes the expert bmm 1.5x the real rows (recipe property, not touched) | MoE arms run at roughly half the dense rate (80-102 k vs 175 k eager) and these are the capacity program's arms | non-bitwise | TODO (own task once L3 lands) |
| L8 | fused/chunked cross-entropy over the head | head+CE ~4 % of kernel time at 8K, but head FLOPs 12.7 / 18.0 / 22.6 % at 8K / 12K / 16K | tiny | TODO; matters for the vocab decision |
| L9 | attention backend (Windows build runs `_efficient_attention_backward`, 2.6 % of time) | low | none | parked |
| L10 | Linux or WSL2 stack on WRX80 (flash-attn, mainline Triton, CUDA graphs) | only worth it if L3 shows attention or launch overhead matters; host change needs the WRX80 Lead | n/a | parked, ask WRX80 Lead only after L3 |
| L11 | clock/power: 4090s capped 2400 MHz / PL 350 (-5 % speed, -19 % J/token) | compile raises the GEMM share, recheck the curve with the WRX80 Lead's sweep data; lift only for deadline jobs | none | parked |
| L12 | FP8 tensor-core GEMMs (Ada) | availability on Windows doubtful; interacts with INT4 QAT numerics | high | research only |
| L13 | eval/scoring throughput (bpb_rescore, MC600, G1 diag) | cheap already (6.5 min/arm) | none | parked |
| L14 | CPU/data loader | GPU 95 % busy eager; re-check at 276 k tok/s | none | parked |
| L15 | packing several small jobs per GPU | GPU 95 % busy means a kernel was running, not that SMs were full; WDDM time-slices, MPS is Linux-only | none | RE-OPENED as a measurement under L17 (was: rejected) |
| L16 | cloud GPU class that actually speeds up our workload (owner 13:1x: willing to spend; asks if it is "meaningful acceleration or similar speed with more unused VRAM") | Luna fit survey `2026-10-20_luna_task_cloud_gpu_fit_survey_v2.md` (zd 35e9); our eager step is ~50 % bandwidth-bound and the model uses 7.6-8.8 of 24 GB, so bigger GPUs help only up to the occupancy/launch limit | none | RESEARCH RUNNING; paid probe needs a selector with a cap |
| L17 | parallel training on the local 4090s: several jobs per GPU, several models per process, 2-GPU data parallel (NCCL absent on Windows, gloo only, PXB, no P2P), spare VRAM, 3090 and 8 GB cards as extra lanes | Luna research `2026-10-20_luna_task_parallel_training_research_v1.md` (zd b550); then I measure on idle 4090s (L15 is re-opened as a measurement, not a rejection) | validity: seed noise, determinism, arm purity | RESEARCH RUNNING |

## 5. Time-to-quality levers (prior art; each needs recipe-parity arms and its own pre-registration)
Candidates from the public small-LM speedrun and recent-optimizer literature (UNVERIFIED here until the Luna survey reports; do not cite as fact): matrix-aware optimizers (Muon-class) instead of AdamW, ReLU^2 or other cheap activations, untied head and embed with logit soft-capping, value-embedding tricks, tuned warmup/cooldown and batch-size schedules, sequence-length warm-up (our arms train at SEQ 256 and the tokenizer study showed the scorer's 512 context is out of range), data ordering/quality filtering, and distillation from a larger teacher on the same tokenizer (owner: no own teacher training; teacher transfer is t64-codesign's). The survey (`2026-10-20_luna_task_training_efficiency_survey_v1.md`) has to return, per candidate: source, claimed gain, whether it was tested at <= 1 B parameters, interaction with INT4 QAT/looped weight sharing/Engram, and a cheapest-first test plan.

## 6. Cadence and ownership
- I read the status table at every restart and before ending a turn; bounded measurement and code work goes to Sonnet or Codex Luna through `zd send --auto bounded-code` (fleet rule until the Claude weekly reset) and research through `zd send --auto research-survey`.
- GPU slots: short exclusive slots on one 4090 through the queue pause/lane handoff (script pattern `tmp/t64-lead/r22/lane0_handoff.py`); the queue chain is not starved for more than ~1 h at a time.
- Every landed lever: one ledger entry (before/after tok/s, peak GB, parity verdict, commit) and the table pasted in chat. Rejected levers are kept with their numbers.
- t64-codesign owns the N64-side kernels (RSP/PI) and the model-architecture choice; this program owns host-side training and scoring speed and tells codesign when a faster stack changes what experiments are affordable.

## 7. Status log (append, newest first)
- 2026-10-20 14:3x L1 seed-2 verdict PASS (pre-registered rule; recomputed by the Lead from raw progress.jsonl): speed 1.566x / 1.529x (seed 1996 / 1997 median tok/s 173.6 k->271.9 k, 177.7 k->271.6 k), peak 8.81->7.64 GB; max_s(G-E) -0.109 / -0.103 (limit +0.02); val deltas within floors for both seeds. Caveat recorded: E(s) is a loose yardstick. Lane state: the WRX80 queue is EMPTY (W5E and wave33 done); GPU 0 = compile-profile worker (zd 5750, probes, one graph-capture error seen in the reduce-overhead probe), GPU 1 = MoE static-dispatch speed probe (zd 8f5d, 90 min cap, queue paused by script lane1_hold_t64lead until its release marker). Surveys landed: training-efficiency (rank 1 NorMuon/hybrid optimizer pilot, rank 2 data-order curriculum), parallel-training research, cloud fit v2: reviews pending.
- 2026-10-20 13:05 program opened. Facts carried in: eager profile (profile receipt 2026-10-20_mor_kernel_profile_receipt_v1.md: GPU 95 % busy, elementwise ~50 % of kernel time), compile receipts a523948 / 93be926, queue throughput of the MoE arms above.
- 2026-10-20 13:1x owner asked for Luna research on cloud GPU classes and parallel training on the 4090s ("happy to do cloud spend ... meaningfully accelerate this workload or ... similar speed with more unused VRAM"). Dispatched zd 35e9 (fit survey v2) and zd b550 (parallel research). Box facts measured: NCCL unavailable in Windows torch 2.14.1 (gloo only), P2P between 4090s False, all GPUs PCIe Gen4 x16 via PXB bridges. Spend willingness is not an authorization: a paid probe needs a selector with provider, GPU classes and a cap.
- 2026-10-20 13:0x dispatched zd 5750 (seed-2 parity + compiled-step profile + speed probes), zd 4391 (training-efficiency survey), zd affb (MoE static dispatch, CPU phase).
