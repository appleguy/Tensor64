# Runpod acceleration and cost study

Status: research only. No pod was created, no account signup and no spend; live data
came from the public rate card and an existing read-only account quote.
Prepared 2026-11-11; live pages accessed 2026-11-12. Runpod rate card is dated
**updated 2026-11-09**. This note supersedes the shorter
`2026-11-11_runpod_acceleration_assessment_v1.md` for the three-job cost analysis.

Evidence classes: **MEASURED** (our host/pod runs), **PUBLIC** (third-party benchmark,
URL in Sources), **PRIOR** (estimate, not measured on this workload), **LIVE**
(price/account read at access time).

Throughput basis (from the lane task): student trainer ≈ **50,000 tokens/s per 4090**;
KD teacher scoring ≈ **28–43 positions/s per GPU** (use 35.5 midpoint). Do not mix these
with the older 327.9k positions/s compiled/eval figure: that is a different metric and it
makes cloud look ~6x cheaper than the planning case used below.

## Verdict

- **A single run is not meaningfully accelerated by a 4090/5090 pod.** A Runpod 4090 is
  at parity with a local 4090. A 5090 is ~1.3x for ~2x the price. Only H100-class silicon
  gives a real single-run speedup (2.0–2.4x, PRIOR for the training path).
- **Runpod is worth it as parallel lanes, extra VRAM, or an eval offload — not as a faster
  4090.** A 10B-token pretrain split across four Secure 4090 pods finishes in ~14 h for
  ~$50 (versus ~56 h on one local 4090); a single, exact run still takes ~23–28 h on an
  H100 PCIe for ~$67–80.
- **Teacher scoring is the cost trap.** At 28–43 positions/s, a 400M-position pass is
  108–166 days on one GPU and ~$2.3–3.5k on Runpod at the same pipeline — more than the
  whole $91 account balance. It only becomes a ~$10–35 job if the scorer is re-batched
  (measured raw prefill 9,600–10,000 tok/s projection; top-32 extraction will cut it).
- **Small SFT sweeps do not belong on Runpod.** 8 × 2M tokens is ~5 min of compute; pod
  boot/stage/compile is 15–20 min, so cloud costs ~$0.3–1.9 and saves nothing over a free
  local lane.
- **Per-token, same-class cloud is never cheaper than local.** Secure 4090 is ~$4.94/B
  training tokens; A6000 is ~$4.49/B but 27% slower; H100 PCIe is ~$6.7–8.0/B. The account
  cap, Community reliability, data staging and cross-host numerics are the binding limits.

## 1. Live prices (USD, per GPU-hour, 2026-11-09 rate card)

All Pods are billed per second. Runpod currently publishes **on-demand** rates only;
savings plans are deprecated. Community is the cheap, lower-SLA pool; Secure is the
dedicated pool. Spot/interruptible still exists at the API level (`interruptible: true`)
but has no published rate card (see below).

| GPU | VRAM | Community $/h | Secure $/h |
|---|---:|---:|---:|
| RTX 4090 | 24 GB | 0.34 | 0.89 |
| RTX 5090 | 32 GB | 0.69 | 1.19 |
| RTX 6000 Ada | 48 GB | 0.74 | 0.99 |
| RTX A6000 | 48 GB | 0.33 | 0.59 |
| L40S | 48 GB | 0.79 | 1.09 |
| L40 | 48 GB | 0.69 | 0.82 |
| A40 | 48 GB | 0.35 | 0.59 |
| A100 80 GB (PCIe/SXM) | 80 GB | 1.19 / 1.39 | 1.79 |
| H100 PCIe | 80 GB | 1.99 | 2.89 |
| H100 SXM | 80 GB | 2.69 | 3.99 |
| H100 NVL | 94 GB | 2.59 | 3.19 |
| H200 | 141 GB | 3.59 | 5.29 |
| B200 | 180 GB | 5.98 | 7.99 |
| B300 | 288 GB | 6.94 | 8.99 |
| RTX Pro 6000 Blackwell | 96 GB | 1.69 | 2.49 |

**Spot vs on-demand.** The pricing page has no spot column and the docs list only
on-demand; the API still accepts `interruptible: true` and describes it as a lower-cost
Pod that can be stopped at any time. A third-party tracker (CloudMart, 2026-10-24) lists
Runpod spot at ~26% off H100 ($2.69 → $1.99) and ~36% off A100 ($1.79 → $1.14), but the
H100 figure equals the Community on-demand PCIe rate, so treat spot as **indicative, not
a published discount**. No spot rate is published for the 4090, L40S, H200 or B200 either;
if the ~26% H100 discount generalizes, spot would be roughly $0.66 (4090), $0.81 (L40S),
$3.91 (H200) and $5.91 (B200) per hour, but that is an assumption, not a quoted rate. At
these prices Community 4090 ($0.34/h) is cheaper than any spot estimate and is the better
cheap tier if it works.

**Storage (per GB-month).**

| Storage | Running Pod | Stopped Pod | Notes |
|---|---:|---:|---|
| Container disk | $0.10 | not charged | erased when Pod stops |
| Volume disk | $0.10 | $0.20 | persistent |
| Network volume (<1 TB) | $0.07 | $0.07 | portable between Pods |
| Network volume (>1 TB) | $0.05 | $0.05 | |
| Network volume (high-perf) | $0.14 | $0.14 | |

**Egress/ingress:** Runpod docs state **no fees for data ingress or egress** on Pods.
So the cost of moving a 20–50 GB dataset is time, not dollars.

**Account (LIVE, 2026-11-11 quote):** historical spend $8.665639, remaining
**$91.334361**; default spend limit $80/h. A 10B-token Secure-4090 wave (~$50) is
fundable; the same-pipeline 400M teacher pass (~$2.3–3.5k) is not.

## 2. Expected speed-up per GPU type, relative to one 4090

### (a) 100M-class student pretraining/SFT

| GPU | Speed-up vs 4090 | Class | Basis |
|---|---:|---|---|
| RTX 4090 | 1.00 | MEASURED | 50k tok/s baseline; pod parity 1.04x on compiled probe |
| RTX 5090 | 1.30 | MEASURED | 419–427k vs 327.9k positions/s on the compiled probe |
| RTX 6000 Ada | 0.96 | PUBLIC | neuxserver relative training throughput 2.82 vs 2.94 |
| RTX A6000 | 0.73 | PUBLIC | neuxserver 2.15 vs 2.94 |
| L40S | 1.0–1.2 | PUBLIC/PRIOR | 1.24x on a 1.5B proto (InsiderLLM); small-model fit may differ |
| A100 80 GB | 1.2–1.5 | PUBLIC | neuxserver 4.45/4.64 vs 2.94; BestGPUCloud 1.2–1.4x on 1.5B/8B |
| H100 PCIe | 1.95 (2.4 prior) | PUBLIC + PRIOR | neuxserver 5.73 vs 2.94; our unmeasured H100 prior 2.4x |
| H100 SXM | 2.9 | PUBLIC | neuxserver 8.54 vs 2.94; BestGPUCloud 2.5–2.9x |
| H200 | 2.5–3.0 | PRIOR | H100-class scaling; 141 GB is fit, not small-model speed |
| B200 / B300 | 3.0–4.5 | PRIOR | MLPerf B200 ≈ 2.0–2.1x H100; small model will under-use it |

Why the small-model numbers are lower than spec sheets: the L255-class step is
SM/compute-bound at ~10–13% MFU, so 80 GB of HBM and more SMs buy little unless the
kernel is already saturating. Use H100 only for wall-clock, not $/token.

### (b) KD teacher scoring of a 7–30B teacher

Single-stream, quantized where needed. "Speed-up" is throughput, not latency.

| Teacher class | 4090 | 5090 | 6000 Ada | A6000 | A100 80GB | H100 | H200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense 7–13B | 1.0 | 1.5–2.0 | ~1.0 | 0.8–1.0 | 1.0–1.2 | 1.5–2.0 | 1.6–2.0 |
| Dense 27–31B | 1.0 (4-bit only) | 1.5–2.0 | ~1.0 | 0.7–0.8 | 0.9–1.2 | 1.6–1.9 | 1.6–1.8 |
| MoE 26–35B (A4B/A3B) | 1.0 | 1.5–2.0 | ~1.0 | 0.7–0.8 | 0.7–0.9 | 1.1–1.2 | 1.1–1.2 |

PUBLIC basis: pavlokhmel 13-GPU table (Qwen3.6-27B 47/46/74/76 tok/s for
4090/A100/H100/H200; gemma-4-31B 35/43/68/71; Qwen3.6-35B-A3B 180/128/194/204;
gemma-4-26B-A4B 149/116/181/188), vLLM 8B at concurrency 32 (4090 1,240 vs H100 4,870,
3.9x), io.net 8B batch-32 (95 vs 380, 4x). For KD, the teacher is usually run batched or
prefill-heavy, so the H100 advantage is at the high end of these ranges; MoE teachers are
memory-bandwidth-bound and a 4090 is often faster per dollar than an A100.

Caveat: 30B dense in BF16 (60 GB) does not fit one 4090. A 4090 route is 4-bit or two
cards; A100/H100 80 GB fit BF16. That is a **fit** decision, not a speed-up.

## 3. Three concrete jobs: wall time and dollars

Planning assumptions: 50k tok/s per 4090; 35.5 positions/s teacher midpoint; electricity
$0.15/kWh and ~0.35 kW per 4090 (marginal); Runpod Secure unless stated; setup 15–20 min
per pod; 4-pod "wave" means four independent shards/lanes, not one DDP run.

| Job | WRX80 (1 / 2 × 4090) | Best Runpod option | Notes |
|---|---|---|---|
| **1. 10B-token student pretrain** | 55.6 h / 27.8 h; ~$3 / ~$6 electricity | **4 × Secure 4090: ~13.9 h, ~$49** (4 shards of 2.5B); 1 × H100 PCIe: 23–28 h, $67–80 (single exact run) | 4 pods buy wall clock, not a faster card; 1 pod is 55.6 h/$49 (no gain over local) |
| **2. 400M-position teacher pass** | 108–166 days one GPU; 54–83 days two; ~$165–330 electricity | Same pipeline: **8 × 4090, 13.5–20.7 days, $2.3–3.5k**; batched route: **1 × 4090, 11–37 h, $10–33** (4 pods: 3–9 h, same $) | same-pipeline cost is > the $91 balance; only the batched route is fundable |
| **3. SFT sweep, 8 runs × 2M tokens** | ~5.3 min compute; realistic 10–20 min with reload; <$0.01 | **1 × Secure 4090: ~15–20 min, ~$0.30**; 8 pods ~16 min, ~$1.9 | boot/stage/compile dominates; local is equally fast and free |

### Job 1 arithmetic

- 10B / 50k = 200,000 s = 55.56 GPU-hours. Two local 4090s in data-parallel: 27.78 h
  (assuming near-linear scaling; if GPU1 is on eval, the realistic local figure is 55.6 h).
- Secure 4090: 55.56 × $0.89 = **$49.44**; Community: $18.89; spot (26% indicative):
  $36.63. 4 pods: 13.89 h, same **$49.44** in GPU dollars.
- A6000 (0.73x): 76.1 h × $0.59 = **$44.9** — the cheapest Secure per token, 27% slower.
- 6000 Ada (0.96x): 57.9 h × $0.99 = $57.3. L40S (1.1x): 50.5 h × $1.09 = $55.1.
- 5090 (1.3x): 42.7 h × $1.19 = $50.9. A100 (1.5x): 37.0 h × $1.79 = $66.3.
- H100 PCIe at 2.0x: 27.8 h × $2.89 = $80.3; at the 2.4x prior: 23.1 h = $66.9.
- H100 SXM (2.9x): 19.2 h × $3.99 = $76.5. H200 (2.6x): $113. B200 (3.5x): $127.
- **Cost per billion tokens (Secure, at 50k baseline):** 4090 $4.94; A6000 $4.49;
  6000 Ada $5.73; L40S $5.51; 5090 $5.09; A100 $6.63; H100 PCIe $6.69–8.03; H100 SXM
  $7.64; H200 ~$11.3; B200 ~$12.7. Community 4090: $1.89; spot 4090: ~$3.66.

The 4-pod number is a **capacity** gain: four shards finish a 10B-token corpus in 14 h,
but each shard sees 2.5B tokens. If the job must be one identical run, only H100-class
silicon shortens it (23–28 h). Merge/average policy must be fixed before the wave.

### Job 2 arithmetic

- 400M / 35.5 = 11.27M s = 3,129 GPU-hours = **130.4 days** on one GPU; at 28/s
  165.3 d, at 43/s 107.6 d. Two local 4090s: 65.2 d (range 53.8–82.7). Adding the 3090
  at ~0.7x gives ~48 d aggregate.
- At the same per-GPU rate on Runpod 4090: total GPU-hours 3,129; Secure **$2,785**
  (range $2,300–3,532), Community **$1,064**, spot ~$2,061. 8 pods do not change the
  dollars, only the wall clock: **16.3 d** (range 13.5–20.7); 16 pods → 8.2 d.
- H100 PCIe at 1.7x (dense 27–31B): 1,841 h × $2.89 = **$5,321**; 8 pods → 9.6 d.
  At 1.2x (MoE 35B-A3B): 2,608 h × $2.89 = $7,537. A100 at 0.8x: $7,002. H100 SXM at
  1.2x: $10,406. The H100 is a wall-clock buy, not a dollar saving.
- **Batched route.** The internal teacher-candidate report projects Community-4090
  prefill at **9,600–10,000 tok/s** for Nemotron/Gemma (ANALYTIC, ~12x the 481 tok/s
  floor; top-32 extraction will be slower). At 9,800 tok/s: 400M / 9,800 / 3600 =
  **11.3 h**; Secure $10.1, Community $3.9; 4 pods 2.8 h, same $. If extraction cuts the
  rate to 3,000 tok/s: 37 h, $33 Secure; 4 pods 9.3 h. H100 at 3.9x (8B public): 2.9 h,
  $8.4; at 3,000 tok/s equivalent: 9.5 h, $27.5.
- The 9,600–10,000 figure is a projection, not a measured Tensor64 scorer receipt. A
  30-minute batched-scorer measurement is the gate before any teacher spend.

### Job 3 arithmetic

- 8 × 2M = 16M tokens / 50k = **320 s = 5.3 min** of pure compute on one 4090; ~3 min on
  two local cards. Add per-run reload/eval, so 10–20 min realistic.
- 1 Secure 4090: 0.089 h × $0.89 = $0.08 compute + 15 min boot/stage ($0.22) ≈ **$0.30**;
  one compile is reused across the 8 runs. 8 pods: each 40 s + 15 min boot = $0.23, total
  **$1.86**, wall ~16 min. 2 pods (4 runs each): ~$0.52, wall ~18 min.
- Local electricity: 0.031 kWh ≈ **$0.005**. There is no wall-clock gain from cloud:
  boot/stage is longer than the sweep.

## 4. Practical costs

**Dataset upload (1 Gbit/s ≈ 125 MB/s; assume 80% → ~100 MB/s).**

| Payload | Size | Upload |
|---|---:|---:|
| 10B tokens, uint16 | 20 GB | 160 s ideal / 200 s at 80% |
| 10B tokens, uint32 | 40 GB | 320 s / 400 s |
| SFT 16M tokens, uint16 | 32 MB | <1 s |
| Teacher input 400M positions, uint16 | 0.8 GB | ~6 s |
| Teacher output top-32 logits, 400M × 32 × 4 B | 51.2 GB | 410 s / 512 s download |

Egress is free; the 51 GB output download is ~7–9 min. Checksums and a manifest add a
minute. A 10 GB network volume is $0.70/month; a 100 GB volume $7/month. For a one-day
job, storage is cents; delete the volume after the run.

**Setup time.** 15–20 min per pod for image pull, `pip install numpy/tokenizers`, tokenizer
and data staging, and the first `--compile` warm-up (3–8 min for L255). For 8 SFT runs,
compile once per pod. Add ~5 min for the quote/launch/teardown receipt. That is 15–25 min
of wall clock per pod, not dollars ($0.05–0.30 depending on class).

**Data policy.** Public FineWeb-Edu tokens and public corpora may leave the host.
NES-MDB and other private music data **must not** leave; any teacher labels derived from
them are also private. Do not upload checkpoints, eval sets, exclusion lists, local caches
or venvs. Stage only the frozen tokenizer + public token bins, and export only the small
result JSON/receipts.

## 5. Break-even and recommendation

**Break-even rule.** For the same GPU class, cloud is never cheaper per token; it buys
wall clock. Use it when:

1. the local 4090 lanes are busy (current eval backlog) and the work splits into
   independent shards/lanes — 4 × Secure 4090 saves ~41.7 h on a 10B-token run for ~$49,
   i.e. **~$1.19 per wall-clock hour saved** (or ~$3.55/h if both local 4090s are free);
2. the arm needs >24 GB (48 GB or 80 GB) — capability, not speed;
3. a deadline justifies H100: 2.0–2.4x for ~1.35–1.6x the run cost (~$67–80 for 10B),
   i.e. ~$2.1–2.5 per wall-clock hour saved versus one local 4090.

Do **not** use cloud to replace a free local lane, to run a tiny SFT sweep, or to run a
400M-position teacher pass on the current serial pipeline.

**Which GPU.**

- **Default:** Secure RTX 4090. Best balance of speed and $/token; four pods for a wave.
- **Cheapest per token:** A6000 ($0.59/h, ~$4.49/B at 0.73x) — take it if 27% slower is
  acceptable; 4090 wins when wall clock matters.
- **48 GB arm:** RTX 6000 Ada ($0.99/h, ~1.0x) for speed; A6000 ($0.59/h, 0.73x) for
  dollars; L40S ($1.09/h) if Ada stock is out. All three fit the 817M/48 GB arm; local
  24 GB cards cannot.
- **Deadline:** H100 PCIe ($2.89/h) for a single exact run; H100 SXM only if 2.9x is
  worth $3.99/h. Skip H200/B200 for a 100M model — the MFU is too low.
- **Skip 5090** (1.3x for ~2x price) and **skip Community** until a Community run passes
  the acceptance gate.

**Dollar ceiling per job.**

| Job | Ceiling | Configuration |
|---|---:|---|
| 10B-token pretrain | **$60** | 4 × Secure 4090, 4 shards, ≤14 h |
| 10B-token pretrain, exact single run | **$85** | 1 × H100 PCIe, 23–28 h |
| 400M teacher pass, batched | **$35** | 1–4 × Secure 4090, 3–37 h; stop if the measured rate is below 3,000 tok/s |
| 400M teacher pass, current pipeline | **$0** | do not start; ~$2.3–3.5k |
| SFT sweep (8 × 2M) | **$2** | 1 pod, or 8 pods only to rescue a busy local lane |
| 48 GB arm (2.8B tokens) | **$18** | 6000 Ada (~$16) or A6000 (~$13); H100 only for a deadline |

**Next action, if approved:** one matched 100-step compiled L255 probe on H100 PCIe
(~$0.3–0.5 including boot) to replace the 2.4x prior with a measurement, and one 30-min
batched scorer measurement (no pod needed if run locally) to decide whether Job 2 is a
$10–35 job or a $2.3–3.5k job. Until then, keep routine training and private teacher
scoring local.

## 6. Risks and gates

- **Community tier is not usable as measured.** The 2026-10-24 audit records 79 Community
  attempts and 0 accepted results; the three that reached the workload failed the
  cross-host numerics gate. Use Secure until a Community run is accepted.
- **Cross-host numerics.** Same-model top-1 identity across hosts measured ~0.990 against
  a 0.999 gate. A paired comparison family must run entirely on one host class; never
  pair a cloud arm with a local control.
- **Stack drift.** Local is torch 2.14.1+cu126 / Triton 3.8.0; the pod image is torch
  2.9.1+cu128 / Triton 3.5.1. Same math, not bit-identical; treat cross-host as a
  statistical comparison.
- **Availability.** 4090/5090 stock is intermittent. A LIVE quote found Secure 4090 in
  EU-RO-1 with `pins_verified: false`; read stock at launch.
- **Rate basis.** The task baseline (50k tok/s, 28–43 positions/s) is conservative and
  differs from the 327.9k positions/s compiled/eval figure. If the compiled rate is the
  right planning number for a job, divide the GPU-hours by ~6.5; the ranking of options
  does not change, only the dollar totals.

## Sources (accessed 2026-11-12)

- Runpod GPU pricing, rate card updated 2026-11-09: https://www.runpod.io/pricing
- Runpod Pods pricing (billing, storage, no ingress/egress fees):
  https://docs.runpod.io/pods/pricing
- Runpod Create Pod API (`interruptible` spot flag):
  https://docs.runpod.io/api-reference/pods/POST/pods
- CloudMart, GPU spot pricing 2026 (2026-10-24), indicative Runpod spot discounts:
  https://cloudmart.dev/blog/gpu-spot-pricing-2026
- neuxserver PyTorch training GPU benchmark (relative throughput):
  https://www.neuxserver.com/benchmarks.html
- BestGPUCloud, H100 vs A100 vs 4090 (2026-03-05), training/inference tables:
  https://www.bestgpucloud.com/en/blog/nvidia-h100-vs-a100-vs-rtx-4090-ai-gpu
- pavlokhmel, LLM throughput on 13 GPUs and 10 models (2026-06-07):
  https://pavlokhmel.com/llm_throughput_benchmark_on_13_gpus_and_10_models.html
- LocalLLM Forum, vLLM 1.0 H100 vs 4090 concurrency benchmark:
  https://lllm-forum.org/display/6d04a8e2-9f57-4b16-8c73-1e3b2a59d7c4/
- io.net FAQ, H100 vs 4090 inference, vLLM 8B batch 32:
  https://io.net/p/faq-should-i-use-an-h100-or-rtx-4090-for-ai-inference
- InsiderLLM, A100 vs H100 vs L40S vs 4090 training cost (2026-07-06):
  https://insiderllm.com/guides/cheaper-gpu-costs-more-training/
- Internal: `docs/research_notes/2026-10-24_teacher_candidates_report_v1.md` (measured
  481 tok/s floor; 9,600–10,000 tok/s Community-4090 prefill projection, ANALYTIC);
  `2026-10-20_cloud_ladder_stage2_review_and_runbook_v1.md` (4090 parity, 5090 1.28–1.31x);
  `2026-10-24_cloud_gpu_options_report_v1.md` (Community unreliability, cross-host
  numerics); `2026-11-11_runpod_acceleration_assessment_v1.md` (H100 2.4x prior, account
  quote).
