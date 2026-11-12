# Can Runpod meaningfully accelerate Tensor64 training, and at what cost?

Date: 2026-11-11 23:2x PST. Owner question relayed by the dz2-runpod-accel lane.
Read-only: live Runpod rate card, one authenticated no-spend `t64pod quote`, and a
read-only `nvidia-smi`/`ps` look at WRX80. No pod was created; no training was run.

Evidence classes: **MEASURED** (existing Tensor64 pod/host runs), **PRIOR**
(spec/estimate, not measured on this workload), **LIVE** (pricing/account read today).

## Verdict

- **Per-GPU speed: no meaningful acceleration.** A Runpod RTX 4090 runs Tensor64
  training at the same rate as a local 4090 (327.9k vs 339.6k positions/s, 1.04x).
  An RTX 5090 is only 1.28–1.31x, for ~2x the price. Only H100-class silicon gives a
  real single-run speedup (2.4x PRIOR), and it costs ~1.35x a Secure 4090 per run.
- **Aggregate throughput / wall clock: yes, meaningfully — but only as extra lanes,
  extra VRAM, or an eval offload.** Four Secure 4090 pods turn a ~5–6 h serialized
  capacity ladder into ~1.5–2.5 h for ~$4–5 all-in. A 48 GB card is the only way to
  run the 817M/48 GB arm at all, since every local card is 24 GB.
- **Cost is not the binding constraint.** $91.33 remains on the account (LIVE quote).
  A full 2.8B-token decision run costs ~$2.4 all-in on a Secure 4090, ~$1.0 on a
  Community 4090, ~$2.9 on a Secure H100. The account can fund ~30–90 more full runs.
- **Binding constraints are operational:** the $100 cap, Community-tier unreliability,
  cross-host numerics (must keep a comparison family on one host class), data staging,
  and Runpod availability — not the $/token.

## 1. What the workload is

- Student pretraining arm (L255-class): ~11.4M unique / 31.5M active dense params,
  131,072 tokens/step, 7.6–8.8 GB peak. Decision runs are 50M / 200M / 650M / 2.8B
  tokens. 2.8B is the full-size arm; the ladder rejects candidates cheaply first.
- Bigger arms (wave41-class) peak 18.3–18.8 GB; the 817M arm needs ~48 GB. All local
  GPUs are 24 GB (2x 4090, 1x 3090).
- Local host (read-only check at 23:16): GPU0 4090 and GPU1 4090 each running one
  `eval_stream.py` teacher-tokenizer validation for ~2 h at 33–35 % GPU util / 4.28 GB,
  and GPU2 3090 at 99 % / 22.7 GB serving `maya-ds4`. So the 4090 lanes are busy with
  **evaluation**, not training, and there are only two of them.

## 2. Throughput evidence

| GPU | Rate (positions/s) | Class | Source |
|---|---:|---|---|
| RTX 4090 (cloud Linux, compiled) | 327,900 | MEASURED | cloud ladder stage 1, 2026-10-20 |
| RTX 4090 (WRX Windows, compiled + telemetry) | 339,600 | MEASURED | L20 note; 1.04x the cloud figure |
| RTX 5090 | 419,000–427,000 (1.28–1.31x) | MEASURED | stage 1 |
| H100 PCIe | 786,960 (2.4x) | PRIOR | not yet measured on this workload |
| 48 GB class (6000 Ada / L40S / A6000) | 262k–492k | PRIOR | value-model estimates |

WRX80 is now Ubuntu 24.04 with torch 2.14.1+cu126 / Triton 3.8.0; the pod image is
torch 2.9.1+cu128 / Triton 3.5.1. Functionally equivalent class, different stack.

## 3. Live prices and $/B training positions

Rate card updated 2026-11-09; 4090 Secure EU-RO-1 confirmed available in the LIVE quote.
`$/B` = price x 1e9 / (3600 x rate).

| GPU | Community $/h | Secure $/h | $/B Community | $/B Secure |
|---|---:|---:|---:|---:|
| RTX 4090 (24 GB) | 0.34 | 0.89 | 0.29 | **0.75** |
| RTX 5090 (32 GB) | 0.69 | 1.19 | 0.45 | 0.78 |
| RTX A6000 (48 GB) | 0.33 | 0.59 | 0.35 | 0.62 |
| RTX 6000 Ada (48 GB) | 0.74 | 0.99 | 0.42 | **0.56** |
| L40S (48 GB) | 0.79 | 1.09 | 0.45 | 0.62 |
| A100 80 GB | 1.19 | 1.79 | 0.60 | 0.90 |
| H100 PCIe (80 GB) | 1.99 | 2.89 | 0.70 | 1.02 |

Add ~10–20 min boot/stage/compile per pod (≈$0.05–0.30 depending on class) and
negligible disk/volume cost for a few hours.

### Scenario costs (all-in, planning)

| Scenario | Secure 4090 | Community 4090 | Secure H100 |
|---|---:|---:|---:|
| 650M screening arm | ~$0.5–0.8 | ~$0.2–0.4 | ~$0.6–0.9 |
| 2.8B full decision run | ~$2.4 (2.4 h) | ~$1.0 (2.4 h) | ~$2.9 (1.0 h) |
| 4-pod capacity ladder (2.6B tokens) | ~$4–5 | ~$1.5–2 | — |
| 48 GB arm (2.8B tokens) | 6000 Ada ~$1.7; A6000 ~$1.9 | — | — |

Account state (LIVE, 2026-11-11): historical spend **$8.665639**, remaining before
this quote **$91.334361**. That is ~38 more 2.8B runs on Secure 4090, ~31 on Secure
H100, or ~90 on Community 4090.

## 4. What actually accelerates — and what does not

**Does**
1. **Parallel lanes.** With two local 4090s and one occupied by long evals, a 4-pod
   wave is genuinely 4 independent lanes. The Oct-20 capacity ladder (4 arms,
   2.6B tokens) was budgeted at ~5.2 pod-hours and ~$4.6 Secure.
2. **VRAM classes.** 48 GB cards are the only route to the 817M arm (18.3–18.8 GB
   fits 24 GB; the 817M arm does not). This is capability, not speed.
3. **Eval/scoring offload.** Two `eval_stream.py` jobs currently hold both local 4090s
   for ~2 h each. Cloud pods of the same class run them at the same rate at ~$0.75/B.

**Does not**
- A single run faster than local on a 4090/5090. 5090 is 1.3x for 2x price and is
  outside the current authorization anyway.
- "Bigger GPU = more speed": the step is SM/compute-bound and low MFU (~10–13 %),
  so capacity above 24 GB buys fit, not throughput.
- Fixing an idle-scheduler problem. Measured idle windows (GPU1 idle 07:10–09:3x on
  10-24) cost more wall clock than $5 of cloud can buy back; queue admission and
  prompt scheduling come first.

## 5. Risks / gates

- **Community tier is not usable as measured.** The 10-24 audit records 79 Community
  pod attempts and 0 accepted results; 3 reached the workload and failed the
  cross-host numerics gate. Use **Secure Cloud** until a Community run is accepted.
- **Cross-host numerics.** Same-model top-1 identity across hosts measured ~0.990
  against a 0.999 gate. A paired comparison family must run entirely on one host
  class; never pair a cloud arm to a local control.
- **Stack drift.** Local torch 2.14.1/cu126 vs pod torch 2.9.1/cu128 (both Linux).
  Same math, not bit-identical; treat cross-host as statistical comparison.
- **Availability.** 4090/5090 stock is intermittent; read stock at launch. The LIVE
  quote found Secure 4090 EU-RO-1; do not assume it holds.
- **Ops.** `t64pod` already handles pinning, budget, watchdog, teardown and billing
  receipts; per-pod setup is ~15–20 min of wall clock, not dollars.

## 6. Recommendation

1. **Keep default training local.** The two local 4090s match cloud speed at zero
   marginal cost; do not migrate routine arms to pods.
2. **Buy parallel wall clock, not speed.** Use 3–4 Secure 4090 pods for whole
   screening waves when local lanes are tied up (the current eval backlog is a
   concrete trigger). Keep the wave all-pod; budget ≤$5.
3. **Rent 48 GB only when the arm cannot fit locally** — 817M/48 GB: RTX 6000 Ada
   ($0.99/h, ~$0.56/B) is the value pick, A6000 ($0.59/h) the cheap one, L40S
   ($1.09/h) if Ada stock is out.
4. **Rent H100 only for a deadline**: 2.4x wall clock for ~1.35x the per-run cost of
   a Secure 4090 (~$2.9 vs ~$2.4 for 2.8B).
5. **Skip 5090** (1.3x, 2x price) and **skip Community** until accepted.
6. **First paid action, if approved:** one matched 100-step compiled L255 probe on
   H100 PCIe (~$0.3–0.5 incl. boot). It is the only missing number that decides
   whether "acceleration" is real or just more 4090-equivalent lanes.

**Rule of thumb:** cloud buys *lanes* at ~$0.75/B positions on Secure 4090; it does
not buy a faster 4090. The $91 remaining can fund ~30–90 full decision runs, so the
account cap, not the token cost, is the practical limit.
