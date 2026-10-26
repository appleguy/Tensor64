# Cloud GPU options for Tensor64

**Accessed:** 2026-10-24 (Pacific). Public web research only: no accounts, keys, purchases, or rentals. Rates are USD/GPU-hour unless noted, before taxes and separate resources; stock and rates change. Evidence labels: **REPORTED** = provider page or local log; **ANALYTIC** = recommendation or arithmetic; **HYPOTHESIS** = tentative or not-found claim that needs confirmation. Source IDs resolve to URLs and locators in [SOURCES.md](SOURCES.md).

## Recommendations

**ANALYTIC ranking** (price and documented fit; provider reliability is not benchmarked):

| Work | Top 3: price, reason, main risk |
|---|---|
| 40-step smoke | 1. Hyperstack A6000, $0.50/h [S17, S19] (48 GB, per-minute; stopped resources bill). 2. RunPod Secure L4/A6000, $0.59/h [S01, S04–S05] (24/48 GB, TCP, per-second; price tier and stock unconfirmed). 3. Lambda A6000, $1.09/h [S14–S16] (48 GB, per-minute; card + refundable $10 authorization). |
| 1–10 h training | 1. Hyperstack A6000, $0.50/h [S17, S19] (48 GB; 10 h ≈ $5; delete after). 2. RunPod Secure A6000, $0.59/h [S01–S05] (48 GB; 10 h ≈ $5.90; confirm Secure rate and stock). 3. Lambda A6000, $1.09/h [S14–S16] (48 GB; 10 h ≈ $10.90; higher rate). |

**ANALYTIC:** The GPU estimates fit the $40 budget before setup, tax, storage/IP, retries, or egress. Start with one smoke; checkpoint externally every few minutes. Record image digest, driver/CUDA/PyTorch/cuBLAS, seeds, and input/checkpoint hashes. **HYPOTHESIS [S01–S34]:** no provider page reviewed promises bitwise cross-host reproducibility. **REPORTED [L1]:** our same-model RunPod comparison failed the 0.999 top-1 gate.

## RunPod findings

**REPORTED, Tensor64 local evidence only:** 79 creates / 74 deletes (2026-10-20–24). Among deleted pods: 30 lacked direct `22/tcp` (41%, mostly image-pull stalls), 28 known-bad host repeats, 4 CUDA-init faults, 4 setup failures, 3 R3/acceptance failures, 5 other stage/probe failures. Only two reached chunk 0; both failed top-1 around 0.990 vs 0.999 required. Same-model 3090 scored 0.99042. One host's downloads ran 3–5 MB/s and setup took ~45 min; tested 600-second image-pull waits did not recover. Account billing was $7.5380 vs $1.6645 in the driver's partial log; difference unexplained. This is not a provider-wide reliability statistic. [L1]

**ANALYTIC / REPORTED best practices [S04–S06, L1]:** Pin an official image/template and digest; test imports, `nvidia-smi`, and a short CUDA matmul before downloads. Set `startSsh`, expose `22/tcp`, and wait for direct mapping. Secure TCP is enabled by default; Community SSH depends on public-IP/port support. Use `minCudaVersion: "12.8"` for cu128, log host/driver/throughput, and delete known-bad hosts or image pulls still stuck at the local 150-second deadline. Size disk before creation; keep checkpoints outside container disk. Network volumes are persistent/shareable but location-constrained and separately billed; use them only when the chosen data center supports them. Local heavy-run heuristic: `disk >= 2 × (weights + venv) + 40 GiB free floor`; compute from actual workload.

**REPORTED [S02, S03, S06]:** RunPod compute/storage is billed per second, but deployment requires at least one hour of credit. Running disk is $0.10/GB-month; stopped volume disk $0.20; network volume $0.07/GB-month under 1 TB and $0.05 above (hourly billing). No transfer fee is listed. Credits are non-refundable; new users can start at $10; billing disputes go to support. Community terms disclaim technical support and uptime warranty. **ANALYTIC:** Brief failed-pod runtime, retained disks/volumes, and tax can raise the account bill above useful GPU runtime.

**REPORTED [S03–S04, L1]:** RunPod describes Secure as data-center partner capacity but says coverage varies by region/product; our local Secure A5000 check showed no stock at 2026-10-24 14:40 (historical only). **HYPOTHESIS [S03–S04]:** no comparative uptime series or standard support response SLA appeared in the reviewed pages. **HYPOTHESIS [S01]:** the text capture did not show the Community/Secure selector state, so the listed rate set's Secure assignment is unconfirmed; verify Secure and live stock before use. **HYPOTHESIS [S01]:** no comparable Pod spot contract/rate appeared in the opened sources. [S01, S03–S04, L1]

## Published rate snapshot

**REPORTED rates checked 2026-10-24;** see [SOURCES.md](SOURCES.md) for every provider rate, billing, SSH, storage/egress, KYC, provider class, and exact locators. `NR` means no current public rate was captured. `*` marks a **HYPOTHESIS** or dated/dynamic figure, not a purchase quote.

| Offer | Snapshot, USD/GPU-hour |
|---|---|
| RunPod price page* [S01] | A5000 $0.27; L4 $0.59; 3090 $0.50; 4090 $0.89; A6000 $0.59; L40S $1.09; PRO6000 $2.49; A100 80 GB $1.79. **HYPOTHESIS:** Secure assignment, A100 40 / PRO5000 rate (NR); selector/model state was not captured. |
| RunPod Community [L1] | **REPORTED local sample:** 4090 $0.34; 3090 $0.22; A6000 $0.33; PRO5000 Blackwell $0.82. |
| Marketplaces* [S07–S13] | Vast current Verified+Secure rate NR; earlier “from” prices: 4090 $0.14, 3090 $0.12, A100 80 GB $0.40, L40S $0.42. TensorDock dated rates: 3090 $0.20, 4090 $0.35, A6000 $0.45. **HYPOTHESIS:** do not use stale/dynamic figures as live quotes. |
| Managed GPU VMs [S14–S23] | Hyperstack A6000 $0.50; Verda A6000 $0.788; Lambda A6000 $1.09. A100 40 GB: Lambda $1.99, Verda $1.561; A100 80 GB: Hyperstack $1.35, Verda $2.149, Lambda $2.79. |
| Other products [S24–S34] | Modal L4 $0.7992 (per-second conversion); Salad 4090 $0.16–$0.33; OVH L4 $0.91; CoreWeave L40S $2.25/GPU (8-GPU node); Hetzner PRO6000 $1,199/month + setup; Together cluster offers start at 8 GPUs. **HYPOTHESIS:** Fluidstack single-GPU price NR. |

## Changes, avoidances, open questions

**2025–26 change evidence — REPORTED [S01, S03, S29, S31]:** RunPod's price page was updated 2026-10-08 and includes RTX PRO 6000 and B-series listings; its terms date to 2026-03-24. Hetzner announced a PRO6000 Blackwell GEX63 on 2026-10-06. Together's H100/H200/B200/B300 cluster offers start at 8 GPUs, so do not compare them to one-GPU offers. **ANALYTIC:** these dated pages show newer GPU and multi-GPU options in 2026. **HYPOTHESIS:** the opened sources do not provide comparable 2025 price snapshots, so they cannot establish year-over-year rate changes.

**ANALYTIC [S02, S06, S08–S10, S18–S19, L1]:** Do not treat marketplace “from” as a Verified/Secure quote; leave stopped instances or storage behind; start an uncheckpointed spot run; or assume the same GPU model gives identical numerics. **REPORTED [L1]:** our near-tie flips followed host software stacks, even on the same model.

**HYPOTHESIS / open questions:** confirm current Secure stock/rate, SSH, and CUDA 12.8+ driver support in the chosen region; confirm regional storage/egress/tax and onboarding terms; test identical driver/CUDA/cuBLAS/deterministic settings before claiming cross-host identity; and compare cost per completed step after setup. No account was used to inspect private pricebooks.
