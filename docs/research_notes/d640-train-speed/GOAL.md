# D640 trainer speed and Runpod decision research

Integration target: `t64-train-perf` (`t-train.28`) and `tensor64-lead`.
Stop rule: each topic is saturated after two consecutive passes add no source that changes its conclusions; the research lane's three final search rounds and M1/M2 Web reviews are also required.

## Topics
- [ ] Trainer techniques with measured small-scale speedups (deep: local compile/telemetry/MoE results, 97.5M RTX5090, 124M RTX3090/3060/T4 and paired 124M 4090/H100 compile comparison; FP8 shape dependence; full-run H100/Blackwell, MoE kernel boundaries, BF16 stochastic rounding, Mamba PEFT and recurrent chunk algorithms; no matched D640 profile and saturation open)
- [ ] Fleet card roles (4090, 3090, 3070, M5) (deep: local 4090-vs-Gloo negative plus independent 3x3090 process-per-rank 2.769x GPT-2 result and mixed 4080+3090 QLoRA preprint; 3070 memory constraints, M5/M4 reports; MPS per-shape graph-cache caveat confirmed (R46; fixed shapes reduce cache growth but no speed measure); Runpod live price catalog seen but 3070 availability/rate quote unresolved; spot availability contradicted by current migration guide vs older product page; owner console check needed; only a 5.8M 3070 Laptop benchmark found; official selection guide requires live per-DC stock check; new 97.5M 3090 benchmark is a proxy, not D640; 124M T4 rate is not portable; manufacturer confirms 8GB/no NVLink; new 97.5M RTX3090 rate is reported but not D640; CPU-offload not warranted for 100M scale; no matched D640 3090/3070/D640-M5 rates or D640 validated heterogeneous scaling; one M5 Air GPT2 124M report gives a close-scale MPS proxy with 1B label mismatch and ~164M tokens actually processed; M4 Max GPT2 full-sequence MPS 4,753 vs MLX 10,077 tok/s, adjacent not owner M5/D640)
- [ ] Runpod current on-demand/spot prices, measured small-model throughput, cost per billion tokens (deep: class-specific official rates, LLMQ/5090 and one actual Runpod H100 126.7M short run (222,427 tok/s; SXM-price proxy $5.48/B conditional); spot fields null in live catalog/no availability quote; current migration docs say spot pods no longer offered, contradicting Aug27 product page; do not budget without owner console verification (Pass42); class pricing captured Nov17; Nov15 secondary confirms high-end price tiers and storage/credit caveat; no D640 rate; large-scale MoE speedups do not transfer; T4 124M benchmark is not card-matched; RTX3090 97.5M run is architecture/batch-mismatched)
- [ ] Ranked list and owner decision table (deep: provisional ranked list and decision criteria in RESULT; provisional option table added; D640 speed and live price quote remain unresolved, plus final saturation/Web integration)

Pass 36 evidence: Mamba PEFT uplift and stochastic-rounding throughput are not full pretraining and not D640-specific; M5 3,823 tok/s is eval-only. Recurrent sequence-parallel algorithm evidence noted; still no target throughput.

Pass 37 evidence: FLA/TorchTitan has candidate recurrent kernels and model-level benchmark tooling, but issue #1683 shows severe shape-specific spilling and optimization tradeoffs. Rust mamba-rs is a small independent 5090 benchmark, not a drop-in. Still no topic saturation.

Pass 38: Nov17 official GraphQL price snapshot confirms known rates and null spot fields; spot UI quotes exist but no exact account/DC quote. No Runpod cost per D640 B without D640 training measurement.

Pass 39: M5 Air 124M GPT-2 training has reported throughput but ~164M actual tokens by code math; no exact D640 M5 rate. FP8 full-run counterexample added.

Pass 40: MPS per-shape kernel graph cache does not evict; fixed shapes reduce cache growth but no measured D640 speed. `torch.scan` is prototype/miscompile risk. No direct E-core DataLoader result; affinity remains an experiment, not an optimization claim.

Pass 41: modified 124M/4090 NanoGPT project reports up to ~160k peak tok/s, but bundles optimizer, attention and architecture changes; not a D640 estimate.

Pass 42: official Runpod migration guide says spot pods unavailable in REST v2/no longer offered while older product page still advertises spot. Treat as unavailable/unbudgeted pending owner UI confirmation.

Pass 43: independent 124M RTX4090 full-run report ~120k tok/s, alongside ~160k peak speedrun and controlled +13.4% compile ablation; proxy only, no D640 rate. Official Runpod CLI clarifies null price means cloud tier not offered, and per-DC availability must be checked separately.


Pass 44: M4 Max 124M full-sequence benchmark shows MLX ~2.12× PyTorch MPS; M4 not owner M5. Muon on 2×4090 speeds time-to-quality via fewer tokens but not tok/s; dataloader gain confounded with runtime upgrade.


Pass 45: Official v2 SDK/API confirms live GPU availability is a separate catalog query (`include=AVAILABILITY&product=POD`) from rate; per-DC stock must be checked. No matched 3070/M5 Pro/D640 throughput and no measured D640 cost/B; spot remains contradictory and unbudgeted.


Pass 46: matched 124M GPT-2 compile uplift is +13.4% on 4090 / +26.5% H100; checkpoint only memory gated. Current Runpod Pod page confirms 3090/4090/5090 and H100/H200 prices. 3070, M5 Pro and D640 measured rates remain missing; Muon results favor separating tok/s from time-to-quality.


Pass 47: 5090 FP8 user report exposes FA3 `sm_120` incompatibility and SDPA fallback; require actual-kernel/precision coverage check, not an assumed uplift. Separate Runpod 126.7M H100 report confirms 222,427 tok/s proxy and exact warmup/measurement boundary, but no H200/B200 or D640 rate.


Pass 48: independent 124M 8×H100 result 3.18M tok/s; oversized loader threads/GIL reduced throughput, while measured packing helps only when corpus has padding. Prioritize stage profiling before E-core/worker changes; D640 and 3070/M5 rates remain unmeasured.


Pass 49: TE support matrix: RTX30 BF16 but no FP8 in TE; 4090 per-tensor FP8; 5090 per-tensor/block FP8 but no MXFP8 in TE 2.22-dev. Single H100 124M report $2.539/B is a resource estimate, not a bill/Runpod/D640. DDP/compile counterexamples reinforce matched tests.


Pass 50 evidence: added a provisional owner decision table with public Runpod GPU-hour rates and explicitly non-D640 mechanical cost/B proxies; D640 throughput and live per-DC price still missing. Regional compile only supports startup-time reduction; HiMA speed involves frozen parameters and altered training updates. MPS huge-tensor correctness caveat recorded. Search/source totals 252/198; not saturated.


Pass 51 evidence: Runpod rate levels are confirmed on current official display; reported Nov13 5090 repricing date conflicts with official page stamp, so live checkout remains required. TFLA is algorithm-specific mLSTM evidence, no D640 transfer. HiMA 124M underutilization is another caution against importing selective-freeze gains. Corpus 256/199; no saturation.


Pass 52 evidence: fused AdamW supported/stable in CUDA PyTorch but no performance figure; D640 local optimizer-share makes expected gain small. Re-opened 3060 and M5 proxies add no changed result; 3070 remains unmeasured. Corpus 259/200; no saturation.

Pass 53 evidence: 124M/L4 cumulative optimization ladder adds a recipe-composition anchor but does not isolate components; primary optimizer comparison leaves fused AdamW unquantified. Runpod spot docs remain contradictory, no quote is budgeted. 3070 and D640 rates remain unknown; all topics unsaturated and M1 review/M2/integration outstanding.

Pass 54: corrected Runpod spot status to “potentially GraphQL/UI available, no static/live quote”; do not treat REST v2 omission as global discontinuation. A5000 124M training rate is a weak, non-owner GPU proxy. RTX3070 and D640 rates still missing; all topics unsaturated and Web milestones/integration incomplete.

Pass 55: Muon evidence now supports only a conditional wall-clock-to-quality experiment, not raw throughput; exact D640 behavior is unknown. No direct RTX3070 pretraining rate or Runpod spot quote. Topic saturation and Web integration criteria remain open.

Pass 56: RTX3070 has a reported 124M run, but token/step configuration conflicts prevent rate calculation; supports only feasibility, not D640 throughput. Fused AdamW small share independently confirmed; no reason to move above profile/compile. Current Runpod prices unchanged, no spot quote. Saturation and Web/integration gates open.

Pass 57–58: added matched 124M compiled-PyTorch 3090/3060 rates, multiple measured kernel regressions, and a 4×PCIe A6000 DDP speed-versus-cost counterexample. Loader tuning is conditional on GPU-idle evidence; E-core and packing impact remain unmeasured. MoE kernels remain shape-specific; no D640 full-step/profile, exact 3070/M5 rate, spot quote, topic saturation, M1 review, M2 round or integration yet. Keep all topics open.

Pass 59: FP8 evidence is explicitly matrix-shape dependent; official large-model MoE kernel speedups are not transferable to D640. No RTX3070 benchmark, E-core evidence or small-model Runpod training measurement emerged. Keep all topics open; D640 profile, saturation, Web rounds and integration remain required.

Pass 60: sequence packing requires explicit segment/recurrent-state boundaries; no safe speedup assumed. Historical 8×H200 Runpod GPT-2 cost suggests ~$2.54/B at 2024 prices, not current D640. RTX3070 and E-core data remain unsupported. All topics remain open.


Pass 61 evidence: a first-person 124M RTX3070 run gives a rough ~11.8k tok/s proxy but no benchmark protocol or D640 transfer; two verified/reported 124M full runs add H100/A100 throughput anchors, not Runpod prices. M1 Pro throughput and historical MPS compile bug are not direct M5 evidence. Runpod GraphQL sunset date confirmed; spot unresolved. Checklist remains open: no matched D640 speed/profile, all topics unsaturated, final Web round and integration pending.


FINALIZE evidence checkpoint (R68–R70): all four topic areas are covered and topic saturation met after two source-stable passes; current rates and proxy cost/B scenarios, with explicit no-spot/no-D640-rate caveats, are in RESULT.md. Final Web M1 send remains queued (not sent or reviewed), M2 has not fired, integration item not yet created; native goal remains active.
