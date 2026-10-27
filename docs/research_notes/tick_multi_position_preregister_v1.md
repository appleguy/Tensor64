# Tick multi-position and loop comparison preregistration

**Status:** preregistered before this task's new Tick calculations and tests. This note records a formula-based forecast, not a console prediction, trained-model result, or deployment claim. Evidence labels below distinguish the physical inputs from derived ANALYTIC values.

## Fixed candidate and evidence

The loop comparison holds the ledgered student shape fixed: `d_model=512`, `n_groups=5`, `layers_per_group=2` (10 block invocations per pass), shared FFN 704, 10 experts with one active expert of width 640, Engram v2 geometry, and a 16,384-token rank-128 separate-input head. The only varied factor is loop count `R=1,2,3,4`; effective block invocations are 10R. The draft sets `kv_share_loops=true`, so the first loop includes K/V projections and later loops omit them. The head and Engram geometry stay fixed. The current architecture draft has `use_engram=false`, and Tick has no real Engram+MoE event timing; the requested Engram shape is therefore a geometry target, not a measured combined runtime.

**MEASURED-PHYS inputs:** the promoted `control_grouped 512x512` GEMV processed 262,144 MACs in 94,929 CP0 ticks (129.4 MMAC/s) in `docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md`. The same note reports scope-free batch-k marginal rates of 173, 144, and 164 MMAC/s for successive activation-column ranges, and about 160 MMAC/s for the overall k=1→8 slope. These tile windows include roughly 0.9–1.0k ticks of RSPQ submit/drain and have no null-command baseline; the slopes are relative evidence, not production verifier timing.

**MEASURED-PHYS anchor envelope:** the frozen prediction for that promoted 512x512 kernel was 121 [108, 134] MMAC/s and the 129.4 MMAC/s capture landed inside it. This envelope is used only as an arithmetic band for the one-GEMV reference below; it is not a confidence interval. The slope band [144, 173] MMAC/s is the observed marginal range, also not a confidence interval.

## Pre-registered M-position RSP stage forecast

Reference stage: one 512x512 INT4 GEMV, 262,144 MACs. For `M` positions sharing the same weight pass, predict the batch stage as

`T_batch(M) = T1 + (M-1) * 262144 * 46.875e6 / 160e6` CP0 ticks,

with central `T1=94,929` measured ticks. For the bound, derive `T1` from 262,144 MACs at 134 and 108 MMAC/s, and derive each marginal position at 173 and 144 MMAC/s, respectively. The reported per-position value is `T_batch(M)/M`. All rates use the 46.875 MHz CP0 Count timebase. This assumes the measured tile marginal work transfers to a production-shaped whole-layer command while holding command overhead fixed; that bridge is unvalidated.

| M | Predicted RSP ticks / position | Arithmetic band / position | Scope |
|---:|---:|---:|---|
| 1 | 94,929 | 91,701–113,778 | EXTRAPOLATED from measured full GEMV anchor |
| 2 | 85,865 | 81,365–99,556 | EXTRAPOLATED; tile marginal slope transferred |
| 3 | 82,843 | 77,920–94,815 | EXTRAPOLATED; tile marginal slope transferred |
| 4 | 81,332 | 76,197–92,444 | EXTRAPOLATED; tile marginal slope transferred |
| 5 | 80,426 | 75,163–91,022 | EXTRAPOLATED; tile marginal slope transferred |
| 6 | 79,822 | 74,474–90,074 | EXTRAPOLATED; tile marginal slope transferred |
| 7 | 79,390 | 73,982–89,397 | EXTRAPOLATED; tile marginal slope transferred |
| 8 | 79,066 | 73,613–88,889 | EXTRAPOLATED; tile marginal slope transferred |
| 9 | 78,814 | 73,326–88,494 | EXTRAPOLATED; tile marginal slope transferred |
| 10 | 78,613 | 73,096–88,178 | EXTRAPOLATED; tile marginal slope transferred |
| 11 | 78,448 | 72,908–87,919 | EXTRAPOLATED; tile marginal slope transferred |
| 12 | 78,311 | 72,752–87,704 | EXTRAPOLATED; tile marginal slope transferred |
| 13 | 78,195 | 72,619–87,521 | EXTRAPOLATED; tile marginal slope transferred |
| 14 | 78,095 | 72,506–87,365 | EXTRAPOLATED; tile marginal slope transferred |
| 15 | 78,009 | 72,407–87,230 | EXTRAPOLATED; tile marginal slope transferred |
| 16 | 77,933 | 72,321–87,111 | EXTRAPOLATED; tile marginal slope transferred |

Verification is parameterized independently of the stage cost. For conditional per-position acceptance probabilities `p[1..M]`, where `p[j]` means proposal j is accepted given the previous prefix was accepted, expected target-correct outputs per full verification batch are `A = 1 + sum(j=1..M, product(i=1..j, p[i]))`. The leading one is the target correction or bonus continuation. The model reports `T_batch/A` ticks per expected target-correct output. No Tensor64 `p[j]` data is available, so no acceptance-rate forecast is preregistered. `p=0` is the non-speculative control; `p=1` is an upper-bound arithmetic case, not an expected deployment rate.

**Falsifier:** a production-shaped, bit-exact M=1/2/4/8 comparison with null-command control falsifies the transfer if the corrected marginal per-added-position rate falls outside [144,173] MMAC/s, or if the measured per-position stage falls outside the corresponding arithmetic band above after matching command structure. Any output mismatch against the serial verifier also falsifies the unchanged-target speculative path regardless of latency.

## Pre-registered one-factor loop comparison

For the fixed 10-block candidate, count first-loop work per block as Q/O `2*512*512`, K/V `2*512*128`, shared FFN `3*512*704`, and one active expert `3*512*640`, totaling 2,719,744 MACs. Later loops omit K/V under the draft's `kv_share_loops=true`, leaving 2,588,672 MACs per block. Add the fixed rank-128 head once: `512*128 + 16384*128 = 2,162,688` MACs. The RSP-work formula is `10 * (2,719,744 + (R-1)*2,588,672) + 2,162,688` MACs.

The point uses 120.662 MMAC/s for trunk GEMV work (`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`) and 121.866 MMAC/s for rank-128 head work (`docs/research_notes/2026-10-20_vocab_cost_n64_v1.md`). The band applies the promoted-kernel 108–134 MMAC/s envelope to all counted MACs. These are ANALYTIC tick-equivalent RSP-work floors derived from MEASURED-PHYS rates, not SIM-TICK whole-token predictions. They exclude norm, attention score/softmax, router CPU work, Engram lookup, PI, SD, synchronization and SP-DMA service time. Repeated loops retain compute and RDRAM-to-DMEM tile traffic; only the explicitly modeled cartridge reload of a pinned core may be reused.

| R | Effective block invocations | Counted RSP MACs/token | Point ticks | Arithmetic band ticks | Reuse expectation |
|---:|---:|---:|---:|---:|---|
| 1 | 10 | 29,360,128 | 11,397,577 | 10,270,567–12,743,111 | one core load |
| 2 | 20 | 55,246,848 | 21,454,099 | 19,326,090–23,978,667 | one core load if pinned; repeated compute and SP-DMA |
| 3 | 30 | 81,133,568 | 31,510,620 | 28,381,612–35,214,222 | one core load if pinned; repeated compute and SP-DMA |
| 4 | 40 | 107,020,288 | 41,567,142 | 37,437,134–46,449,778 | one core load if pinned; repeated compute and SP-DMA |

**Falsifier:** the first later-loop Tick generation must increase the counted RSP work by 25,886,720 MACs per loop and must not erase cartridge savings by silently dropping SP-DMA or compute. A future matched physical schedule falsifies the cost transfer if measured isolated RSP work is outside the arithmetic band, if the pinned-core case still reloads cartridge weights, or if repeated-loop SP-DMA/compute disappears without a separately evidenced tile-reuse mechanism. This comparison does not establish trained quality, RDRAM fit, real Engram timing or a whole-token latency.

## Post-run amendment: study Tick parameter lists

The night-lane artifact inventory omitted the study report. A later read-only check found `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/multi-position-study/RESULT.md`. Its Tick input lists are transcribed below after the original prediction commit and Tick run; the forecast tables above remain unchanged.

| Route | Tick input parameters to carry | Missing or uncalibrated event work |
|---|---|---|
| MTP | Model geometry, W/F/M, head bytes/work, proposal depth, position-wise acceptance distribution, target KV, RDRAM budget, PI/SP tile schedule, exactness flag | MTP head work/bytes; production M-position target GEMV; verify/accept/commit/reject and KV rollback; multi-position activation lifetime |
| Resident drafter | Draft geometry/precision/bytes, draft type/work, d/M, acceptance by position, target/draft state bytes, buffer copy or delta policy, PI/SP schedule | Draft execution; batched verifier duration; accept/reject/state rollback; resident-weight pinning and capacity lifetime |
| Shared recurrence | Shared block shape/bytes/work, L, pinned lifetime, SP tiles per loop, per-loop or last-loop KV policy, activation/state bytes | Tied-block residency and repeated SP-DMA semantics; virtual-loop KV allocation/retention; recurrent event time outside the current dense-loop domain |
| Diffusion | Block M, denoising K, remask/update schedule, attention mask/context C, per-step W/F, KV policy, activation-buffer lifetime | Denoising phases; block attention/sampler/update; prefix-KV and current-block state; production M-position kernel |
| All routes | PI bytes, RDRAM/SP-DMA bytes, DMEM tile size, RSP MACs/RSPQ count, CPU work, dependency DAG, buffer ownership, evidence class | Production-shaped M>1 calibration, queue/driver overhead, overlay switch/IMEM reload, changed DMA/cache ownership |

The architecture draft's `use_engram=false` conflicts with the task's ledgered MoE+Engram wording. This comparison holds the requested Engram v2 geometry constant, while current MoE Tick timing remains the SD8 stand-in.
