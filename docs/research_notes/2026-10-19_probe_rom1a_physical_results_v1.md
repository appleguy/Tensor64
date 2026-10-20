# Probe ROM 1a v2f: physical results vs frozen predictions (2026-10-19)

**Evidence class:** MEASURED-PHYS (SC64A9NQ69, under `sc64_session`). **Run:** 19:04-19:07 PDT,
`benchmarks/n64/results/physical-sc64/probe-rom1a-v2f-20261019/` (private evidence tree). ROM
`15783e473b7c4de14e9f952ede654d574c19f467081f98381042acf1e0053927` (source 3de914e). Guest: 12 warmups + 60 samples, 0 mismatches,
all output guards and DMEM canaries OK, `SAVE_DMA_COMPLETE,DONE`, SRAM captured, shared extractor OK.
**Verification:** the runner's strict verifier first rejected the capture because `META,rom_build_id` appears twice with the same
value (hardware_telemetry.c:204 and main.c:595). The verifier now accepts identical repeats and still rejects conflicting IDs
(test added). Re-verified offline from the saved `telemetry.txt`: **validated_complete, 12 cases, 60 sample rows**
(`strict.json`, `offline_verify_receipt.json`; the original `run_receipt.json` keeps the runner error).
**Path here:** v2b/v2d RSP crash = unmasked rspq command word used as k (b6dc8ca); v2e INT2 wrong = vsrl macros on a clobbered
vshift (3de914e). Neither fix touched the frozen manifest.

## Medians (CP0 ticks at 46.875 MHz; 5 samples per case)

| Case | MACs | resident compute window | full case (`dma_ticks`) | full-case MMAC/s |
|---|---:|---:|---:|---:|
| control_grouped 32x64 | 2,048 | 1,091 | 3,291 | 29.2 |
| row_scale 32x64 | 2,048 | 1,090 | 4,489 | 21.4 |
| int2_signed 32x64 | 2,048 | 1,199 | 4,602 | 20.9 |
| batchk2 / k4 / k8 32x64 | 4,096 / 8,192 / 16,384 | 1,230 / 1,563 / 2,150 | 5,114 / 6,519 / 9,143 | 37.5 / 58.9 / 84.0 |
| **control_grouped 512x512** (promoted `rsp_scaled_i4` kernel) | 262,144 | 1,091 | **94,929** | **129.4** |
| row_scale 512x512 | 262,144 | 1,151 | 417,757 | 29.4 |
| int2_signed 512x512 | 262,144 | 1,180 | 437,065 | 28.1 |
| batchk2 / k4 / k8 512x512 | 0.52M / 1.05M / 2.10M | 1,668 / 1,612 / 2,125 | 502,197 / 672,732 / 1,018,318 | 49.0 / 73.1 / 96.5 |

The resident compute window is one 8x64 tile per activation, already resident in DMEM. It runs from `rspq_write` through
`rspq_wait`. The non-control 512x512 full cases drive the probe overlay one tile per RSPQ command (512 commands).

## Scored against the frozen manifest predictions

- **Steady-state promoted kernel:** control_grouped 512x512 = **129.4 MMAC/s**, prediction 121 [108, 134]: **inside**. This
  reproduces the 120.7 MMAC/s baseline (+7%).
- **Resident compute windows: 0/12 inside.** The predictions (160-784 ticks) explicitly exclude command overhead. The measured window
  includes an RSPQ submit/drain round trip of about 0.9-1.0k ticks, which matches ROM 2's RSPQ-bracketed SP DMA points (1.17-1.25k
  ticks). This is a scope mismatch, not a kernel verdict. A null-command baseline case is needed to subtract it (follow-up).
- **Scope-free relative findings (same window, same overhead):**
  - Batch-k marginal dot: k=1 -> 8 costs +1,059 ticks for 3,584 MACs (32x64) and +1,034 (512x512), i.e. **~160 MMAC/s per extra
    activation column**; the k=1 -> 2 / 2 -> 4 / 4 -> 8 slopes are 173 / 144 / 164 MMAC/s.
  - Per-row-scale symmetric INT4 vs grouped: 1,090 vs 1,091 (32x64), 1,151 vs 1,091 (512x512). **No measurable gain**; the frozen +24%
    (150 vs 121 MMAC/s) is not supported at the resident-tile level.
  - INT2 vs INT4 at k=1: +108 / +89 ticks. **INT2 decode costs more than INT4 here**, so INT2 buys capacity and PI bytes, not RSP compute.
- **Driver overhead is the dominant full-case cost** for one-tile-per-command drivers: row_scale/INT2 512x512 run at 28-29 MMAC/s, and
  batch-k at 49-97 MMAC/s. Production kernels must keep whole rows or layers per command, as the control overlay does.

## Reviewer Q4 predictions (registry `2026-10-19_w4_reviewer_predictions_v1.json`)

Absolute per-row-scale, batch-4 and INT2 sustained rates cannot be graded until the null-command baseline exists. The direction can be
graded now: per-row-scale gain predicted by Fable 150 [128,185], Sol 165 [130,215] and t64-codesign 150 [115,185] -> **all three
over-predicted** (no gain observed). INT2 predicted by Fable 125 [95,160], Sol 160 [105,235] and t64-codesign 145 [80,230]: INT2 is
slower than INT4 per MAC here, so Fable's below-INT4 direction was right. Batch-4 at about 160 MMAC/s marginal per column is
closer to Sol 245 and t64-codesign 205 than to Fable 320 once decode amortization is added (pending the baseline).

## Follow-ups

1. ROM 1a v3: add a null RSPQ command case (same write/flush/wait) to subtract the round trip, then grade the absolute Q4 rates.
2. The probe overlay clobbers rspq vshift/vshift8 ($v30/$v31) in every mode. Harmless here, a hazard for shared ROMs.
