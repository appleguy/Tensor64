# SOL6 GEMV evaluation receipt — 2026-10-20

Status: **BUILD-ONLY COMPLETE; no console access or physical run.** The main checkout had unrelated dirty edits and untracked probe ROMs during this task; they were preserved. Optional SOL6 integration, builder changes, and this receipt are committed together.

## 1. SOL5 accumulator guard and cancellation

`rsp_gemv_pipeline_cached_wait.S:7-8` claims that model startup checks an absolute-sum bound. No such check is present in the examined `sol5_pipeline_v1`, `e2e_decoder_v1`, or `w7_overlap_v1` paths: the SOL5 backend at `benchmarks/n64/sol5_pipeline_v1/main.c:52-69` submits the RSP Batch command without a bound check; `e2e_decoder_v1/e2e_core.c:166-194` dispatches GEMV and performs the float epilogue without one; and W7 uses the same overlay (`w7a_main.c:98-108`, `w7b_main.c:98-108`). The CPU GEMV oracle checks only the **final row result** against signed32 (`benchmarks/n64/kernels/gemv_i4.c:16-31`). W7's `host_pipe_check.c:31-36` checks unrelated attention value dots.

Sol's cancellation case is legal under that final-result contract: the final output is `-771634185`, within signed32, although a preceding group prefix overflows. The asserted startup guard would not reject it because the guard is absent. The host model `add_vaddc_vadd` in `sol6_gemv_oracle_test.c` models the original SOL5 low `VADDC` plus signed saturating high `VADD`: compare the model at its `add_vaddc_vadd` definition with SOL5 `.S:701-703` (and its earlier 4-way partial additions at `.S:319-320`). It therefore captures the failure mechanism for this cancellation case.

## 2. DMA helper

SOL5 calls `DMAInAsync` with `t0=7`, `t1=0` for the old 2-D scale fetch (`rsp_gemv_pipeline_cached_wait.S:499-508`). The helper contract says height 1 ignores pitch (`n64-research/.../include/rsp_dma.inc:35-40, 50-54`); its implementation computes `skip=pitch-width` and issues SP DMA (`:99-120`). `DMA_SIZE(width,height)` encodes width and height-minus-one (`n64-research/.../include/rsp.inc:1486-1497`). The SOL6 `t0=K*8-1`, `t1=0` input is exactly `DMA_SIZE(K*8,1)` and yields one contiguous row; the height-1 case does not depend on the negative skip field. The C API likewise emits a byte count minus one for `rspq_dma_to_dmem` (`n64-research/.../src/rspq/rspq.c:1277-1289`). This is source-derived behavior, not physical-transfer evidence; the task's requested physical DMEM check remains necessary.

## 3. Overlay diff review

`diff -u` shows these behavioral changes:

- SOL6 Batch reads a mutable slab cursor at `GV_PARAM+12`; the cursor is advanced by `K*8` after each 32-row output chunk (`rsp_gemv_pipeline_sol6.S:478-480, 747-753`).
- Batch scale layout changes from canonical `[group][row8]` to repacked `[row32][group][row8]`; fetch changes from width-8, height-K DMA with source pitch to one contiguous width-K*8, height-1 DMA (`:499-508`). Each group's DMEM scale pointer still advances by 8 bytes.
- Run is preserved and still expects canonical scales, per the SOL6 header. The live SOL5 callbacks use command ID 1 (Batch), e.g. `sol5_pipeline_v1/main.c:57-65`.
- The final Q6 accumulation replaces low `VADDC` plus saturating high `VADD` with modular high/low `VADDC`, captures the low carry through `VADD` on a zero vector, then adds it into the high half (`:705-726`). Dot reconstruction, zero-point correction, scale multiply, output layout, command ABI, and Run path are otherwise unchanged.
- The new instructions touch the named scale slots (`GV_CACHE_META` for K<=8; `GV_M0` for wider K), existing sums/output slots, and the documented `GV_PARAM+12` cursor. `$v06/$v13/$v14` are vector registers, not extra DMEM slots. Existing `lhu t7,0(t4)` remains an in-DMEM read of the last unused scale word.

The target shapes have K=2, 8, and 16. K=2 and 8 fit the C80..CBF 64-byte scale window; K=16 uses 128 bytes in the 080..27F wide scale window. All are within the stated K<=64 limit. This is a static layout check only.

## Host checks and build attempt

The provided Sol oracle compiled with `cc -std=c11 -O2 -Wall -Wextra -Werror` and passed: cancellation case, five shape families x3, exhaustive 16x7x11 boundary combinations, 70,528 matching row results, zero modeled saturation events. The analytic scheduler reported 223 expanded instructions, 209 issue cycles, 24 pairs, and 10 dependency stalls; it is not hardware timing.

The first full-decoder build exposed a path-with-spaces failure. Both builders now preserve the existing no-space toolchain symlink and pass relative project/toolchain paths to `make`; scratch staging lives under `/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/` as required. Create-only failed attempts remain preserved at `full_decoder_sol5/` and `full_decoder_sol5_retry1/`.

Four ROMs were built with libdragon and the same model/prompt or weight/bank inputs within each A/B pair. `cmp` confirmed identical full-decoder `expected.json` files and identical wide-gate `expected.json` plus all four asset hashes. Independent `zhash` results:

| Variant | ROM | zhash SHA-256 |
|---|---|---|
| Full decoder SOL5 | `full_decoder_sol5_retry2/e2e_decoder_v1.z64` | `bfd8db9f12c7b479c36ae1b695793ddf67cc062c2f2fe1596f1c5bea2bf3ec5a` |
| Full decoder SOL6 | `full_decoder_sol6/e2e_decoder_v1.z64` | `2b833e7bc991860787bde76ac292a3a459ecf51975d98efbf11cad7fdf651898` |
| Wide streamed gate SOL5 | `wide_gate_sol5/e2e_decoder_v1.z64` | `c2d6ad0a8c2cc285e683fd274c192b4583c09e379ff8b8452fe3db19744a1e39` |
| Wide streamed gate SOL6 | `wide_gate_sol6/e2e_decoder_v1.z64` | `7ba545763f0a290f6ff737249eaf7da494cd267ee5e09e885d0f654ea4b7a910` |

The narrow SOL5 host verifier suite passed **29/29** tests. Sol's standalone C oracle passed the cancellation case, five shape families x3, and exhaustive 16x7x11 boundaries: **70,528** matching rows and **0** modeled saturation events. Both SOL6 ROMs compiled the changed RSP overlay; this is build evidence, not a runtime numerical check. No physical or emulator execution was performed.

## Requested console A/B run

No physical command was run. The console is owned by the Co-design Lead. The existing `scripts/run_sol5_pipeline_v1_physical.py` accepts both build manifests and dispatches the correct strict verifier. From the repository root, these commands alternate each pair five times; the two members of each pair embed the same data as verified above. Output directories are create-only. Run them only in the later console window:

```sh
for trial in 1 2 3 4 5; do
  python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5_retry2' --output "/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/ab_runs/full_decoder_${trial}_sol5"
  python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol6' --output "/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/ab_runs/full_decoder_${trial}_sol6"
done

for trial in 1 2 3 4 5; do
  python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/wide_gate_sol5' --output "/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/ab_runs/wide_gate_${trial}_sol5"
  python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/wide_gate_sol6' --output "/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/ab_runs/wide_gate_${trial}_sol6"
done
```

## Pre-registered predictions (copied verbatim)

Prediction | SOL6 MMAC/s | Range | Basis
---|---:|---:|---
512x512 | **122.5** | 114..135 | 8 groups, contiguous DMA offset by modular carry
1024x512 | **123.0** | 114..135 | same group count, more chunks
512x1024 | **122.0** | 112..134 | 16 groups, RDRAM/PI pressure uncertain
8192x128 | **121.5** | 113..134 | only 2 groups, contiguous scales may not compensate carry

## Commit

The receipt, optional variant, and build support are committed with explicit pathspecs; no physical files, generated ROMs, or unrelated work are included.
