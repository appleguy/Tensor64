# SOL8: bit-exact CPU-side SOL5 decoder optimization plan
2026-10-20, first turn (read + plan + HOST baseline-oracle gate)
Evidence classes in this document: MEASURED-PHYS = historical strict SC64 captures;
HOST = source/manifest/oracle inspection or local tests; ANALYTIC = inference or proposal.

## Scope and unchanged contracts

Primary portfolio **Lane H**. Goal is <=394.7 ms/token (>=10% faster than
438.52 ms/token) on the **same VI-off, full-context 128-token** decoder ROM
lineage, preserving every one of five baseline `ids`, `tokens`, and
`logit_crc32` lists. Absolute floor is **at least** the ~246.2 ms of
serialized RSP GEMV body plus head on the baseline; CPU work may overlap
the RSP, so adding all per-stage costs is not a valid lower-bound method.

The numerical reference is
`/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json`,
SHA256 `d3d52fa409aa4a5458c5e840035591005a85433ccb85a5383d5d44432ce12407`,
source `8e7337057853f83fef50a248f608a7dc95309652`, weight blob
`99a304bfb8e754e73850210db0e5c908e8aa7723060906db176432be27c6b150`.
HOST comparison of the reference and the existing VI-off control oracle:
full JSON equality, five prompts with 128 ids + 1 token + 1 logit CRC each.
`check_oracle.py` tests 5/5 HOST PASS. This does **not** verify any SOL8
candidate yet.

Original VI-off ROM: SHA256
`db173eeed2b236aa972f57b6407501feaec23b5d5399d957272521caf51a6df8`.
Existing independent MEASURED-PHYS sessions:
`Tensor64-Private/working/vi_mode_ab_v2/run_r1_mode_1/strict.json`
and `run_r2_mode_1/strict.json`, both `accepted_bit_exact`,
438.5220565 and 438.5139755 ms/token. Console SC64A9NQ69.
These captures predate SOL8; never relabel them as a SOL8 measurement.

## Findings from current source and prior evidence

- `scripts/build_sol5_pipeline_v1.py` creates source from **pinned git
  8e73370**, not the live `e2e_core.c`; it invokes both a *separate* HOST
  `reference_core.c` and a `profile_core()` instrumented ROM core.
  A SOL8 extension must inject the **same bit-exact arithmetic change into
  both copies**, with the diff, source SHA, and output independently checked.
  The existing builder has no arbitrary custom core CLI. Do not edit it or
  shared `sol5_pipeline_v1/` or `e2e_decoder_v1/`. Put any copied/wrapped
  builder, source transform and backend adapters **only** under
  `benchmarks/n64/sol8_cpu/`.
- The kernel source is likewise pinned by default. `--kernel-source working`
  is not an acceptable way to acquire a SOL8-only diff while agents own the
  live kernels. Stage pinned copies and patch **only** local build snapshots.
  No `--oracle-cache` when changing numerical source; regenerate and compare.
- `benchmarks/n64/e2e_decoder_v1/e2e_core.c`:
  `attention()` runs 8 softmax-head loops per transformer step; `e_step()`
  performs 3 layers x 4 loops (12 steps), with RoPE/KV writes limited to
  the first loop and a tied 8192x512 output head.
  `S_NORM` already invokes fused `t64_norm_quant`, which makes a norm
  variance pass, a max-absolute pass, then a quantization pass.
  `t64_quantize_act` and the attention code invoke `lrintf` per element.
  `S_ACT` includes SwiGLU and two residual adds, so its whole-stage
  cycles per *SwiGLU element* cannot be inferred without subtraction.
- `benchmarks/n64/w7_overlap_v1/w7_pipe.h` provides P1 head pipeline and
  P2 four 256-row FFN gate/up chunks. Prior **MEASURED-PHYS** X5 probe:
  control 429.6; P1 423.7 (-5.9); P2 397.5 (-32.1);
  P6 391.0 (-38.6) ms/token, independent strict verification
  (`docs/research_notes/2026-10-20_w7_overlap_results_v1.md`).
  This is another ROM layout and schedule: **not** a measured SOL8 gain.
  The P3 CPU-share regression (+217.3 ms) rules it out.
- An 832-byte layout shift produced **MEASURED-PHYS** +19.70 ms/token
  entirely from layout (act +9.38, asoft +9.97), and SOL6 code was itself
  only +2.14 ms/token at matched layout
  (`docs/research_notes/2026-10-20_sol6_gemv_ab_results_v1.md`).
  Thus a raw A/B improvement without a matched control is not a win.
- RSP alternatives for softmax, norm and activation lost in prior
  **MEASURED-PHYS** SOL5 runs (see
  `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`).
  SOL8 retains the existing RSP GEMV arithmetic, and does not resample those
  failed alternatives.

## Work units (each ends with a small scoped commit)

1. **This unit: read/plan + HOST baseline oracle gate**. Preserve unrelated
   tracked/untracked changes, confirm main-only guard, baseline digests, source
   boundaries and W7 P6 applicability. No console reservation or ROM run.
2. **HOST candidate implementation**. Stage an isolated pinned-source
   builder adapter (in SOL8 directory), beginning with W7 P6 schedule
   migration. Preserve integer GEMV, FP32 operation order, round mode and
   cache flush/wait requirements; independently test host callbacks and
   validate candidate host `expected.json` against the immutable five-prompt
   reference via `check_oracle.py`. Use `-O2 -fno-fast-math
   -ffp-contract=off`. Fail closed on source substitution count mismatch.
   Record complete source/ROM/ELF and private-fixture hashes.
3. **Freeze candidate-1 prediction before SC64** in a separate committed
   `sol8_predictions_*.md`: whole-token point + 80% interval, per-stage
   expected deltas **including CPU per-call scheduling overhead**, and a
   falsifiable layout-adjustment estimate. Existing W7 P6 -38.6 ms serves as
   a prior, *not* a prediction for SOL8 (different 429.6 vs 438.5 baseline).
4. **Physical A/B**. Build candidate and VI-off same-lineage control with
   `--vi-mode-word` / `patch_sol5_vi_mode_variants.py`. Run a
   layout-matched control created by `--layout-pad`; tune text/rodata/data/bss
   pads to match the candidate's hot-function addresses, _gp, bss and heap
   placement where representable; publish remaining alignment deltas.
   Audit call edges with `scripts/audit_icache_hotset.py`.
   If padding cannot adequately control hot-layout effects, explicitly
   declare attribution unresolved and do not claim a layout-controlled gain.
   Alternate 3 candidate and 3 control locked physical sessions, >=60 s
   global gap, <=12 sessions this turn, strict `accepted_bit_exact`
   on **every** run; preserve failed sessions as evidence.
5. **Second CPU increment**. Prioritize source- or stage-isolated softmax
   loops, quantization or activation using measured attribution; a
   software `lrintf` replacement must be proven identical for the active
   FCSR mode and domain, including NaN/overflow policy. Do not assume a
   C cast is equivalent to `lrintf`. Repeat independent HOST equality,
   committed predictions, matched-layout 3x3 A/B, stage and cycle/element
   accounting. Avoid changed-contract fixed-point approximation.
6. **Stop rule** after two increments: cumulative layout-controlled whole
   token gain <3% => stop; 3-10% => exactly one targeted increment;
   >10% => continue toward the measured floor. Final retrospective with
   raw and controlled deltas, bit-exactness, new bound and generalization
   limits.

## Physical protocol / resource isolation

Before every repository unit run `scripts/check_upstream_main_only.sh`,
preserve other agents' paths/index, and commit only SOL8 paths via
`git add -- <explicit-paths>` + `git commit -- <explicit-paths>`.
Do not create worktrees, touch model/GPU jobs or stop any service.
Keep executable build scratch under
`/Volumes/NVM/AI Agent Runtime/tmp/sol8/` and raw records exclusively
under `/Volumes/NVM/Tensor64-Private/working/sol8_cpu/`.

Only use SC64 inside `sc64_session`. Reserve via
`python3 scripts/sc64_reserve.py reserve --who sol8 --minutes 60`
before a batch, release `--who sol8` even on failure, and impose >=60 s
**between all SC64 sessions** (not merely the sessions of one arm).
The standard physical runner owns the lock through capture and strict
verification. Run no alternate serial/ping tool outside a session. If a
guest crashes or AUX fails, stop without retry or manual unplanned reset.
Preserve raw captures and terminal receipt, ensure safe park/lock release.

## Accounting contract

For changed CPU stage `s` record, for *each individual physical session*,
`cycles_per_element = stage_ms_per_decode_token * 93750 / counted_elements`
using 93.75 MHz VR4300 CPU cycles and the exact exercised call/element
count; include command setup, cache ops, fences and waits in the
appropriate stage. Label stage averages as `MEASURED-PHYS`, host tests as
`HOST`, predictions as `ANALYTIC`. For concurrently scheduled stages,
the sum of stage timers is **not** the new wall-token time.
Elements must be defined explicitly (e.g. softmax head-timestep, not
a mere `for` iteration); preserve the 128-context, 12-step shape
and track scheduling overlap as a separate term.
