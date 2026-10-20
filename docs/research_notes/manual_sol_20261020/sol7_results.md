# SOL7 RSP INT4 GEMV: evidence ledger and results

**Date:** 2026-10-20 (US Pacific)
**Lane:** H (Hardware & Execution)
**Status:** Phase 1/6: source reconnaissance. No SOL7 overlay built; no SOL7 host numerical test; no SOL7 console run.
**Owner scope:** `benchmarks/n64/sol7_gemv/` and **new** files in `docs/research_notes/manual_sol_20261020/` only.

## Rules verified (HOST, source review)

Read repository `AGENTS.md`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/REPOSITORY_WORKFLOW.md`, portfolio lane and current execution notes, physical-evidence/codesign-provenance/n64-reference-research skills, z-agent HIL skill, and local n64-research corpus routing/RSP/bit-exact skill. Local n64-research source files must never be copied into this Git repository.

- **HOST:** `./scripts/check_upstream_main_only.sh` passed before repository inspection. Branch `main`, remote `origin/main`. Other agents have changed HEAD during this review; refresh the guard before each new unit and before commits.
- **HOST:** The checkout contains other agents' modified/untracked files; do not stage, reset, reformat, or remove them. SOL6 is being developed in SOL5-owned paths by a separate worker. Do not touch `sol5_pipeline_v1/`, `w7_overlap_v1/`, `scripts/sc64_lock.py`, or any existing files in `manual_sol_20261020/`.
- **HOST:** No physical console access, AUX/serial, or RSPQ command was attempted during this phase. Future exclusive access must use `sc64_session`, hold <=15 minutes; first executable statement in ROM `main()` is `t64_crash_recovery_install()`. Any console hang/failed AUX response ends testing without a retry.
- **HOST:** Private raw physical captures belong at `/Volumes/NVM/Tensor64-Private/working/sol7_gemv/`; all scratch at `/Volumes/NVM/AI Agent Runtime/tmp/sol7/`. Never commit raw captures.

## Baseline and architectural accounting

- **MEASURED-PHYS (prior SOL5, not this phase):** 120.662 MMAC/s GEMV body; 121.866 MMAC/s LM head. Provenance: `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` and `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`. These are baseline console results, not SOL7 results.
- **ANALYTIC:** At 62.5 MHz RSP, 120.662 MMAC/s implies 0.518 RSP-clock-equivalent cycles/MAC and approximately 265.2 equivalent cycles per 8-row x 64-column tile (512 MACs). One eight-lane MAC issued each cycle would be 500 MMAC/s, an **issue ceiling**, not achieved throughput.
- **HOST (source inspection):** `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` contains `unpack_preloaded`, using `vand` / `vmudl` on preloaded INT4 words; a tile executes 4 such expansions followed by 64 signed vector MAC operations across the 64 input columns. `ScaledGemv_Batch` DMA-double-buffers 1,024-byte weight slabs `GV_W0/GV_W1`, and uses a strided 2D scale DMA followed by per-group scale loads and a 48-bit vector-accumulator extraction/scale epilogue.
- **ANALYTIC:** Existing source-count accounting in the 2026-10-19 ceiling report estimates 0.434 serialized issue cycles/MAC plus an unresolved 0.084 cycles/MAC. The difference can mix SU/VU overlap, load stalls, scalar control, DMA queue timing and completion boundaries. It must **not** all be called DMA wait.
- **ANALYTIC:** 1.5x the reported SOL5 body throughput requires >=180.993 MMAC/s, or <=176.8 equivalent RSP cycles per 512-MAC tile including all overhead. Pure nibble expansion (4 x 24 VU ops) plus 64 vector MAC instructions already requires ~160 VU issues per tile in the existing scheme (not counting scale, reduction or store). Thus *keeping the existing nibble-unpack instruction count cannot realistically deliver 1.5x*: most other VU operations would have <17 cycles of budget. This is a **conditional bound**, not a bound on all legal alternative packings.
- **MEASURED-PHYS (historical separate rev4 probe):** Prior SP-in completion-accounted 1,024-byte DMA was roughly 36–39 MB/s; 2,048-byte about 65–66 MB/s. Those figures are not bus-occupancy measurements nor an observed wait of this kernel (see 2026-10-19 ceiling report).

## Candidate design gates for phase 2

1. **ANALYTIC proposal:** Test alternative medium layouts permitting direct packed-byte RSP vector loads (`LPV`/`LUV`/`LHV`/`LFV`), but first determine precisely the element expansion, endianness, and whether each input nibble can be sign-corrected without preserving a 24-op/16-column unpack. No speed claim until an instruction-level derivation and host oracle exist.
2. **ANALYTIC proposal:** A secondary control keeps SOL5 packing but instruments commands/DMA waits/loop timing, preserving output and capturing RSPQ boundary costs. Never conflate a host cycle timer with an actual independent RSP issue counter.
3. **HOST requirement:** Repacker must preserve exactly four weight bits/weight and current scale overhead, and preserve the signed-INT4, floor-toward-minus-infinity product per 8x64 tile before accumulating into signed int32.
4. **HOST requirement:** Implement guest-side vector/accumulator tests and independent host reference before touching console. For all measurements record hashes, build flags, actual console status, capture paths, timestamp and reproducible parameters.

## Frozen predictions

**PHASE-1 HISTORICAL STATUS (superseded by Phase 2 below):** No SOL7 MMAC/s estimates appeared in the reconnaissance commit. The next phase will commit the four shape-specific SOL7 predictions plus ranges **before any console access**. Existing SOL6 predictions are for a different kernel and may not be reused as SOL7 predictions. Quote the prediction commit SHA in the eventual physical results.

## Next increment

Phase 2: choose a concrete packing and vector instruction sequence; produce a cycle-indexed, risk-ranked inner-loop schedule; design discriminating micro-tests for vector load semantics and hazards; preregister 512x512, 1024x512, 512x1024 and 8192x128 MMAC/s ranges and commit that prediction before phase 5 console A/B.

## Source locators (no local-only source bytes reproduced)

- Primary RSP behavior: local-only `/Volumes/NVM/n64-research/n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md` (SGI/Nintendo *RSP Programmer's Guide* revision/section locators), and corpus `skills/n64-rsp-and-sp-dma/SKILL.md`; resolve precise pages against microcode decisions in phase 2.
- libdragon RSPQ/DMA source: local-only `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/LIBDRAGON_TECHNICAL_INDEX.md` and pinned libdragon snapshot paths therein; verify against the installed toolchain.
- Current benchmark contract: `docs/research_notes/manual_sol_20261020/rsp_int4_gemv_brief_v1.md`.
- Existing RSP source: `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` (Batch command and `unpack_preloaded`).
- Prior physical baseline and accounting: `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`, `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`.

**Evidence legend:** MEASURED-PHYS means previously measured on the physical console with existing provenance; HOST means host/tool/source inspection done in this phase; ANALYTIC means calculated or proposed without physical verification.

## Phase 2/6: SOL7 packed-byte affine design and pre-registered forecast

**HOST:** New files under `benchmarks/n64/sol7_gemv/` implement a reversible-layout check (`sol7_layout.c/.h`), independent signed48 arithmetic/C reference comparison (`sol7_host_test.c`), and generated full per-cycle SU/VU issue hypothesis (`sol7_schedule.py` and `sol7_issue_schedule.csv`). Detailed primary-source register conventions, conversion identity, numerical boundaries and remaining hazards are in `SOL7_DESIGN_AND_PREDICTIONS.md`.

**HOST:** `cc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined` ran successfully on the Mac Pro. It checked 1,232 exhaustive same-code cases at 32 rows, 15 randomized shape trials across all five shapes, 70,528 total row results, **plus 137,984 exhaustively varied two-code/two-activation/scale combinations**. No sanitizer findings; guest RSP arithmetic has not been executed.

**ANALYTIC prediction freeze, prior to any SOL7 physical run:** 512x512 **135.0 MMAC/s [112,157]**; 1024x512 **136.2 [113,158]**; 512x1024 **132.8 [110,155]**; 8192x128 **137.9 [114,159]**. Same weights-only 4-bit storage contract. The optimistic schedule requires 200 RSP issue cycles per 8x64 tile before residual command and DMA costs; therefore this *candidate* is not expected to meet 1.5x. These are frozen predictions, not measured data. See the dedicated design note for risk and static schedule.

**MEASURED-PHYS:** No SOL7 measurements exist as of this phase. Console/SC64 lock not acquired, and no guest ROM built. The prediction-freeze Git SHA will be identified on the next physical-results entry before comparing any console metrics.

**NEXT:** Implement libdragon rspq overlay and adapter only inside `benchmarks/n64/sol7_gemv/`, then build and independently verify the generated guest numerical output before any physical timing. Do not disturb SOL5/SOL6 owners or another SC64 owner.
