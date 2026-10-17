# Flash handoff: N64 SD measurement, then a read-only RSP audit (2026-10-17)

The owner assigned this work to Gemini Flash 3.8 because Argon is quota-blocked. The coordinator reviews everything before it is adopted.

## Read first
- `~/.claude/skills/z-agent-tensor64-hil/SKILL.md` and its references (the rules are mandatory).
- The cursor Review Index: `docs/research_notes/2026-10-13_principal_architect_cursor.md`.
- `docs/research_notes/2026-10-16_engram_capacity_recommendation_v1.md` (v1.1, eef580e): its SD numbers are ANALYTIC/UNMEASURED.
- `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.

## Task 1: measure MicroSD on the real N64 (console use is approved)
- Every SC64 operation goes through `sc64_session` (`/tmp/tensor64-sc64-supervisor.lock`). If the lock is held, wait; never break it. Benchmark ROMs call `t64_crash_recovery_install();` first in `main()`.
- Measure:
  - (a) Uncontended SD sector read latency and throughput, for sector-aligned batches covering the Engram lookups (34 B INT4 rows).
  - (b) The same reads overlapped with streamed-FFN cartridge PI DMA, to get the ms/token added for H = 32/37/101 lookups per token.
- Do at least 3 repeats and report the spread.
- **A timing counts as MEASURED-PHYS only if it was captured on the physical console with a strict-verifier receipt.** Emulator or simulator numbers must be labelled SIMULATED. Mislabelling them is the main failure we check for.
- Record the ROM SHA, exact command, receipts path and run count in `docs/research_notes/2026-10-17_sd_measured_v1.md`.
- Don't edit the Engram memo; the coordinator integrates the results.
- Marker in the cursor State list: `- FLASH_SD_MEASURED_DONE <UTC> <commit> — <one line>`, or `FLASH_SD_MEASURED_PROGRESS` if you're interrupted.

## Task 2: RSP microcode optimization audit (read-only; no ucode edits, no hardware)
- Codex SOL5 work may be active on these files, so do not edit them.
- Scope: whichever RSP sources the promoted SOL5 library actually links. Verify this from the build; candidates are `benchmarks/n64/rsp/rsp_gemv_i4*.S`, `benchmarks/n64/kernels/rsp_scaled_i4.S` and `rsp_attention_kv.S`.
- Write `docs/research_notes/2026-10-17_rsp_ucode_audit_v1.md`: at most 8 ranked opportunities, covering VU stalls/hazards, DMEM/IMEM layout, DMA double-buffering/setup, the dequant inner loop, and redundant loads/stores. For each give the exact file:lines, the reason, cycles/token saved (ANALYTIC unless you ran the cycle model) and the bit-exactness risk.
- Propose the top 1–2 as hardware experiments (patch sketch + build/run command) for the coordinator to approve. Do not run them.
- Marker: `- FLASH_RSP_AUDIT_DONE <UTC> <commit> — <one line>`.

## Rules
- Work on `main` behind `scripts/check_upstream_main_only.sh`, with short scoped commits that contain only your files. Never stage `training_material/sources/nintendo_power/`, the G3 SRAM verifier files or other agents' dirty files.
- No model names in commit messages. WRX80 is offline; don't depend on it.
