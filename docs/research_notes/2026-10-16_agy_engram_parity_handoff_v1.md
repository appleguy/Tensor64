# agy handoff: Engram v2 logit-CRC parity root cause (2026-10-16)

Owner-approved, medium-sized, host-only. The repo is `/Volumes/NVM/AI Coding Projects/Tensor64`; work on `main`.

## Problem
The GEMINI_ENGRAM2 hardware run `Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/e2e_strict.json` reports `NUMERIC_MISMATCH_vs_simulator`. The logit CRC fails on 2 of 5 prompts (the "nintendo" and "water" prompts); the other 3 match bit-exactly. Speed is fine: Engram costs +8.1 ms/token. INT4-table Engram must not be adopted until hardware and the simulator agree bit-exactly.

## Task
1. Reproduce on the host: run the bit-exact host simulator for all 5 prompts and compare against the saved hardware outputs. Find the first diverging token and position, then the first diverging intermediate (Engram row fetch, dequant, gate, add, or a downstream layer).
2. Root-cause it. Candidate causes: hash-bucket collisions or overflow in the 2/3-gram hash, row padding or alignment (rows were padded to 80 B after the 66-byte data_cache_hit_invalidate assert), DMA or cache coherence on prefetched rows (stale lines), Q-format rounding or saturation in engram_dequantize_row, and n-gram window state across prompt boundaries.
3. Fix it in the ROM path or the simulator, whichever is wrong. Add a host regression test that fails before the fix and passes after.
4. Build a ROM candidate. Do **not** run it on the N64: Sol owns the console session. Record the ROM SHA and exact run command so the coordinator can run the physical strict verify.

## Rules
- Don't touch files you didn't create or edit for this task. Stage only your own files. Never stage `training_material/sources/nintendo_power/` or the G3 SRAM verifier files.
- Short scoped commits to main, with no model names in commit messages.
- Report measured, simulated and analytic numbers separately.

## Done
Write `docs/research_notes/2026-10-16_engram_parity_root_cause_v1.md` with the root cause, evidence (file paths, first-diverging values), fix, test and ROM SHA. Then append one line to the State list in `docs/research_notes/2026-10-13_principal_architect_cursor.md`:
`- GEMINI_ENGRAM3_DONE <UTC time> <commit> — <one-line result>`
If you run out of usage, write `GEMINI_ENGRAM3_PROGRESS` with where you stopped instead.
