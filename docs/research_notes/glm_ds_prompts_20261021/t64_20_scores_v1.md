# t64_20 RDRAM contention + graphics SIM: scores (grading file `t64_20_grading_v1.md`, frozen 508c800 before any answer)

## glm-5.3-flash (WRX80 3090, answer 2026-10-21 15:11 PDT)

Answer: `answers_t64_20_20261021/glm-flash/t64_20_rdram_contention_graphics_sim.md` (4,896 B) in the glm-lead staging dir
`/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/optimization-staging/full-batch-bench-20261019/`.
Run: effort medium, answer cap 8192 tokens, 668.9 s, 2.88 tok/s decode (`run_meta.json`).

Result: **NOT GRADABLE, truncated**. The text is the model's planning prose only; it stops mid-sentence while fitting the PI DMA
intercept and contains no `rdram_contention_sim.py`, no `calibrate()` and no `graphics_interleave()`. G1 0/13, G2 0/6, G3 none
(no module to freeze predictions from), G4 not judged. Not a model-quality verdict: the 8192-token cap ends the answer before code.

Its plan, recorded for whoever re-runs it: VI scanout tax split as ~+6.6 ns per access everywhere (bandwidth share) plus ~+21 ns
when the access hits the framebuffer's bank (row conflict), which is the mechanism split G2 asks for; PI DMA fitted as a per-KiB
slope (69.2 us/KiB from 64 vs 16 KiB) plus an intercept.

Next: re-run with an answer cap of at least 32k tokens (or a low thinking budget), on GLM Flash or another model; the grading file
stays frozen.

## glm-5.3-flash re-run, effort low, cap 32k (WRX80 3090, finished ~18:15 PDT; scored 2026-10-21 23:0x PDT)

Answer: `answers_t64_20_20261021/glm-flash/t64_20_glm_flash_effort_low_RECONSTRUCTED.md` (73,416 B, sha256 62360f5d...). The client
crashed at save, so glm-lead rebuilt the text from the pane transcript by deleting `[stats]` lines (`run_meta.json`). The file is
reasoning + answer concatenated; only the final fenced block (offset 49,023-71,840, 405 lines) and the 130 words after it were
extracted, by script (`experiments/t64_quality/glm_ds_grading/extract_final_block_v1.py`); the text was not read. Code run only in the
Claude scratchpad, never from the staging dir.

- **As delivered: does not compile** (SyntaxError line 41). Cause: harness, not model: 7 places where a deleted stats line had
  joined two code lines. **Newline-only repair** (`newline_repair_v1.py`: inserts `\n` only; checked that the repaired text minus
  newlines equals the original minus newlines; splits at lines 39, 69, 72, 133, 151, 237, 264, each at an obvious line boundary,
  log `repair_splits.json` sha 85c62a69...). Module sha256: extracted c764bf1f..., repaired f84026ce...
- **G1 calibration: 11/13.** `calibrate()` prints 12 of the 13 given numbers within +-3% (max 0.60%, PI 4 KiB); C1-C11 pass.
  C12/C13 (R-P3 chip 2 hit 345.86 / miss 426.75) are not reproduced (no per-device case). Every printed fit is a parameter set
  equal to the measurement, so G1 says little. Defect: `sp_dma_mb_per_s_equiv` prints 297053.2 vs 304.0 (units bug).
- **G2 held out: 0/6, NOT RUNNABLE.** `predict()` raises on every schedule I wrote from the probe definitions (script
  `grade_t64_20_g2_v1.py`, outputs `g2_g3_outputs.json` sha de0c8c2a...): `NameError: hit` (the hit/miss constants are local to
  `calibrate()`) for all CPU-uncached cases (H1, H5) and `ValueError: max() arg is an empty sequence` (horizon computed only from
  PI streams) for every schedule without a PI write (H2, H3, H4, H6). These are model bugs; my repair touched none of these lines.
  Also missing from the design: no address or device field for fills / SP DMA (no d0 vs d1 split for H2/H4), no stride or row-miss
  pattern for fills (H3), no per-transfer SP DMA cost (H6 4 KiB).
- **G3 (frozen now, before any console run).** `graphics_interleave()` raises `TypeError` (`_work_words()` returns the whole dict),
  so H8 has no per-load predictions. `token_ms()` runs: **H7 prediction = CDB3 VI-blanked token 950.99 ms, VI scanout tax
  0.000 ms** (the VI and refresh streams fit into the 35% RI gaps of the cart-limited PI stream, `pi_ri_duty` 0.65, an unmeasured
  parameter). SIM (this module), frozen in this commit.
- **G4 (one model so far, not ranked):** the mechanism split is right (FB-bank row conflict 27.6 ns/word plus all-device bandwidth
  6.5 ns/word, `vi_tax_mechanism: both`). Placement advice "device 3 bank 1" (free heap tail) comes from a wrong rule: the module
  keys conflicts on global address bit 20, ignoring the device, while the given facts say one open row per bank per device.
  `aggressive_timings()` exposes VI lines/width/bpp/AA, HSYNC, RI refresh delays and refresh exec as parameters, each mapped to a
  probe (P1-P13).

Verdict: **graded, low.** It has the right mechanism but is not runnable on held-out schedules, and the graphics API crashes.
It is a useful skeleton for the RDRAM contention SIM (owner 13:4x/13:5x), not a calibrated model.

## glm-5.3-flash, effort medium, cap 32k (finished 16:05:49 PDT; shared engine)

`answers_t64_20_20261021/glm-flash-other-poster-1605/t64_20_rdram_contention_graphics_sim.md` = `glm-flash/t64_20_rdram_contention_graphics_sim.md`
(identical, 12,244 B, sha256 33b34611...). **NOT GRADABLE: no module.** One 9-line code block with no function, no
`calibrate()`, no final JSON line (structure check `answer_structure_v1.py`, text not read). ~1,339 s request at 2.95 tok/s.

## DeepSeek V4.1 Flash: no answer yet (no run in `answers_t64_20_20261021/`).

## Provenance (added 2026-10-21 23:2x PDT)
- Scores above (low-effort re-run, medium run, DS no-run) committed in **65b6b6e**; grading file frozen in **508c800** before any
  answer (SHA256SUMS check OK at scoring time); earlier 8k-cap score in 02ceecd.
- Labels: every measured reference in G1/G2 is MEASURED-PHYS (B-P2 v2 / R-P3 captures named in the grading file); every model
  number is SIM (the module's own output); the SDRAM/route remarks are ANALYTIC.
- "G2 0/6, NOT RUNNABLE" = the goal's "not gradable (unrunnable)" case: the module's own `predict()` raised on every held-out schedule.
- H7 (SIM 950.99 ms VI-blanked, tax 0.000 ms) was frozen in 65b6b6e before any VI-blanked CDB3 console run; G3 is scored when that
  run lands (ChatGPT job 232a builds it).
