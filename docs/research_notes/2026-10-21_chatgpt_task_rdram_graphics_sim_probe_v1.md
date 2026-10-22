# RDRAM contention SIM + graphics-interleave probe ROM, iterated on the physical console
class: repo-work
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
decision: Which of the owner's graphics loads cost nothing on the CDB3 LM token (hidden under PI-bound phases), the framebuffer placement and VI/RI settings that minimise the tax, onboard vs Expansion Pak. t64-codesign reviews and merges the module into codesign/tools and records the console-graded results in the ledger.

Owner (verbatim): "I'd also like to start understanding how we can do at least some minimal graphics work interleaving, which of
course competes with RDRAM, but first want to find the most aggressive timings for it (on both Expansion Pak and onboard)". Loads
the owner chose: "Token text console", "Lower-res / VI-off windows", "Small animated visual", "Some kind of very small visual, can be
updated between tokens, even just as a loading indicator, or some kind of cheap fading effect to add new tokens". Constraint: one
16-bit framebuffer, no double/triple buffers, no Z buffer unless your numbers justify one. Owner rule: times come from simulator
code that we run, grounded by physical probes; no time estimates in prose.

## Inputs (MEASURED-PHYS unless marked)
- RDRAM: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` (B-P1/B-P2: geometry, VI-active vs blanked, SP DMA, fills),
  `2026-10-21_rdram_ras_physical_results_v1.md` (R-P3: RAS fields, no latency lever), probe ROMs `benchmarks/n64/rdram_geometry_probe/`,
  `benchmarks/n64/rdram_ras_probe/`.
- LM token: `2026-10-21_sol11_engram_real_physical_results_v1.md` (CDB3 g5l2 950.99 ms with today's 256x240x16 single FB),
  `2026-10-21_cdb3_rdram_map_v1.md` (RDRAM map), runtime `benchmarks/n64/heldout_x5_v6/`, builder `scripts/build_heldout_x5_v6.py`,
  runner `scripts/run_heldout_x5_v6_physical.py`, verifier `experiments/t64_quality/verify_heldout_x5_v6.py`.
- Existing SIM: `codesign/tools/recalibrated_simulator_v2.py`, `x5v6_phase_model_v3.py`. Console rules: `AGENTS.md` SC64 section,
  `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`; every ROM main() starts with `t64_crash_recovery_install();`.

## Task
1. `codesign/tools/rdram_contention_sim_v1.py` (stdlib) + tests: masters CPU uncached / cached fill / SP DMA / PI DMA write / VI
   scanout (width, bpp, AA mode, active lines) / CPU or RDP FB writes / refresh; per-device per-bank open rows; RI fixed miss wait;
   arbitration. `calibrate()` vs the measured numbers. Before fitting, declare in a committed file which >= 30% of the measured
   cases are held out, and report them after the fit.
2. `graphics_interleave()`: 2-3 configurations per owner load, onboard vs Pak placement, the ms/token change of the CDB3 token, and
   which loads hide under PI-bound phases and why. Expose VI/RI settings as parameters ("most aggressive timings").
3. Freeze predictions = module output for the probe and for the CDB3 token with the display disabled (VI blanked), commit with
   sha256 in the message BEFORE any console session.
4. Probe ROM `benchmarks/n64/graphics_interleave_probe/` (<= 20 cases: the 4 loads x placement, plus each module parameter it pins)
   + host verifier + tests; and the CDB3 g5l2 token with the display off (builder flag or minimal change, sd8_hold builds unchanged).
5. Console, per session: `python3 scripts/sc64_reserve.py status` (never take it while another reservation or lock holder
   exists), `reserve --who chatgpt-graphics --minutes 45`, run inside `sc64_session` (scripts/sc64_lock.py, parks on exit),
   `release --who chatgpt-graphics`. Stop at the first failure and diagnose. Captures under
   `/Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/<UTC stamp>/`.
6. Iterate: a new module version or ROM gets new frozen predictions (new file, never edit an old one) before its sessions.

## Definition of done
Module + tests pass; probe ROM strict-verified on the console; results note
`docs/research_notes/2026-10-22_graphics_interleave_physical_results_v1.md` with each case measured (MEASURED-PHYS) vs the frozen
SIM, held-out residuals, the VI tax inside 950.99 ms, recommended placement and settings; final answer lists commits and what is left.

## Never touch
The canonical checkout; git push; other branches; existing captures of other runs; WRX80; `docs/research_notes/glm_ds_prompts_20261021/`
and `/Volumes/NVM/AI Agent Runtime/benchmarks/` (model-comparison prompts, answers and grading; do not open); RI/RDRAM timing
registers outside your probe ROM. If the console stops responding, stop and report: the owner does physical resets.
