# SOL10 v2 SD schedule: port, build, and run it on the physical console until strict PASS (g3l2, g4l2, then g5l2)
class: repo-work
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
decision: Whether moving the 8 Engram SD reads into the measured idle gap after the held PI load hides them on PI-bound shapes. t64-codesign reviews your commits, merges them, grades the fresh3 t64_18 model answers against your strict-PASS measurement, and updates the CDB3 cost and the SIM.

Owner 2026-10-21 23:0x PDT (selector, verbatim description): "Its 11:34 AM schedule patch, never built: the thread applies it in a
worktree, builds g3l2/g4l2 ROMs and iterates on the console under sc64_session with the strict verifier until strict PASS.
Predictions are frozen before the first session. I review the diff before merge."

## Inputs
- Your earlier delivery (SOL10 v2, zd 20261021-111515-4c6c), in `/Volumes/NVM/AI Agent Runtime/state/zd/20261021-111515-4c6c/`:
  `sol10_v2_report.md`, `sol10_v2_head5958f8a.patch` (made against 5958f8a; main has moved: SOL11 7ff1af4, BRAM 4aebea3/e8f6c31),
  `sol10_v2_predictions_frozen.json` (keep unedited; it is scored as recorded).
- Runtime `benchmarks/n64/heldout_x5_v6/` (x5v6_main.c, x5v6_chain.h, x5v6_ring_sched.h), builder `scripts/build_heldout_x5_v6.py`,
  tests `experiments/t64_quality/test_heldout_x5_v6.py` + `test_heldout_x5_v6_engram_real.py`, verifier
  `experiments/t64_quality/verify_heldout_x5_v6.py`, runner `scripts/run_heldout_x5_v6_physical.py`.
- SIM: `codesign/tools/x5v6_phase_model_v3.py` (+ `test_x5v6_phase_model_v3.py`). Results to compare against:
  `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md` (C4 579.0 / 4x2x2 765.2 ms with the SD read, MEASURED-PHYS),
  `2026-10-21_sd_pi_overlap_physical_results_v1.md`, `2026-10-21_cdb3_sd_bram_physical_results_v1.md` (an outstanding SD read
  stretches a long PI DMA 93.35 -> 171.2 ms: check your schedule never overlaps an SD read with a weight DMA).
- Console rules: `AGENTS.md` (SC64 section), `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`.

## Task
1. Port the patch onto current main in your worktree; keep `sd8_hold` byte-identical (its expected.json unchanged). Commit.
2. Predictions = SIM output only (owner rule: no LLM time estimates). Extend the phase model for the new SD placement if needed, run
   it for g3l2/g4l2 (and g5l2), write `benchmarks/n64/heldout_x5_v6/sol10_v3_sim_predictions.json` (wall ms/token point + 80%
   interval per case, exposed SD wait, ring waits), commit it, and put its sha256 in the commit message BEFORE any console session.
3. Build ROMs (control `p5_sd8_hold_steady` + `p5_sd8_sched_steady` in the same ROM) for g3l2 and g4l2; outputs under
   `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/`; receipts with ROM sha256 and RDRAM high-water.
4. Console: for each session run `python3 scripts/sc64_reserve.py status` (never take the console while another reservation or
   lock holder exists), `python3 scripts/sc64_reserve.py reserve --who chatgpt-sol10 --minutes 45`, then
   `scripts/run_heldout_x5_v6_physical.py` (it wraps sc64_session and parks), then `release --who chatgpt-sol10`. 3 sessions per
   ROM; stop at the first failure and diagnose from the capture. Captures under that working dir `captures/<UTC stamp>/`.
5. If g3l2/g4l2 reach strict PASS 3/3, repeat steps 2-4 for CDB3 g5l2 real Engram (the S1 pick, 950.99 ms MEASURED-PHYS).
6. Iterate: a changed ROM needs new frozen SIM predictions (new file, never edit an old one) before its sessions.

## Definition of done
Strict-PASS 3/3 for both cases on g3l2 and g4l2 (and g5l2 if reached), or a diagnosed stop. A results note
`docs/research_notes/2026-10-22_sol10_sd_sched_physical_results_v1.md` gives per-case measured wall ms/token (MEASURED-PHYS) vs
the frozen SIM (and vs the 11:34 SOL10 predictions), with residuals, capture paths, ROM shas and test output. Your final answer
lists the commits and anything left.

## Never touch
The canonical checkout; git push; other branches; existing captures of other runs; WRX80; `docs/research_notes/glm_ds_prompts_20261021/`
(model-comparison grading; do not open); the console outside steps 4-5 (no AUX/reset scripts beyond what the runner does). If the
console stops responding, stop and report: the owner does physical resets.
