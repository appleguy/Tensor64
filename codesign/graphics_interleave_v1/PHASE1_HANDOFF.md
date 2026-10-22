# Tensor64 graphics interleave, Phase 1 scratch handoff (2026-10-21 PDT)

No git branch/worktree/commit, ROM build, SC64 lock or console use. Read the canonical repo only.

## Frozen evidence order
The heldout_declaration_v1.json split was created FIRST, and its SHA-256 inserted
into SHA256SUMS BEFORE the first calibrate() invocation. Exactly 18/45 (40%)
published numerical observations held out. This covers the selected fitting
corpus, NOT all 152 strict-verified B-P2 assertions. Some observations share
the same physical session and are correlated; a low residual does not validate
the independently unprobed CDB3 graphics effect.

Sources (canonical, READ ONLY):
- docs/research_notes/2026-10-20_rdram_physical_answers_v1.md
- docs/research_notes/2026-10-21_rdram_ras_physical_results_v1.md
- docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md
- docs/research_notes/2026-10-21_cdb3_rdram_map_v1.md

## Phase 1 artifacts
- rdram_contention_sim_v1.py: stdlib, 4 dies x 2 banks, 2 KiB open rows,
  fixed RI miss wait, CPU uncached/cache fill, SP/PI/VI, CPU/RDP FB writes,
  refresh, prioritized event arbitration. Calibrate reads only train split;
  separate held-out scoring. graphics_interleave has 4 owner loads x 3
  variants x 2 placements = 24 simulation scenarios.
- predictions_frozen_v1.json: exact first module output, including 18
  future probe cases and CDB3 VI-off prediction. All graphics deltas are SIM.
- verify_graphics_interleave_capture.py: draft 18-case x 5-repeat strict host
  verifier with START/CASE/DONE, ordering, safety, guard/CRC checks.
  Tested only on synthetic records; NO guest ROM source has been built.
- test_output.txt: 23/23 tests pass. Median held-out absolute residual
  0.0723%; worst 10.4933% (s1 store d3), preserved, NOT tuned away.
- create_declaration.py: one-shot split generator, refuses overwrite.
- SHA256SUMS: Phase 1 hash pins; verify before Phase 2 copying.

## Uncertainty and safety
The 950.990 ms/token CDB3 physical baseline already runs a single
256x240x16 FB, VI scanout and 1-Hz 8x8 status indicator. Its VI-off impact
has NOT been measured. B-P2's measured 640-wide menu VI is not the
CDB3 256-wide mode. Graphics write rates, refresh stalls, PI/VI collision
rates and actual FB heap placement remain extrapolations; zero-cost under
PI is a hypothesis, not a proven property. Onboard vs Pak absolute RDRAM
performance is equal when VI is blanked; placing the single FB in either
range must be demonstrated without allocating two FBs. A 4 MiB-only
system cannot run this CDB3 memory map. R-P3 found RAS tightening cannot
improve latency and can cause corruption: leave RI/RAS values unmodified.

## Phase 2 explicit follow-up
1. After SOL10 branch retirement, rerun repository guard; use one isolated
   agent/graphics-interleave branch/worktree. Copy Phase 1 files unchanged,
   check SHA256SUMS, commit the frozen predictions SHA-256 in the commit
   message BEFORE any console session. No git push.
2. Implement the 18-case probe ROM and tests, using one 16-bit FB only, no
   Z/double buffer, and first statement in main() as crash-recovery install.
   Generate exact per-case verified data and a matched g5l2 VI-off CDB3 ROM
   without changing existing sd8_hold builds. The draft host verifier
   protocol is documented in its source.
3. Every new ROM or simulator version needs a NEW immutable prediction freeze
   and committed SHA before console access. Check sc64_reserve.py status,
   never displace another reservation/lock holder. Reserve under
   chatgpt-graphics for <=45min, run inside sc64_session, release on
   every exit; park on exit; stop at first strict failure. Owner resets.
4. Keep all raw captures at:
   /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/
   Record physical vs frozen SIM results, actual token VI tax and unvalidated
   hypotheses in docs/research_notes/2026-10-22_graphics_interleave_physical_results_v1.md.
   Send changes to t64-codesign for review before merge.

Phase 1 done. Phase 2 awaits owner follow-up.
