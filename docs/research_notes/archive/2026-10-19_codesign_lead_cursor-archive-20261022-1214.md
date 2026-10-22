<!-- cursor_compact: archive of 2026-10-19_codesign_lead_cursor.md at 20261022-1214, verbatim, nothing summarised -->

<!-- cursor_compact: moved marked history from ## HANDOFF #113 (11:5x PDT 2026-10-22, self-clear at ~255k) <!-- archive --> -->
## HANDOFF #113 (11:5x PDT 2026-10-22, self-clear at ~255k) <!-- archive -->
Live /goal = owner's general goal, KEPT 11:24 (log). #112 detail: git show b7a459f:docs/research_notes/2026-10-19_codesign_lead_cursor.md.
DONE #113 (ledger 2764f20): event sim held-out B PASS (zd 0ef0 turn 3; frozen 10539984 11:32:56 sha f5ebce13: SIM -0.457 vs
MEASURED-PHYS -0.485 ms/token, err +0.028, late branch right on every token; my verify: 28 tests, sha OK, frozen file unchanged
to a628567a, pre-freeze fix 6275b4ea generic). ares RSP on x5v6 (d570e6c, note 2026-10-22_ares_rsp_x5v6_results_v1.md; builder
--emu = X5V6_EMU, EMU ROMs in Tensor64-Private/working/heldout_x5_v6_emu/): ares -3.0..-4.0% GEMV / -8..-10% attention vs console;
frozen correction -> A2 P1G per token +0.26%, class worst +2.18% = pre-registered FAIL (next freeze: one GEMV factor ~1.035);
GEMV hot loop 0.874 VU ops/cycle, stalls 5.3% (RSP scheduling headroom ~4%). SOL10 g5l2 quantize/lrintf overlap = benign
(prologue; ANALYTIC). Worktree x5v6emu retired. Lesson (memory): `git commit -- <dir>` skips NEW files; git add first.
IN FLIGHT: event sim turn 4 = held-out C (A2 router placement: calibrate P1G + router work from P2G; freeze P2G/P3p/P3 - P1G;
PASS P3p |err| <= 0.25 ms, P2G <= 10% of delta, hold walls <= 0.5%; P3 = NO-LAYOUT-MODEL, reported; RETRO P3 with own quant
durations). Sent ~11:47 (scratch eventsim_turn4.md). The bg wait dies with the self-clear: if
/Volumes/NVM/AI_Agent_Runtime/state/zd/20261022-103816-0ef0/turn-4.result.md is absent, ONE bg
`until [ -f <that path> ]; do sleep 30; done`.
#114 (11:47-): goal KEPT; turn 4 delivered 11:43:59, bg wait re-armed. Acceptance 5 = SHAPE held-out: g4l3 (4x2x3, 8 loads/24 passes,
compute-bound) vs same-generation g5l2 control, real Engram, --text-pad 8192 (no-pad/4096 alias quantize/attention:lrintf; kept failed_alias_*);
builder 8c7ba9c; builds Private heldout_x5_v6_shape/builds_pad8192_v1 (g4l3 596ad1e6, g5l2 38e73a81); runner captures/shape_batch_v1.py;
turn-5 draft scratch eventsim_turn5_draft.md (generator for any (G,R) from source; g5l2 op-for-op + g3l3/g4l2 10-21 order-only checks; freeze;
verdicts: delta <= 10% of measured, hold wall 1%, ctrl 0.5%). g4l3 is a sim test, not a candidate (CDB2 g3l3 NO GAIN at 650M).
PI LEVER (#114): PWD<5 never tested; SC64 RTL says PWD=4/3 plausible (+14/+33% PI, ANALYTIC). Sweep probe task a2dddef -> agy Flash
zd 20261022-120122-b2c7 in leased worktree agent/codesign-pisweep (24 h lease). Review its diff, run sets A/B/C under sc64_session, then if
clean: x5v6 g5l2 build flag for PWD + frozen event-sim prediction -> console. One bg wait covers turn 4 OR b2c7.
DONE #114: held-out C PASS (ledger 661d99d); turn 5 (g4l3) SENT 12:07:49.
NEXT: (1) review turn 5 freeze (generator checks, sha, frozen before any shape capture), then run captures/shape_batch_v1.py rotated x3. (2) Spec acceptance 5: one NEW placement predicted by the frozen event sim, then 3 console sessions (sc64_session, strict);
pick the placement that tests the capacity question (e.g. SD job at a different stage, or a 3rd loop on one group) and freeze
before building. (3) Then what-if sweeps toward the goal: event sim + ares RSP durations for unbuilt shapes (more loops per
streamed group, MoE expert width, group count) -> Pareto rows -> next console proof. (4) Short-DMA BRAM idea (09:2x).
Waits (O-061): one foreground blocking command <=10 min; longer = ONE background command for everything awaited.

