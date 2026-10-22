## HANDOFF #116 (13:5x PDT 2026-10-22) - READ FIRST AFTER THE GOAL BLOCK + OWNER ASKS
Live /goal = owner's general goal, KEPT 13:24. Owner inputs this session: training-panel selectors 13:4x (row 91, applied).
DONE #116: skill .agents/skills/t64-training-knowledge ab9893dd (t64-training fixed its optimizer line: long runs AdamW);
panel draft fixes + owner answers republished (Private training_panel/REPORT.md); model_fit agy Flash entry (zagent fe57b67
reformatted the file, restored 258a6de: never re-serialize hand-formatted JSON, insert text). Event sim turn 6 c526fed9 verified
(38 tests, frozen 5/5 OK): fast PI makes every dense G4-6 row compute-bound; p5 ~ RSP + CPU serial (g5l2 471.6 + 358.3).
PIFAST ROM BUG (n=1, ctrl_r1/fast_r1 both strict PASS): fast p5_steady == ctrl (930.6 vs 930.5 steady; PI completions 93.3 ms
apart = slow); hold/sched -115.2 ms (fast hold 835.5 vs SIM 863.8) with PI completions alternating 71.3 / 84.7 ms. So DOM1
reverts to (5,5,15,1) inside the timed loop and only bram_issue/bram_copy (SD path) restore fast. Checked: no other DOM1 write
in x5v6 sources; sc64aux CART IRQ calls prepare_recovery_io (PI reset + safe DOM1) but only on host AUX messages.
NEXT: (1) find the writer: rg libdragon/libcart (toolchain /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain, libcart
__cart_acs_get/rel; libdragon dma/usb/debug) for 0xA4600014 / PI_BSD_DOM1; check telemetry for pi_reset/aux irq counts;
fix = re-assert fast DOM1 at each weight-DMA issue or pass start (not inside SC64 register access), rebuild fast v2 (+ctrl),
DOM1 readback telemetry per pass; then rerun 3 pairs. Do NOT merge agent/codesign-pifast until fixed. Frozen SIM 4b85a25b stays
the prediction for a correct ROM. (2) Batch v2 still running wA:t36 (fast_r2, ctrl_r2, ctrl_r3, fast_r3, then shape g4l3_r3;
runners now wait on a dirty tree): score shape r3 with the turn-#115 scorer command; pifast rows = bug characterization.
(3) Event-sim turn 7 draft Private heldout_x5_v6_pifast/eventsim_turn7_draft.md: replace PIFAST_VERDICT_LINE with "ROM bug,
p5 not fast; rerun pending" (do not give it capture numbers), keep the overlap increment. (4) Overlap ROM task (untracked)
docs/research_notes/2026-10-22_chatgpt_task_x5v6_cpu_rsp_overlap_v1.md: dispatch (zd send --new chatgpt --chatgpt-class
repo-work) after the pifast fix merges; check live-thread cap first. (5) Panel: freeze after A2 verdict (dense ends ~4:10-4:30 PM).
Quality evidence: CDB1 -0.026, CDB2 (3rd loop) +0.002 NO GAIN, CDB3 -0.052 at 650M -> unique params win, loops don't (yet).
