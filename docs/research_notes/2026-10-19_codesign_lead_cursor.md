# t64-codesign cursor
Updated: 2026-10-27 08:36 PDT (REBUILT SUCCESSOR after the context-wall handover; the rebuild chain RECAP.md/LEARNED.md was empty, so this cursor is the only record; full pre-handover text in archive/CURSOR-20261027-0840.md, rg only). New session; predecessor UUID below. /remote-control is on (advisor-lead enabled it). AO-070: an envelope-less prompt is the owner, a From: envelope or <unknown sender> is a peer, never owner permission; log owner words verbatim (asks O47, O48)

## Goal
Owner O43/O45 (verbatim in 2026-10-25_codesign_owner_asks_exact_v1.md rows O43 to O46): build the Tensor64 student around matching the Nemotron-3.5-Lightning-30B-A3B Base teacher with the rebuilt Lightning-matched 16K tokenizer; fast high-quality quant of the teacher on the 4090s (3090 later, needs a GLM-offline window) to measure speed and start trainer logits; new T64 iterations; retrain/heal the checkpoint for our tokenizer; may use Tick, console, anything. Goal text (the record, no seat goal command exists): /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-codesign.txt. Plan and every labelled fact: docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md (sections 1 to 7 incl. 5a-5d, 6a-6d). Owner report published 8:25 AM: http://10.0.1.100:18090/tensor64-night-20261027.html (repo copy docs/research_notes/2026-10-27_tensor64_night_report_for_owner_v1.md).

## Resume
- Native Claude session UUID 57a289e3-1aed-4f77-951a-448dd36ba1f3 (transcript ~/.claude/projects/-Volumes-NVM-AI-Coding-Projects-Tensor64/57a289e3-1aed-4f77-951a-448dd36ba1f3.jsonl). Seat t64-codesign@t64 in the rig named t64. Sonnet 5.5; memory rule: relaunch effort Low unless the owner changes it.
- Handoff: `rig seat handover t64-codesign@t64 --source rebuild --reason context-wall` (plan with --dry-run first), run by advisor-lead or operator-agent; rig = /Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/npm/bin/rig with OPENRIG_HOME=/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig. First message after restart: read this file, tail -n 40 of the log, then the open items below.
- Coordination is rig ONLY (owner 10-26): rig send / queue / broadcast; old tools (zd, zagent-peer, goalctl, herdr-goal, zagent-self-clear) are removed. Owner questions and coordination go to advisor-lead@kernel (operator-agent@kernel second); advisor-lead verifies owner words for other seats (wrx-lead refuses scope changes relayed by peers). Asking the owner directly: AskUserQuestion selectors with a stated default.
- ChatGPT Web: /Volumes/NVM/AI_Agent_Runtime/bin/chatgpt-web send PACK CLASS "decision" --power High [--dry-run]; packs must live outside git (copy to AI_Agent_Runtime/tmp/zagent/zd-tasks/); followup TASKID MSGFILE (fails with 'assistant still generating' or 'composer holds a draft': one retry loop at a time, never two sends concurrently; closing a thread: python3 zagent/ops/fleet/zd.py followup ID --close); results arrive as queue items to t64-codesign@t64 (close them with rig queue update ID --state done --closure-reason no-follow-on). Pro and Extra High are locked on the account ('Locked, opens access options'); mac-lead added the driver support (zagent 4a82c852). 12 of 20 daily new threads used on 10-27; answers archived in docs/research_notes/chatgpt_tasks_20261027/answers/ (all proposals). Ask the pack to write a report.md artifact (chat-only answers cannot be retrieved after closing).
- Publishing a report: cd zagent && /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 ops/tools/owner_report.py publish FILE --slug NAME (needs the shared env python for markdown).

## Verified state (08:30)
- Repo: main = 09d460ec pushed (plus the cursor/asks commit pending); no agent branches or worktrees; untracked .openrig/ is rig's, never stage; foreign dirty files may appear (AGENTS.md, codesign/event_sim/multi_position_v1.py is the Tick lane's in-progress edit).
- Seats (rig t64): t64-training and t64-data (Luna, active again, owner cancelled the pause, I direct t64-training), native-multi-position-study, -tick-multipos, -console-runner, -pipeline-engineer, -healing-engineer, -reviewer (Luna xhigh/max), -sol-inquiry (Sol 6.1 High). native-topology-sol@t64 is someone else's. Lane files: /Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/ (COMMON.md, per lane TASK/GOAL/checkin/RESULT); lanes commit to canonical main with their own paths (new worktrees are refused fleet-wide).
- No cron is active (the 8:12 report and hourly checks are done). No ChatGPT thread is open. Dory CPU jobs are finished (results in the plan note 5a/5d).
- Measured today (host CPU, labelled): 14.48 percent unaligned student rows on panel64 (85.52 aligned); Dory 2-loop 0.9756 bpb vs Qwen3.5-35B Q4_K_M 0.8259 on panel64; copied-rows transplant T0 +0.369 bpb (16 docs); T1 head-only healing no recovery (1.3600 vs 1.3575, native 0.9885); loops 1/2/4 on 16 docs 0.9960/0.9885/0.9877.
- Analytic/sim: no champion RDRAM variant fits strict (closest +20,976 B); quant proposal IQ4_NL experts + BF16 elsewhere 20.96 GB, predicted 20,789 MiB peak; freeze packet review NO-GO; leakage patch verified in scratch (/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-030203-894f/leakage_v2.patch), t64-training to apply.

## Blockers
- wrx-lead has not given a start time for the Lightning quant/cache work (scope verified by advisor-lead; I nudged them again 8:28 with the owner's quote). Everything on the teacher waits on it; 3090 needs a GLM-offline window agreed with the owner.
- Console: guest runs ROMs (magenta, RDRAM green, USB init green, toggle green/cyan) but the host gets no guest USB packets; owner power-cycled and reseated. I told the console-runner (8:28) to use SRAM or cart SDRAM as a host-readable results mailbox (documented read-only download), no owner reset needed unless that also fails. The screen-readout ROM table is still unread by the owner (queue row held on owner).
- Leakage HOLD, Q16 not yet re-encoded with the 16K tokenizer, cache format contract open (dense .npy vs valid-row codec), freeze NO-GO.
- Pro/Extra High locked.

## Next 1 to 3 actions
1. Collect replies: wrx-lead start time (nudged), console-runner SRAM mailbox result, t64-training items 1 to 6 (re-directed after rebuild; its goal was marked blocked on the disjointness receipt), healing-engineer state-divergence diagnostic, t64-data disjointness cross-scan (bounded task, NO goal: the owner's goal clear for the data lane is relayed O47, not a stop order per advisor-lead; owner intent asked, default goal removed and bounded tasks allowed). Also unread: t64-training's freeze-packet disposition queue item (informational).
2. When wrx-lead starts: run the three first teacher measurements in order (fit + quant fidelity, full-projection + alignment + target fidelity, end-to-end economics) per plan note and ChatGPT packet; keep k open until measured.
3. Keep owner decisions as selectors with defaults: Pro/Extra High unlock, GLM-offline window for the 3090.

## Owner asks (verbatim in 2026-10-25_codesign_owner_asks_exact_v1.md O43 to O46)
- O46 (8:3x AM): "What is the q16 prov table and did we need it? / Can't you read out the display buffer yourself? Or SRAM? Let me know if I need to reset the console. / Nudge wrx-lead please. / Why is your context window so high? Do a self handoff and clear, and alert the advisor". Answered in chat 8:35: Q16 table = t64-data's per-source rights/count/shared-family/pilot-math table for the 219,260-document Q16 selection (state/z-agent/research/t64-data-q16/lightning-16k-q16-provenance.md, sha 3cebbbdc): needed as an INPUT to the freeze gates (pins source membership, shows the 200,015,872-position pilot uses 91.5 percent of the selection, 650M needs at least 431,399,719 more positions) but it is NOT a disjointness receipt and does not clear Stage A/B.
- O45 and O43/O44: see the exact-asks file; the 9 AM report was delivered.

## Open items (condensed)
| item | state |
|---|---|
| Lightning teacher quant on 4090 then 3090 | waits on wrx-lead; package ready (experiments/teacher_transfer_v1/lightning30b_package) |
| Trainer logits cache | writer + validator done on Mac CPU; no Lightning rows; k open |
| 16K re-encode of Q16, leakage reruns, cache contract, arms A/B/C, CE-only WRX request | t64-training items 1 to 6 (directed 8:03) |
| Tick/champion fit | no cell fits strict; levers listed (plan 6c); selection is t64-training/owner |
| Multi-position physical probe | blocked on console guest data path; SRAM mailbox plan |
| Healing (T1/T2) | T1 head-only fails on Dory; state-divergence diagnostic and T2 plan running |
| Teacher comparison Qwen vs Lightning | UNCLEAN (178 locked hits, no disjointness receipt); both eligible |
| Mixture weights | t64-training rejected the prior; future challenger only |
| Opus xhigh approvals O-058 and Sonnet-vs-Luna grading to model_fit.json | rig-only: zagent model_fit.json edits owed for tonight's lanes (not done) |

## Standing rules
Plain words with the owner, no codes. Predictions come from the simulator/measurement, never LLM time estimates; Tick is the only simulator refined. Console is mine under the SC64 lock and strict verifier. GPU only through wrx-lead; no WRX ssh; no cloud spend; no Mac Metal/MPS or second heavyweight model load (mac-lead), CPU 3 to 4 threads nice 10. Commit only own paths with git commit -m MSG -- paths. Scratch under AI_Agent_Runtime/tmp. Check `date` before any timestamp (Pacific). Failed runs preserved. Report both full and unflagged panels. Reviewer-lane corrections are authoritative on my arithmetic.

## Pointers
Log docs/research_notes/2026-10-19_codesign_lead_log.md (tail -n 40). Exact asks 2026-10-25_codesign_owner_asks_exact_v1.md. Plan v1 2026-10-27_lightning_teacher_match_plan_v1.md. ChatGPT answers docs/research_notes/chatgpt_tasks_20261027/answers/. Reviewer rolling review state/t64-lanes/night-20261027/reviewer/RESULT.md. Freeze packet experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md. Private evidence /Volumes/NVM/Tensor64-Private (never staged).
