# t64-codesign cursor
Updated: 2026-10-25 10:03 PDT (HANDOFF 69; goal kept: outcome still the open one, all proofs are own-action code)

## Goal
Active goal file /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-codesign.txt (replaced 09:47 10-25): evaluation instruments ready on CPU (containment exact-string mode, pinned public item sets with gold-answer scoring, calibration runner) so the calibration ladder and control seeds start when a GPU is admitted.
Previous goal MET 10-25: eval note 54c053c7, plan note 2026-10-25_trial_pause_resume_plan_v1.md, mails delivered 09:42:46, CPU drill passed, owner message sent in chat (text in the transcript of session 744f7bc9); old goal text kept in AI_Agent_Runtime/tmp/t64-codesign/goal_met_20261025_0948.txt.

## Now
- Eval strategy note 2026-10-25_eval_strategy_v1.md (54c053c7): one primary metric, paired shared-byte BPB; teacher layers G0, G1, G2, S1, S2, S3 (description only), D (causal transfer picks the teacher); public benchmarks are calibrated guards. Findings: BLiMP was never scored on a checkpoint; assumed seed SD 0.008 BPB versus one measured pair 0.00036, so run CE-only control seeds first.
- Plan note 2026-10-25_trial_pause_resume_plan_v1.md (last commit 5a2c0545): twelve requirements against the trainer, order of steps, CPU kill drill, GPU drill tolerance declared before it runs.
- Trainer fix ae349a1b (full sha ae349a1b34b3bc195aa71d75e1c5d7bdbccba8b5, t64-training agreed to pin it): a paused KD run restarted its cache at draw 0 and failed closed; the draw index now counts from the cache record start step. 36 trainer and KD tests pass, 2 need CUDA.
- Open gap F2: elastic-depth arms keep loop-count draws in Python random state that is not in the checkpoint; irrelevant for flat-depth KD and CE arms, fix before pausing a looped arm.
- Peers: t64-training replied 09:44 (agrees; no freeze until the owner approves the exact teacher screen and data; GPU drill required before any multi-hour trial; 15 minute cadence fine if wrx-lead accepts the shared pause file). wrx-lead has not replied (pause-file path, reboot behaviour, GPU drill slot).
- WRX live state per t64-training 09:31: teacher scoring of Qwen3.5-35B and Gemma 4 started on GPU1; GPU0 idle (profile pending); hardware-error hold on the BIOS step; Nemotron fails the one-card fit check (677 MiB free); LFM2.5 and OLMo-Hybrid files absent on WRX.
- ChatGPT: queue C threads 01 to 17 harvested; 18 to 20 held by the daily cap until 10-26; queue D (20 files, each with an evidence block) staged in hold-until-1026, release job pid 70472.
- Containment: Stage B 79 of 2,499 and Stage A 15 of 499 documents flagged at 80 or more shared shingles (sidecar f98545b1); report full and unflagged. The Go tool is 13-word only; exact-string mode is to build.
- EVALUATION-INSTRUMENTS GOAL STATUS (10:03): proof 1 DONE ac19674c (contain: -mode exact|shingle, -n, -norm ws|alnum, -min-words; exact mode indexes an 8-word prefix and verifies word by word; 20 Go tests pass, original 8 untouched). Proof 2 DONE 4308c88e (eval_instrument_v1/public_sets.py + public_sets_manifest_v1.json: ARC-E 2376, ARC-C 1172, SciQ closed-book 1000, PIQA 1838, HellaSwag 10042, CSQA 1221, LAMBADA 5153, each one raw file at a pinned hub revision whose sha256 equals the hub LFS id, lm-eval harness d6de8164 as format reference, calibration/locked view by id hash ~20%; nll_dump.score_choices gold-span bits per byte + byte-normalised and raw accuracy, ties wrong; paired_stats acc_raw; 21 tests, live rebuild reproduces the manifest). Proof 3 runner + CPU toy dry run COMMITTED f391a02a (calibrate.py, dry_run_toy_v1.py; dry run 36 s on 2 threads, 256 items per set: bits per byte enters for both toy sets, unlearnable csqa accuracy FLOOR, learnable arc_easy accuracy NO_SIGNAL because seeds 2 and 3 learn late (ratio 0.86 vs 0.33); report in AI_Agent_Runtime/tmp/t64-codesign/toy_dry_run/run2/report.json). REMAINING for the goal: (a) test_calibrate_v1.py in eval_instrument_v1: synthetic-row unit tests for each branch (ladder out of order -> positive FAIL; one bad seed -> negative FAIL; 2 seeds -> PARTIAL; 0/1 seed -> UNDEFINED; floor at chance and above; view filter; unique labels / increasing tokens errors) plus a pytest of dry_run_toy_v1.run with small settings asserting only robust properties (csqa accuracy FLOOR, arc_easy bpb ladder ordered, JSON serialisable, under one minute); (b) run them, commit own paths, push; (c) eval note 2026-10-25_eval_strategy_v1.md: item-floor table counts now pinned for ARC-E/C, SciQ, PIQA, HellaSwag (all recalled counts were right), CSQA 1221 and LAMBADA 5153 new, MMLU/WinoGrande/BoolQ still UNVERIFIED; section 8 'to build' items 1-3 done (cite the three commits); (d) then herdr-goal replace with the next own-action goal (Open items: amendment P1/P2, F2 elastic-depth random state).
- Identity: Sonnet 5.5 effort low (owner 10-24). Herdr tab renamed to the lane label 09:4x; zagent-lead answered with the exact label.
- Hazards: Mac heavy CPU or pytest over one minute needs a mac-lead quiet window; Bash cd changes the primary directory (use absolute paths); Edit needs a prior Read; macOS has no timeout; zsh does not word-split variables; default interpreter /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 has numpy, torch, pytest, simpy.
- Do not stage foreign dirty files: tools/cache_sentinel/README.md, experiments/teacher_transfer_v1/student_teacher_vocab_map.py, benchmarks/n64 build outputs, docs/research_notes/CURSOR.rewrite-prompt.md.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| A64 | Resume the distillation trials on the latest research and give the owner a report to review | t64-codesign, t64-training, wrx-lead | waiting | Chat the plan path to the owner; freeze needs the owner to approve the exact teacher screen and data; scoring running on GPU1 |
| A65 | Principled eval strategy using public benchmarks, fixed before trial metrics | t64-codesign | watch | Note 54c053c7; instruments BUILT (ac19674c, 4308c88e, f391a02a); ladder scoring + control seeds wait for a GPU admitted by wrx-lead; owner questions have defaults (public suite scope, reference ladder) |
| A66 | Pause and resume so a PC restart loses no work | t64-codesign, wrx-lead | waiting | CPU drills pass; GPU drill, reboot re-admission and the shared pause-file path await wrx-lead; no multi-hour trial before the GPU drill |
| A60 | Standing: use 20 ChatGPT threads a day with up to 8 follow-ups on High | t64-codesign | open | 10-26 00:00 confirm queue D returned, re-review against results, choose files 18 to 20 versus D, consider eval-signal and leakage files first |
| A53 | Distillation priority; make maximum use of ChatGPT outputs; do not let threads drop | t64-codesign | watch | Harvest each landed thread into the disposition note and re-read before trusting; queue C notes 2026-10-25_chatgpt_queue_c_disposition_v1.md |
| A51 | Adopt teacher selection v3 and compare the priority teachers fresh against a CE-only baseline | t64-training owns the freeze | open | Codesign owns tokenizer-compat axis and N64 gate; scoring table from wrx-lead then ranking full and unflagged; Nemotron fit fails, LFM and OLMo files absent |
| A49 | CE-only 16K tokenizer and head stages allowed; KD stage 2 and Nemotron smoke now read as unpaused | t64-training | waiting | Needs GPU admission by wrx-lead; per-pack weight check landed (+36.69 ms per token, 1fcdeced) |
| A47 | Measure Nemotron and the 35B on the 3090 | t64-training | blocked | Map and re-encoded bodies done 0832bbca; one-card fit fails for Nemotron; needs staging decision |
| A44 | Make fast PI 19.46 MB/s a reliable production setting and look for safe headroom | t64-codesign | watch | Soaks passed; cold repeats skipped by owner; ask by selector only if custom SC64 gateware is worth exploring; 13.8 us per 4 KiB overhead origin open |
| A59 | Does fast PI change architecture; keep Mamba2 on the list | t64-codesign | watch | Mamba2 stays a gated quality arm; scan precision and Pipe scan-row prediction 07770686 done; GPU arm needs admission |
| A30 | Tick effort: vocab-aware head sweep and physical grounding | t64-codesign | watch | Head sweep and probes done; Tick coverage note ea1c8d74; ask whether Tick should price prefill and a resident looped core |
| A29 | Runpod capacity: two 4090 pods plus one 80 GB pod, 40 dollar cap | t64-training | watch | t64-training executes; its smoke spent 0.3164 of 6 dollars; no new spend without owner words |
| A34 | Next pre-registration designed around a Qwen-mix 16K tokenizer with 12K then 8K fallback; 8K ships | t64-codesign | open | Head quality test is a GPU student trial after CE-only admission |
| A14 | Tokenizer as similar to the teacher as possible before any teacher retraining | t64-codesign | watch | Order agreed; builder is teacher-parametric; new tokenizer invalidates Engram tables and 8K baselines |
| A15 | Teacher scope broad, released within 9 months, licence never a gate, one 24 GB GPU preferred | t64-codesign | watch | Superseded for the choice by v3 methodology; history in the teacher landscape notes |
| A33 | Use more host RAM; training should cut CPU RAM | t64-training | watch | Ask wrx-lead for RSS at load and mid-chunk when a cache lands on a 4090 |
| A9 | Standing items owned by others: crash-safe checkpoints, longer runs, prefix cache, kernel tuning, memory footprint, upstream survey | t64-training, wrx-lead, mac-lead | watch | Crash-safe checkpoints now evidenced by the plan note; others per owner rows in the archive |
| Q | Capacity maximization tracker Q1 to Q8, Qwen 3.8 Next runs, MoE plus Engram long run | t64-codesign | watch | Add capacity tracker line with the corrected INT3 tile finding (kernel tile 1,032 B, packed INT3 shortens a streamed tile 24.8 percent, token effect unproven) |
| P1 | Instruction-mix arm pre-registration draft needs the next amendment (UNFROZEN) | t64-codesign | open | Write amendment from thread findings; add equivalence-margin power case after checking negative min gain is accepted by validate_config |
| P2 | KD pre-registration draft v3 loss schedule (UNFROZEN) | t64-codesign, t64-training | open | Add the constant-arm 0.45 proposal and primary-metric text from the eval note; new trainer pin |
| P3 | Containment on training windows (agreed with t64-training) | t64-codesign | waiting | Mode BUILT ac19674c; run when mac-lead releases heavy CPU: public_sets.py contain-export then contain -mode exact on the training windows and -n 8 shingles; label INTERIM; mail t64-training |
| P4 | RSP probe arms S, C, D | t64-codesign | watch | Low priority, failed twice; re-nominate only if the owner returns to RSP probes (use the default interpreter) |

## Triggers
when wrx-lead replied 09:55 (RECEIVED, plan note section 7 NOT yet updated) -> record in section 7: shared pause file E:\Tensor64\runs\PAUSE_ALL accepted (not created), Windows reboot does not relaunch the teacher scorer or trials (no startup task), train_t64cs.py has pause-at-step and cadence checkpoints but SIGBREAK/shutdown save untested, no generic trial dispatcher (needs exact trial command/manifest), GPU drill after queued Qwen/Gemma scoring and GPU0 profile, scoring receipts written after a full label (interrupted label restarts), host audit /Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/trial_pause_resume_host_audit.md; then run the GPU drill with t64-training's command when the slot is given.
when the teacher scoring table arrives -> review the ranking on full and unflagged panels; draft the teacher choice by the eval note layers; ask the owner by selector to approve the exact screen and data before any freeze.
when a GPU is admitted for CE-only control seeds -> measure the seed spread and replace the assumed 0.008 BPB in the power numbers.
when a GPU is admitted for the head quality trial -> pre-register one screen first, then run the rank-128 head versus dense head student trial.
when mac-lead opens a quiet CPU window -> run the pending pytest and the containment scan on windows; mail t64-training.
when 10-26 00:00 PDT arrives -> confirm release job pid 70472 returned the 20 queue D files, else move hold-until-1026 files up one level; re-review D against all results.
when a ChatGPT thread lands -> harvest it into the disposition note, re-read before trusting, add evidence blocks to the staged D files.
when the KD freeze packet is ready -> pin trainer ae349a1b, state the primary metric from the eval note, list the owner questions with defaults.
when the owner returns to RSP probes -> re-nominate the S, C, D arms.
when this goal is met -> herdr-goal replace with the next own-action item from Open items (containment tool, amendment, calibration runner); never just clear.

## Standing rules
Plain words with the owner, never codes such as A-numbers, turn numbers, amendment numbers or stage ids (owner 10-23 and 10-24; memory feedback-descriptive-names).
Predictions come from the simulator, never LLM time estimates; Tick is the only simulator refined, Sum frozen, Pipe separate (owner A17, 10-22).
Cold-start repeats are skipped in general (owner 10-24); the console is mine to use under the SC64 lock and a strict verifier (memory console rules).
GPU admission only through wrx-lead, no WRX ssh, no cloud spend without owner approval, Claude workers need owner approval (AO-002, AO-011, AO-020).
Opus xhigh only under the standing co-design approval with at least one comparison model per run (O-058, AO-021).
ChatGPT within 20 new threads a day and 9 turns; a ChatGPT result is a proposal until re-read (owner 10-24, AO-068).
Owner questions go in mobile selectors with a stated default and work continues (AO-017, memory ask-without-blocking).
Commit only own paths with git commit -m message then -- paths; the canonical checkout is shared (AO-014, AGENTS.md).
Scratch stays on NVM under AI_Agent_Runtime/tmp; disk copies never wait for tape or profiles (AO-048, O-054).
Never drop a quality win for a small memory or time overshoot; list the overshoot and recovery levers (owner 10-19 and 10-20).
Check date before any timestamp; Pacific time, 12-hour text for owner lines (AO-019).
Replace goals, never clear; review at every restart (O-053).
GLM always means GLM Flash (AO-047).
Report both the full and the unflagged panel; never tune to one workload (AGENTS.md).

## Pointers
Log: docs/research_notes/2026-10-19_codesign_lead_log.md (append; read tail -n 40). Charter 2026-10-19_codesign_lead_charter_v1.md; ledger ULTRA_DECISION_LEDGER.md.
Eval note 2026-10-25_eval_strategy_v1.md; plan note 2026-10-25_trial_pause_resume_plan_v1.md; drill logs /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/drill.
Owner report 2026-10-25_teacher_benchmarks_and_next_steps_owner_report_v1.md; v3 report 2026-10-24_teacher_selection_v3_fresh_eval_report.md; KD draft 2026-10-25_kd_prereg_draft_v3_loss_schedule_v1.md.
t64-training cursor docs/research_notes/2026-10-13_principal_architect_cursor.md; peer mail python3 zagent/ops/fleet/zagent_peer.py TARGET --from t64-codesign --stdin; receipts /Volumes/NVM/AI_Agent_Runtime/state/z-agent/mail/TARGET/delivered.
Tick codesign/event_sim (Sum frozen); trainer experiments/t64_quality/train_t64cs.py; cache writers experiments/teacher_transfer_v1.
ChatGPT queue /Volumes/NVM/AI_Agent_Runtime/state/z-agent/chatgpt-queue; provenance docs/research_notes/chatgpt_tasks_20261025 and chatgpt_tasks_20261026; release script tmp/t64-codesign/release_queue_1026.sh.
Private evidence /Volumes/NVM/Tensor64-Private (never staged); toolchain N64_INST=$HOME/.local/share/n64-toolchain.
Closed history and every verbatim owner-ask row live in docs/research_notes/archive/ (rg the A-number or a phrase; do not read).
