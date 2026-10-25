# t64-codesign cursor
Updated: 2026-10-25 14:53 PDT (restart 75)

## Goal
Active goal file: /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-codesign.txt (pause goal: owner pause stands except the owner directions of 1:53 to 1:58 PM, which are routed to wrx-lead and t64-training; this lane runs no console, GPU, tape, ZFS, new ChatGPT thread or Mac heavy job).
Outcome: owner asks answered or routed with a protocol written before any run; when the owner or zagent-lead lifts the pause, replace (never clear) the goal with goal 5 = third FFN width test (text in the lift trigger below).

## Now
- Owner pause (relayed by zagent-lead 12:19 PM) stands. Peer relays (t64-training, fleet-operator, fleet-watch) are information, not a lift. Allowed meanwhile: answers, notes, protocol drafts, mail, harvesting finished ChatGPT work, the 10-26 queue C dispatch the owner relayed.
- Owner directions 1:53 to 1:58 PM: Nemotron gate question (re-probe mailed 13:56), logit-saving speed runs on the 4090s and 3090 (protocol 2026-10-25_logit_saving_speed_and_nemotron_gate_protocol_v1.md, mail 13:57), instruction-tuned teacher question (answered in chat). t64-training 14:03: non-overclock WRX work held, overclock rung proceeds, Nemotron re-probe and raw top-32 write proxy queued after the hold (evidence dir .../teacher_scoring/evidence/teacher_logit_write_benchmark_20261025/). Exact owner words: 2026-10-25_codesign_owner_asks_exact_v1.md.
- ChatGPT web (owner asks O2, O7, O8): 73 Tensor64 threads checked twice; manifest 2026-10-25_chatgpt_thread_archive_manifest_v1.md; raw copies plus sha list in /Volumes/NVM/Tensor64-Private/working/chatgpt_threads_archive_20261025 (verified). Geometry turn 2 harvested (c76f1d8e; report 2026-10-25_geometry_turn2_report_chatgpt_v1.md): FFN-1152 ROM high-water 7,677,408 B is 79,928 B over the strict RDRAM tier, 960 fits.
- Closed in zd with no reopen: looped-depth, Engram contract, SOL10, contention, paired-seed (content consumed in ledger or main). Open: only the Qwen decode thread 20261024-202837-5d5a (mac-lead owns; my mail failed, question saved in the chatgpt_followups_20261025 folder; fleet-operator relayed it to mac-lead 14:51, answer only on their yes). Paired-seed thread dropped by the owner 14:51; saved messages stay in the same folder. Queue C 01 to 17 harvested; 18 to 20 go out 10-26 under the cap; queue D (20 files) stays unsent until fleet-operator or the owner says (hold-until-1026, release job pid 70472).
- Tick FFN tests, both registered before any ROM, numbers unedited: FFN-1152 inside (note 2026-10-25_tick_aprime_console_result_v1.md, 02a2f922); FFN-960 inside but paired drop -132.47 vs -123.575 ms, residual -8.90 ms (7.2%), CPU-side (RSP within 1.2 ms); hypothesis untested: CPU-stage break below 1152 at 4 KiB of FFN intermediate (note 2026-10-25_tick_ffn960_console_result_v1.md, 2d7ef5bb). Tick scaling validated 1152 to 1344, biased low below 1152.
- Containment scan INTERIM (f28d29fe) on the Q16 head-screen windows (12 decoded shards, manifest 8ad1a062): ARC-Easy 13/2,376, ARC-Challenge 11/1,172, SciQ 5/1,000, PIQA 24/1,838, HellaSwag 4/10,042, CSQA 2/1,221, LAMBADA 0/5,153, BLiMP 10/67,000 pairs; lower bounds; final mix not scanned. Evidence docs/research_notes/2026-10-25_public_set_containment_q16_mix_v1_files/. Earlier shingle scan: Stage B 79 of 2,499 and Stage A 15 of 499 flagged (f98545b1).
- Eval note 2026-10-25_eval_strategy_v1.md (54c053c7, 768c2b71): one primary metric, paired shared-byte BPB; public benchmarks are calibrated guards; instruments built and tested on CPU (contain exact and 8-gram ac19674c, seven pinned sets 4308c88e, calibrate.py f391a02a with 23 tests 743bedc6, MMLU, WinoGrande, BoolQ pinned e9292427). Ladder scoring and CE control seeds wait for a GPU.
- KD draft v3 (2e0590ef): rule delta = max(0.010, 3 x sigma_run) from k CE-only control seeds (default 5); sigma_plan = sqrt(2) x sigma_run x F_k (2.12/1.73/1.56/1.35 for k = 3/4/5/8); trainer pin ae349a1b34b3bc195aa71d75e1c5d7bdbccba8b5 plus four flags (--pause-file E:\Tensor64\runs\PAUSE_ALL, --ckpt-every-minutes 15, --latest-generations 2, no --no-resume); section 9 owner questions with defaults. Instruction-mix Amendment 4 (d1945fc8): validate_config rejects a negative min_gain_bpb (one-line change proposed to t64-training, not applied).
- Plan note 2026-10-25_trial_pause_resume_plan_v1.md: CPU kill drill passed; trainer gap F2 closed 03bab926 (elastic or looped arms pin 03bab926 or later). wrx-lead: pause file accepted, a reboot resumes nothing, SIGBREAK untested, no dispatcher before the exact trial command, GPU drill later (GPU0 admitted 11:58; GPU work held after a hardware-error stop on GPU2 bus 0x70). t64-training: no freeze until the owner approves the exact screen and data.
- mac-lead (peer): blanket CPU, build and test holds lifted 11:05; keep only direct conflicts held (no competing Qwen request, no Metal/Ares/GPU benchmark, no second heavyweight model load); tell mac-lead before any heavy job and cap threads.
- Nemotron fails the one-card fit (500 MiB gate would admit it by 177 MiB on the old probe; scoring-context re-probe pending); LFM2.5 and OLMo-Hybrid files absent.
- Identity Sonnet 5.5 effort low (owner 10-24). Hazards: Bash cd changes the primary directory (use absolute paths); Edit needs a prior Read; macOS sed -i needs an empty suffix; no timeout command on macOS; interpreter /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3. Do not stage foreign dirty files: tools/cache_sentinel/README.md, experiments/teacher_transfer_v1/student_teacher_vocab_map.py, benchmarks/n64 build outputs, docs/research_notes/CURSOR.rewrite-prompt.md.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| O1 | Owner 12:50 PM: what would you want me to work on upon resume | t64-codesign | watch | Answered in chat (third FFN width test first); owner replied by selector with O3 instead, so the pause stands |
| O2 | Owner 1:24 PM: check all ChatGPT web work is collected; follow-ups max 2, no new threads, store durably | t64-codesign | watch | Done (manifest f1aeb244); no follow-up live; no new threads |
| O3 | Owner 1:47 PM: link me to the up-to-date teacher report | t64-codesign | watch | Done: 2026-10-25_teacher_report_for_owner_v2.md sent and pushed (f07fddaa); seven owner decisions with defaults wait |
| O4 | Owner 1:53 PM: why Qwen 35B fits and Nemotron 30B does not; try a 500 MB gate | t64-codesign, wrx-lead, t64-training | waiting | Answered; scoring-context re-probe mailed 13:56 and queued by t64-training after the overclock hold; fill the protocol note when it reports |
| O5 | Owner 1:57 PM: compare logit-saving speed per top teacher on 4090 and 3090, short runs between overclock reboots | wrx-lead, t64-training | waiting | Protocol written before any run; throughput-only raw top-32 proxy agreed; queued after the hold; label the route on every number |
| O6 | Owner 1:58 PM: is training directly on an instruction-tuned teacher viable | t64-codesign | watch | Answered in chat: viable as a separate pre-registered arm on chat-formatted data, not the first trial; nothing started; needs GPU approval |
| O7 | Owner 2:40 PM via fleet-operator: check all ChatGPT web runs integrated; reply with runs, integrated, gaps | t64-codesign | watch | Done 14:43: manifest recheck plus dispositions for 12 archive-only threads; reply mailed; repeat of O2 |
| O8 | Owner 2:47 PM via fleet-operator: answer the 5 waiting ChatGPT threads; Qwen decode is mac-lead; queue C 18-20 on 10-26; queue D unsent | t64-codesign | waiting | 4 of 5 closed in zd; owner 2:51 PM (relay): paired-seed thread DROPPED, no new thread or reopen; Qwen decode relayed to mac-lead by fleet-operator 14:51, wait for their yes; result mailed 14:49 |
| A64 | Resume the distillation trials on the latest research and give the owner a report to review | t64-codesign, t64-training, wrx-lead | waiting | Plan note and both drafts carry owner questions with defaults; freeze needs owner approval of the exact teacher screen and data; GPU drill and scoring wait on wrx-lead |
| A65 | Principled eval strategy using public benchmarks, fixed before trial metrics | t64-codesign | watch | Instruments built; ladder scoring and control seeds wait for a GPU admitted by wrx-lead; owner questions have defaults (public suite scope, reference ladder) |
| A66 | Pause and resume so a PC restart loses no work | t64-codesign, wrx-lead | waiting | CPU drills pass, F2 closed; GPU drill later; dispatcher needs the exact trial command; no multi-hour trial before the GPU drill |
| A60 | Standing: use 20 ChatGPT threads a day with up to 8 follow-ups on High | t64-codesign | open | 10-26 00:00 confirm queue D returned, re-review against results; dispatch queue C 18 to 20 as the cap allows (owner relay) |
| A53 | Distillation priority; make maximum use of ChatGPT outputs; do not let threads drop | t64-codesign | watch | Harvest each landed thread into 2026-10-25_chatgpt_queue_c_disposition_v1.md and re-read before trusting |
| A51 | Adopt teacher selection v3; compare priority teachers fresh against a CE-only baseline | t64-training owns the freeze | open | Codesign owns the tokenizer-compat axis and N64 gate; scoring table from wrx-lead then ranking on full and unflagged panels |
| A49 | CE-only 16K tokenizer and head stages allowed; KD stage 2 and Nemotron smoke read as unpaused | t64-training | waiting | Needs GPU admission by wrx-lead; per-pack weight check landed (+36.69 ms per token, 1fcdeced) |
| A47 | Measure Nemotron and the 35B on the 3090 | t64-training | blocked | Map and re-encoded bodies done 0832bbca; Nemotron one-card fit fails; needs a staging decision |
| A44 | Make fast PI 19.46 MB/s a reliable production setting; look for safe headroom | t64-codesign | watch | Soaks passed; cold repeats skipped by owner; selector only if custom SC64 gateware is worth exploring; 13.8 us per 4 KiB overhead origin open |
| A59 | Does fast PI change architecture; keep Mamba2 on the list | t64-codesign | watch | Mamba2 stays a gated quality arm; scan precision and Pipe scan-row prediction 07770686 done; GPU arm needs admission |
| A30 | Tick effort: vocab-aware head sweep and physical grounding | t64-codesign | watch | Next: widths 1024 and 1088, then a measured CPU stage table in Tick; ask whether Tick should price prefill and a resident looped core |
| A29 | Runpod capacity: two 4090 pods plus one 80 GB pod, 40 dollar cap | t64-training | watch | t64-training executes; its smoke spent 0.3164 of 6 dollars; no new spend without owner words |
| A34 | Next pre-registration around a Qwen-mix 16K tokenizer with 12K then 8K fallback; 8K ships | t64-codesign | open | Head quality test is a GPU student trial after CE-only admission |
| A14 | Tokenizer as similar to the teacher as possible before any teacher retraining | t64-codesign | watch | Order agreed; builder is teacher-parametric; a new tokenizer invalidates Engram tables and 8K baselines |
| A15 | Teacher scope broad, released within 9 months, licence never a gate, one 24 GB GPU preferred | t64-codesign | watch | Superseded for the choice by v3 methodology; history in the teacher landscape notes |
| A33 | Use more host RAM; training should cut CPU RAM | t64-training | watch | Ask wrx-lead for RSS at load and mid-chunk when a cache lands on a 4090 |
| A9 | Standing items of others: crash-safe checkpoints, longer runs, prefix cache, kernel tuning, memory footprint, upstream survey | t64-training, wrx-lead, mac-lead | watch | Crash-safe checkpoints evidenced by the plan note; others per owner rows in the archive |
| Q | Capacity maximization tracker Q1 to Q8, Qwen 3.8 Next runs, MoE plus Engram long run | t64-codesign | watch | Add tracker line with the corrected INT3 tile finding (kernel tile 1,032 B, packed INT3 shortens a streamed tile 24.8 percent, token effect unproven) |
| P1 | Instruction-mix arm pre-registration draft needs the next amendment (UNFROZEN) | t64-codesign | watch | Amendment 4 written (d1945fc8); to freeze: t64-training decides the margin check (-1 < margin < 1, zero rejected) and the two-claim alpha split |
| P2 | KD pre-registration draft v3 loss schedule (UNFROZEN) | t64-codesign, t64-training | watch | Draft v3 (2e0590ef); delta, sigma_plan and stage limit freeze only from measured CE-only seeds; freeze needs owner approval of the exact screen and data |
| P3 | Containment on training windows (agreed with t64-training) | t64-codesign | watch | Q16 scan f28d29fe is INTERIM; re-run with the same binary and rule when t64-training sends the frozen shard manifest and a Mac-readable path; MMLU, WinoGrande, BoolQ export only if the owner keeps them |
| P4 | RSP probe arms S, C, D | t64-codesign | watch | Low priority, failed twice; re-nominate only if the owner returns to RSP probes (default interpreter) |

## Triggers
when the owner or zagent-lead lifts the pause (their words only, not a peer relay) -> write goal 5 to goals/t64-codesign.txt and herdr-goal set self FILE (replace): Tick predicts widths 1024 and 1088 first (smooth and step models plus a per-stage CPU residual rule, committed before any ROM, measured stage table withheld), build with --ffn on equal-length output paths, console ctrl/1024/1088/1088/1024/ctrl under the SC64 lock, result note on whether the 4 KiB CPU-stage break explains the 960 residual, then rebuild Tick CPU stage costs from the measured table.
when wrx-lead or t64-training replies on the logit-saving runs or the Nemotron re-probe -> fill the result table in the protocol note (route label on every number; never compare speeds across routes), update the Nemotron row of teacher report v2, tell the owner by chat.
when t64-training sends the exact smallest-arch 200-step command (my recommendation: elastic-depth looped arm, trainer 03bab926 or later, four flags) -> wrx-lead runs the serialized 3-run drill (two uninterrupted same-seed, one pause/resume); review PASS or FAIL against plan note section 5, then ask for the boot dispatcher. The owner pause stops my jobs, not the queue of wrx-lead.
when the teacher scoring table arrives -> review the ranking on full and unflagged panels, draft the teacher choice by the eval note layers, ask the owner by selector to approve the exact screen and data before any freeze.
when a GPU is admitted for CE-only control seeds -> measure the seed spread and replace the assumed 0.008 BPB in the power numbers.
when a GPU is admitted for the head quality trial -> pre-register one screen first, then run the rank-128 head versus dense head student trial.
when t64-training sends the frozen student shard manifest and a Mac-readable path -> tell mac-lead, re-run .../containment/run_scan.sh (-w 4 under nice) on that mix, update note section 5 as FINAL, mail t64-training.
when 10-26 00:00 PDT arrives -> confirm release job pid 70472 returned the 20 queue D files (else move hold-until-1026 files up one level); dispatch queue C 18 to 20 as the cap allows; queue D stays unsent; re-review D against all results.
when a ChatGPT thread lands -> harvest into the disposition note, re-read before trusting, add evidence blocks to the staged D files.
when the KD freeze packet is ready -> pin trainer ae349a1b for flat-depth KD and CE arms (elastic or looped arms 03bab926 or later), apply the 5a rule to measured CE-only seeds, list the section 9 owner questions.
when mac-lead (or fleet-operator for them) answers the saved Qwen decode question (thread 5d5a) -> on yes plus a results path send them with zd followup --message FILE; on no leave it; never answer without their confirmation.
when the owner later allows a zd reopen or a new thread (paired-seed was dropped 14:51) -> the saved messages in chatgpt_followups_20261025/ are ready (paired_seed_turn13, looped_depth_turn2); otherwise send nothing.
when the owner returns to RSP probes -> re-nominate the S, C, D arms.

## Standing rules
Plain words with the owner, never codes such as A-numbers, turn numbers or stage ids (owner 10-23 and 10-24; memory feedback-descriptive-names).
Predictions come from the simulator, never LLM time estimates; Tick is the only simulator refined, Sum frozen, Pipe separate (owner 10-21 and 10-22).
Cold-start repeats are skipped in general (owner 10-24); the console is mine under the SC64 lock and a strict verifier (memory console rules).
GPU admission only through wrx-lead, no WRX ssh, no cloud spend without owner approval, Claude workers need owner approval (AO-002, AO-011, AO-020).
Opus xhigh only under the standing co-design approval with at least one comparison model per run (O-058, AO-021).
ChatGPT within 20 new threads a day and 9 turns; a ChatGPT result is a proposal until re-read (owner 10-24, AO-068).
Owner questions go in mobile selectors with a stated default and work continues (AO-017, memory ask-without-blocking).
Commit only own paths: git commit -m message then -- paths; the canonical checkout is shared (AO-014, AGENTS.md).
Scratch stays on NVM under AI_Agent_Runtime/tmp; disk copies never wait for tape or profiles (AO-048, O-054).
Never drop a quality win for a small memory or time overshoot; list the overshoot and recovery levers (owner 10-19 and 10-20).
Check date before any timestamp; Pacific time, 12-hour text for owner lines (AO-019).
Replace goals, never clear; review at every restart (O-053).
GLM always means GLM Flash (AO-047).
Report both the full and the unflagged panel; never tune to one workload (AGENTS.md).

## Pointers
Log docs/research_notes/2026-10-19_codesign_lead_log.md (append; read tail -n 40). Charter 2026-10-19_codesign_lead_charter_v1.md; ledger ULTRA_DECISION_LEDGER.md.
Exact owner asks 2026-10-25_codesign_owner_asks_exact_v1.md; closed history docs/research_notes/archive/ (rg the id or a phrase; do not read).
Eval note 2026-10-25_eval_strategy_v1.md; plan note 2026-10-25_trial_pause_resume_plan_v1.md; drill logs /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/drill.
Owner report (current) 2026-10-25_teacher_report_for_owner_v2.md; v3 report 2026-10-24_teacher_selection_v3_fresh_eval_report.md; KD draft 2026-10-25_kd_prereg_draft_v3_loss_schedule_v1.md.
t64-training cursor docs/research_notes/2026-10-13_principal_architect_cursor.md; peer mail python3 zagent/ops/fleet/zagent_peer.py TARGET --from t64-codesign --stdin; receipts /Volumes/NVM/AI_Agent_Runtime/state/z-agent/mail/TARGET/delivered.
Tick codesign/event_sim; trainer experiments/t64_quality/train_t64cs.py; cache writers experiments/teacher_transfer_v1.
ChatGPT queue /Volumes/NVM/AI_Agent_Runtime/state/z-agent/chatgpt-queue; provenance docs/research_notes/chatgpt_tasks_20261025 and chatgpt_tasks_20261026; release script tmp/t64-codesign/release_queue_1026.sh.
Private evidence /Volumes/NVM/Tensor64-Private (never staged); toolchain N64_INST=$HOME/.local/share/n64-toolchain.
