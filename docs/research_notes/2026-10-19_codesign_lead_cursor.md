# t64-codesign cursor
Updated: 2026-10-25 10:52 PDT (restart 71)

## Goal
Active goal file /Volumes/NVM/AI_Agent_Runtime/state/z-agent/goals/t64-codesign.txt (set 10:25, kept at restart 71): measured contamination counts of the 7 pinned public sets against the Q16 training windows (exact and 8-word shingle, Go containment tool), a committed INTERIM result note plus the eval note's open line pointing to it, and the path and sha mailed to t64-training. Proofs 1-3 open; the scan is gated by mac-lead's explicit release (Triggers). Earlier goals MET 10-25: eval + plan note 09:48, instruments 10:11, two pre-registration drafts 10:17, trainer gap F2 10:24 (texts in AI_Agent_Runtime/tmp/t64-codesign/goal_met_*.txt).

## Now
- Containment scan READY, NOT RUN: training windows = Q16 head-screen export (219,260 docs, 218.6M tokens, manifest 8ad1a062) decoded to 12 text shards in AI_Agent_Runtime/tmp/t64-codesign/containment/q16_train_text (900,002,942 bytes; round trip 0/2,193 mismatches; receipt sha e34ae0e4); items in .../containment/items; Go binary .../containment/contain; one-shot runner .../containment/run_scan.sh (exact then 8-word shingle, -w 4, nice, shard sha256 printed first). Flag rule committed BEFORE any result (2dc4950f; note 2026-10-25_public_set_containment_q16_mix_v1.md section 5 says NOT RUN). Label INTERIM until the final training mix is frozen.
- mac-lead (peer, not owner): 10:31/10:32 no Go scan until its explicit release; 10:43 conditional Qwen Speed A/A window 10:50-11:20 PDT, hold builds, tests, Ares/Metal and heavy CPU until its window-ended or release notice. My Q16 decode (PID 2394, ~2,070% CPU, 3.5 min, ended 10:31:12) caused the objection; cap RAYON_NUM_THREADS for any decode.
- Eval note 2026-10-25_eval_strategy_v1.md (54c053c7, 768c2b71): one primary metric, paired shared-byte BPB; public benchmarks are calibrated guards; instruments built and tested on CPU (contain exact and 8-gram ac19674c; seven pinned sets 4308c88e; calibrate.py f391a02a + 23 tests 743bedc6). MMLU, WinoGrande, BoolQ pinned e9292427 (sha = LFS id, counts 14,042 / 1,267 / 3,270; sources and counts only, no parser). Ladder scoring and CE control seeds wait for a GPU.
- KD draft v3 (2e0590ef): section 5a rule delta = max(0.010, 3 x sigma_run) from k CE-only control seeds (default 5); stage limit from simulated power at 2 x delta, sigma_plan = sqrt(2) x sigma_run x F_k (2.12/1.73/1.56/1.35 for k = 3/4/5/8); 5b pins trainer ae349a1b34b3bc195aa71d75e1c5d7bdbccba8b5 plus four flags (--pause-file E:\Tensor64\runs\PAUSE_ALL, --ckpt-every-minutes 15, --latest-generations 2, no --no-resume); section 9 owner questions with defaults. Instruction-mix draft Amendment 4 (d1945fc8): validate_config rejects a negative min_gain_bpb (proposed one-line change for t64-training, not applied); equivalence-margin power table in AI_Agent_Runtime/tmp/t64-codesign/ni_power/.
- Plan note 2026-10-25_trial_pause_resume_plan_v1.md: CPU kill drill passed; trainer gap F2 closed 03bab926 (elastic-depth arms save python_rng; 7 tests; flat-depth and KD arms keep pin ae349a1b, elastic or looped arms pin 03bab926 or later). wrx-lead (09:55, 10:43): pause file accepted, a reboot resumes nothing, SIGBREAK at shutdown untested, no dispatcher before the exact trial command, GPU drill LATER (Qwen owns GPU1, GPU0 profile follows). t64-training 09:44: no freeze until the owner approves the exact screen and data.
- Tick A' prediction REGISTERED before any probe (8bbbd633; note 2026-10-25_tick_aprime_prediction_registered_v1.md): 10 blocks, FFN 1152, fast PI 774.476 ms [743.28, 805.67] EXTRAPOLATED against production-like 836.201 ms [826.92, 847.26] HELD-OUT-VALIDATED, difference -61.7 ms (-7.4%). Shapes A, B, C, H still need the named Tick extensions (coverage note ea1c8d74).
- WRX live: no trial or scoring running; GPU work held after a hardware-error stop (GPU2 bus 0x70) pending clearance. Nemotron fails the one-card fit; LFM2.5 and OLMo-Hybrid files absent.
- ChatGPT: queue C threads 01 to 17 harvested; 18 to 20 held by the daily cap until 10-26; queue D (20 files) staged in hold-until-1026, release job pid 70472.
- Earlier containment: Stage B 79 of 2,499 and Stage A 15 of 499 documents flagged at 80 or more shared 13-word shingles (sidecar f98545b1); report full and unflagged.
- Identity: Sonnet 5.5 effort low (owner 10-24). Hazards: heavy Mac CPU or pytest over one minute needs a mac-lead quiet window; Bash cd changes the primary directory (use absolute paths); Edit needs a prior Read; macOS sed -i needs ''; no timeout command on macOS; interpreter /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3.
- Do not stage foreign dirty files: tools/cache_sentinel/README.md, experiments/teacher_transfer_v1/student_teacher_vocab_map.py, benchmarks/n64 build outputs, docs/research_notes/CURSOR.rewrite-prompt.md.

## Open items
| id | requirement or task | owner | state | next action / trigger |
|---|---|---|---|---|
| A64 | Resume the distillation trials on the latest research and give the owner a report to review | t64-codesign, t64-training, wrx-lead | waiting | Plan note and both drafts carry the owner questions with defaults; chat the plan path to the owner; freeze needs the owner to approve the exact teacher screen and data; GPU drill and scoring wait on wrx-lead's clearance |
| A65 | Principled eval strategy using public benchmarks, fixed before trial metrics | t64-codesign | watch | Note 54c053c7 (768c2b71); instruments BUILT and tested; ladder scoring + control seeds wait for a GPU admitted by wrx-lead; pin MMLU, WinoGrande, BoolQ later; owner questions have defaults (public suite scope, reference ladder) |
| A66 | Pause and resume so a PC restart loses no work | t64-codesign, wrx-lead | waiting | CPU drills pass, elastic-depth gap F2 closed 03bab926; wrx-lead replied (plan note section 7): GPU drill LATER (hardware-error hold), reboot resumes nothing, SIGBREAK untested, dispatcher needs the exact trial command; no multi-hour trial before the GPU drill |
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
| P1 | Instruction-mix arm pre-registration draft needs the next amendment (UNFROZEN) | t64-codesign | watch | Amendment 4 written (d1945fc8) with the equivalence-margin power case and the validate_config negative-margin finding; to freeze: t64-training decides the one-line change (-1 < margin < 1, zero rejected) and the two-claim alpha split; owner questions at the draft's end |
| P2 | KD pre-registration draft v3 loss schedule (UNFROZEN) | t64-codesign, t64-training | watch | Draft v3 updated (2e0590ef): metric text, section 5a rule, trainer pin and flags, owner questions; the constant arm 0.45 was already in; values (delta, sigma_plan, stage limit) frozen only from measured CE-only seeds; freeze needs the owner's approval of the exact screen and data |
| P3 | Containment on training windows (agreed with t64-training) | t64-codesign | waiting | Mode BUILT ac19674c; goal 2 (10:25). Decoder + summary + rule committed 2dc4950f (rule declared before any result); scan waits for mac-lead's explicit release: public_sets.py contain-export then contain -mode exact and -n 8 shingles on the training windows; label INTERIM; mail t64-training |
| P4 | RSP probe arms S, C, D | t64-codesign | watch | Low priority, failed twice; re-nominate only if the owner returns to RSP probes (use the default interpreter) |

## Triggers
when wrx-lead gives the GPU drill slot (hardware-error clearance) -> run the drill of plan note section 5 with t64-training's trial command (three runs of about 200 steps), record PASS or FAIL, then ask wrx-lead for the boot dispatcher with that command.
when the teacher scoring table arrives -> review the ranking on full and unflagged panels; draft the teacher choice by the eval note layers; ask the owner by selector to approve the exact screen and data before any freeze.
when a GPU is admitted for CE-only control seeds -> measure the seed spread and replace the assumed 0.008 BPB in the power numbers.
when a GPU is admitted for the head quality trial -> pre-register one screen first, then run the rank-128 head versus dense head student trial.
when mac-lead sends an EXPLICIT release or window-ended notice (its 10:43 peer mail: conditional Qwen Speed A/A window 10:50-11:20 PDT; hold builds, tests, Ares/Metal and heavy CPU until that notice; the Go scan is held, nothing is rescheduled by me) -> run the two scans of docs/research_notes/2026-10-25_public_set_containment_q16_mix_v1.md section 4 (decoded Q16 mix at AI_Agent_Runtime/tmp/t64-codesign/containment/q16_train_text, items at .../containment/items, binary .../containment/contain; -w 4 under nice; stop at once if asked), run contain_items_summary_v1.py, fill section 5, point the eval note's open line at the note, mail t64-training the path and sha.
when 10-26 00:00 PDT arrives -> confirm release job pid 70472 returned the 20 queue D files, else move hold-until-1026 files up one level; re-review D against all results.
when a ChatGPT thread lands -> harvest it into the disposition note, re-read before trusting, add evidence blocks to the staged D files.
when the KD freeze packet is ready -> pin trainer ae349a1b for flat-depth KD and CE arms (elastic or looped arms: 03bab926 or later; t64-training mailed 10-25 10:24), apply the 5a rule to the measured CE-only control seeds, list the owner questions of draft v3 section 9.
when the owner returns to RSP probes -> re-nominate the S, C, D arms.
when this goal is met -> herdr-goal replace with the next own-action item (Tick question on prefill and resident looped core; containment scan after mac-lead releases heavy CPU); never just clear.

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
