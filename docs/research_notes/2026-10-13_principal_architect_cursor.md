# Principal architect cursor (live; overwrite in place; history in ULTRA_DECISION_LEDGER.md)

Decision notes: `2026-10-13_principal_architecture_assessment_and_long_queue_v1.md`, `2026-10-14_principal_architecture_thinking_v2.md`, `2026-10-15_redteam_synthesis_colibri_flash_gemma.md`, `2026-10-15_wrx80_engram_training_recommendation.md`, `2026-10-16_pre_coordinator_resume_synthesis.md`.

## OWNER ASKS (O-052: read at restart and before ending a turn; owner words -> where recorded -> status)
- "Tensor64 = primary AI-job bid; top lane, rigor and evidence first; Lead on Opus high" (10-19 via z-agent Lead) -> memory
  user-tensor64-career-bid, cursor 03:35 -> STANDING.
- Delegate bounded work to Codex gpt-6-luna; Claude quota is the constraint (10-19) -> CLAUDE.md -> STANDING.
- Selector 09:35 KEEP L258 (6 trained loops) -> ledger 09:35 -> RUNNING on 3090, ETA ~19:30, then direct evals + grade.
- 10:00 "NVM is never a blocker; copies always run" -> memory feedback-nvm-never-a-blocker -> G2 copy DONE (verified 284/284).
- OWNER O-054 ~20:16 10-19 (verbatim, relayed by z-agent Lead; z-agent OWNER_REQUIREMENTS aa74566): "please find and eliminate all
  the rules that say that we can't run a disc copy during tape work or GLM runs. This is not according to my owner requirements. The
  NVM array has ridiculously high bandwidth and I would much rather encounter issues to debug, which I don't think will occur." ->
  DONE: the 10:10 measured-profile exception and the "after physical17" copy wait were removed from this cursor and memory;
  ledger 20:2x supersedes ledger 10:10. Disk copies/hashes/bulk I/O never wait for tape, profiles or GLM.
- 10:05 G2 build moves to WRX80; Qwen3.8-Flash-Next label pilot CPU-only now; free GPUs go to Qwen labeling, IF arms outrank it
  -> ledger dded265, cursor 10:05 -> pilot DONE 976/976; SUPERSEDED by owner 15:45 "Labels from existing scores" (Qwen calibration
  only): cuda:1 now runs T64 DPO; wrx80-lead told 15:57.
- GLM Full r3 stays on f7b690a; next GLM Full run = brief be3e1df alongside tape (owner go) -> ledger 09:15/13:30 -> DONE, graded.
- 12:10 checkout selectors: n64-research, t64-ml-research, Tensor64-Private/catalog stay local (allowlist); tmp-t64 quarantined,
  owner deletes after review -> z-agent 9a32fe4 -> DONE (owner review of recovery/tmp-t64-20261019 PENDING, owner's).
- 13:20 research topics picked: IF-lever GLM shadow + dedup card -> ledger 13:25/13:30 -> DONE.
- Selector 13:46:57 "Authorize Mac CPU smoke (Recommended)" for luna-dpo -> receipt 7ecf5ab (miner + 2 trainer smokes on CPU)
  -> DONE.
- OWNER 14:5x 10-19 (P0, verbatim): "Is there anything we can do to make the model larger and more capable before we invest in much
  more highly detailed training? Are we fully utilizing the compute of both CPU and RSP to the extent it could be conceivably valuable,
  pegging the data transfer busses (both RDRAM and PI Bus), using the full space of SC64 SDRAM and ideally SD Card space up to 512MB,
  etc? Do we need a more senior analysis from Sol 6.1 xhigh or potentially even a scoped Cloud Fable 5 run, or more GLM Full runs
  focused on this question of maximizing model size and capability within the 1-1.5 tok/s target? Does our simulator allow us to
  iterate on more model design concepts accurately? Let me know if you need an N64 reset. Are we researching broadly enough in terms
  of prior art on both model architecture and training data? Are we using the available compute effectively for experiments? Feel free
  to aggressively deploy sub-agents or even launch long-running peer agents to coordinate. Tensor64 is my highest priority project and
  I'm concerned that we are missing upstream insights. Make a plan to address all of these questions systematically without forgetting
  any of them, including across your self-handoff and clear window."
  -> plan doc docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md (Q1-Q9 tracker) -> IN PROGRESS.
- OWNER SELECTORS 15:3x 10-19 (verbatim): (a) reviewers = "GLM Full + Sol 6.1 xhigh (Recommended), Add one scoped Cloud Fable 5
  run" -> AUTHORIZED all three. FABLE CONDITIONS (option description, verbatim): "Paid. Runs only as an adjudicator after GLM
  and Sol, on the questions where they disagree. One run, capped brief." The 16:58 parallel launch missed order + scope
  (z-agent trace docs/research/fable-condition-trace-20261019.md). Fleet rule (9ec4fde): re-read the authorizing option text
  verbatim right before any paid run -> plan W4 (t64-codesign). (b) training gate: "I think it makes sense to
  keep some training running, but most important of all, put the pedal to the metal for maximizing the size and quality of our
  training data set. That work seems to have been moving much too slowly. How can you make that go as fast as possible?" -> NEW P0
  data acceleration (plan W7) -> answer owner + act -> IN PROGRESS. (c) coordinator: "Describe to me what the capacity study is and
  we will decide" -> describe in chat + selector -> PENDING owner decision.
- OWNER SELECTORS ~15:45 (verbatim): capacity = "Dedicated Capacity Lead, Opus high (Recommended)"; data speed = "All four below
  (Recommended),More WRX80 CPU for data,Labels from existing scores,Parallel Luna workers + early fetch" -> plan W7 -> TO DO (ask WRX80
  Lead for ~20 threads; tell Data Lead: classifier-score labels, Qwen calibration only; Luna workers G3/root/locked-eval/receipt/50B
  trainer support; start 150B superset fetch now).
- OWNER ~15:47 (verbatim, interrupt): "For the new capacity worker, I suppose it is effectively the ML Model Researcher / Co-design lead,
  no? Should they run at Opus Extra and manage the coordination with Sol 6.1 xhigh and GLM?" -> selector ~15:50 (verbatim): charter
  "Yes, as described (Recommended)"; effort "Opus xhigh (Recommended)" -> LAUNCH "T64 Co-design Lead: model research + N64 co-design"
  (Opus xhigh; owns capacity study W1/W2/W4, simulator, RSP/PI/SD kernels, N64 probes, architecture choice, GLM Full + Sol 6.1 xhigh +
  one scoped Fable 5 reviews; specs+appends its proxy jobs, T64 Lead keeps lane priority) -> DONE 15:45: LAUNCHED t64-codesign
  (claude w1:pJ, charter 2026-10-19_codesign_lead_charter_v1.md 0e9d7e1); z-agent Lead told.

- OWNER ~16:20 10-19 (verbatim): "Do we have enough information to discern the value of GLM flash compared to GLM full? Relatedly,
  how do their performance compare in terms of runtime, etc?" -> answered in chat (NO: 2 matched pairs, single samples, non-blind;
  runtime Flash ~2.4x faster/token on WRX80). Selector ~16:25 (verbatim): "Add Flash to review (Recommended)" = blind Flash on the
  capacity W4 brief with Full/Sol/Fable, graded per question + checked predictions -> sent to t64-codesign (owns W4) with the owner's
  words -> PENDING (its W4), then model_fit.json rows via z-agent Lead.

- OWNER SELECTOR ~21:15 10-19 (relayed by z-agent Lead, verbatim): "Targeted trial (Recommended)": "Only where it might beat
  GLM/Qwen: one T64 concise-rewrite teacher check (it claims shorter outputs) plus a non-blocking seat in a later T7 panel
  round." (DeepSeek V4.1 Flash 1017; basis = our 10-17 teacher landscape ranks it first for brevity, unmeasured.) -> MINE: own the
  concise-rewrite teacher check when the 1017 weights + a Mac Host Lead window exist; check spec proposed by Luna desk study
  zd 20261019-211427-b948 in z-agent docs/research/local-model-matrix/ (review it, compare vs GLM/Qwen on the same prompts) ->
  WAITING (weights + window; Mac Host Lead asked by z-agent Lead).

- OWNER ~22:3x 10-19 (relayed by t64-codesign, verbatim): "Should we consider a 16K tokenizer, or at least compare the quality to
  an 8K one? It sounds like moving the trainer model to the same tokenizer is likely the better option, I don't think we should
  train our own teacher. Can you prove that this can work well and keep the quality of the model? Launching work stream to choose
  and compare potential trainers. Evaluate things like compute and quality. Imagine that you have any of the resources on either of
  the workstations available." Selector (verbatim): "Queue it now" - "Ask the T64 Lead for the next free GPU slot for both arms
  tonight, before the plan lands; risk: the 16K tokenizer build gets designed in a hurry." -> MINE: 16K tokenizer built like the
  8K (only vocab differs), two L255-recipe arms at 650M tokens on the identical byte stream, scored in bits/byte (fixed val +
  G1 val view), MC600 secondary, bytes/token report -> t64-codesign -> ANSWERED 12:4x 10-20: ledger d49023d = INCONCLUSIVE by the pre-registered rule for T12 and T16; the pre-registered G1
  view is length-extrapolation noise (T08/T08b differ 0.283 bpb); POST-HOC in-window gain for larger vocab (16K: val +0.0077, in-window G1 +0.0150 bpb, MC600 chat +0.030) = weak signal, N64 cost to t64-codesign. Teacher transfer = t64-codesign (zd
  20261019-222117-74ed); NO own teacher training (owner).
  OWNER ~22:3x (verbatim, relayed): "You can try 12K if that makes more sense" -> arms T08 (fresh 8K control) + T12 first, T16
  third; byte-matched; Luna xhigh zd 20261019-222545-821d (task 9b7fb16) builds tokenizers/data/bpb scorer/queue rows on CPU;
  I review, append after W5 rows. WRX80 Lead asked for <=8 CPU threads. WRX80 Lead APPROVED: <=8 thr BelowNormal, free RAM >=32 GB, T: I/O
  <=200 MB/s, tripwire drop to 4; split Data Lead 18 + Luna 8 after GLM unloads (both told).
- OWNER 23:1x (verbatim): "Do we expect all GPUs to be well utilized?" -> answered: no, gaps (3090 idle since GLM Flash r2 ended
  clean 22:42; 4090s idle after W5 ~00:30 until tokenizer build). Fill: 3090 GO from WRX80 Lead -> L256 IF transfer RUNNING
  (launcher 54d9552, pid 54176, direct\L256_sft_dpo; rule pre-registered in its docstring); next 4090 fillers: tokenizer arms,
  on-policy DPO from s50 (pre-register first), 2 extra L255-recipe seeds (seed-noise) as lowest backfill.
  23:3x: wave33 APPENDED (L255s2027 = L255 recipe, train seed 2027, + MC600 + IFEval-lite rows; ~4.5 h on one 4090 after W5).
  When tokenizer rows land, --set-priority them ahead of anything not yet started.
- POST-W5 GPU PLAN (pencilled 22:5x; nothing queued until run sheets arrive): (a) tokenizer arms T08+T12, then T16 (~1 h each);
  (b) t64-codesign eval instrument v1 (owner selector 22:0x; scoring L255/L257/L256 forward-only <1 GPU-h; seed-noise check:
  answer which multi-seed runs exist, W5 X0 has seeds 1996+1997 at 50M/200M, else 2 more L255-recipe seeds); (c) t64-codesign
  teacher-on-8K transfer (owner 22:3x; plan 965e735 Qwen3.5-0.8B/2B-Base): Stage 2 baseline BPBs ~2 GPU-h, Stage 3 ~30 GPU-h 4090
  gated on Stage 2 -> needs a lane plan when its gate passes (likely one 4090 for ~1.3 days).

- OWNER 00:05 10-20 (verbatim, mid-turn): "Would it help our training effort in any appreciable way if I added my two 8GB 3070 and an 8GB
  2080 to a machine? What about AMD cards? I have multiple Vega units, an RX 5700XT, multiple RX 580, etc. Alternatively, is there a cloud
  GPU offering that could be compelling for the type of performance we need?" -> answered in chat (3070s modest + class-limited, 2080 and AMD
  no, cloud not compelling for the experiment loop; matches 10-18 Q10 "not yet, run > ~2 days"). Selector (verbatim): "Scope a cloud trial
  plan, I'm asking without the hardware install being the issue. I have plenty of PSUs and PCIe switches if there is benefit." -> PLAN
  2026-10-20_cloud_gpu_trial_plan_v1.md (NO spend; section 6 = local 8 GB card benefit, owner did not select the install check); Luna
  provider survey zd 20261020-000816-29b2 (task 2026-10-20_luna_task_cloud_provider_survey_v1.md, no signup/spend) -> RUNNING; then
  paid trial needs a selector with the cap (plan section 7) -> PENDING. If the owner later wants the 3070s: ask WRX80 Lead (slots/PSU),
  add an 8 GB small-lane class (micro-batch 32 x accum 16) to the queue.
- OWNER (agy transcript sweep, ~10-1x, verbatim, relayed by z-agent Lead 10-20): "Continue training all the candidates. Optimize the
  kernels for the MoR training. Is there any objective comparison for how acceptable these loss or perplexity numbers are?" ->
  comparison ANSWERED (z-agent Lead); kernel optimization NOT DONE (no commit; trainer is eager PyTorch, only fused AdamW) -> STILL
  WANTED: next step = Luna profiling task on a free GPU (torch profiler on the 112M looped step; try torch.compile/CUDA graphs; gate =
  100-step loss within noise); plan section 8. Candidate training continues (queue).
- OWNER SELECTOR 06:47 10-20 (verbatim answer, restart #17 O-052 check): cloud trial question -> "Hold, test torch upgrade
  (Recommended)" = "No spend. Test a newer torch with torch.compile in a separate local venv on one idle 4090, then revisit cloud after the
  tokenizer verdict. Nothing is bought." -> task 2026-10-20_task_torch_upgrade_compile_test_v1.md, zd 20261020-070745-994a (Sonnet, pane wB:pA)
  -> RUNNING (venv first, GPU phase waits for an idle 4090); cloud stays on HOLD until the tokenizer verdict + this receipt.
- OWNER 10-20 (relayed by z-agent Lead, verbatim): "Route research back towards Luna with appropriately set goals to motivate it." ->
  research tasks go via `zd send --auto research-survey` with a goal + depth bar (done for the cloud survey) -> STANDING.
- OWNER SELECTOR ~12:58 10-20 (verbatim): cloud trial revisit -> "Re-run compile with seed 2 first" = "No spend. Re-run the 200M compile parity with a
  second seed on an idle 4090 (about 1-2 h of GPU) to see if the step-150 loss-curve gap is noise, then decide on cloud." -> pre-registered in
  ledger + task 2026-10-20_task_torch_compile_seed2_and_profile_v1.md -> RUNNING/PENDING (cloud stays on HOLD until its receipt).
- OWNER ~13:0x 10-20 (verbatim, mid-turn): "Great, please make sure to continue working on optimizations. This is a significant win to just be
  calling torch.compile — any other wisdom or research on how to improve performance of our workloads? Make this a persistent, long-running
  part of your responsibility." -> STANDING PROGRAM: docs/research_notes/2026-10-20_training_perf_program_v1.md (ranked lever backlog, one
  measurement protocol, status table) + goal text goals/t64-lead.txt (replaces the finished tokenizer goal) + Luna prior-art survey; one ledger
  entry per lever adopted or rejected; I never close it myself (owner decides) -> ACTIVE. Absorbs the 10-1x "Optimize the kernels for the MoR training".

- OWNER ~14:2x 10-20 (verbatim, mid-turn): "The SC64 physical hardware is busy running "Tensor64 SOL5 Benchmark", seemingly multiple times. Is anyone using the hardware and can it be freed up? Can we make sure the title is updated correctly and the benchmarks are not repetitive? Where do we stand on RDRAM testing? I am at the machine and can perform any resets so risky tests are fine. Also, other agents would like to get some testing runs in, for the music and visualizer work." -> FOUND: t64-codesign's scratchpad loop sol6_ab2.sh (pid 6492) holds the SC64 lock via run_sol5_pipeline_v1_physical.py (5 sol5/sol6 A/B pairs, ~4.3 min each back to back since 13:38, last pair ~14:31; lock action string + ROM title say SOL5 for sol6 builds); relayed verbatim to t64-codesign 14:2x with 3 requests (stop repeats after the in-flight run + yield lock to music/visualizer agents; fix labels; one bounded RDRAM slot for VI-blanked decode probe + ROM B v2 P5 ring + anything held back as risky, owner at machine) and a REPLY NEEDED (lock-free time, label commit, RDRAM slot plan) -> ANSWERED 14:3x: t64-codesign replied (peer relay, verified by me: lock file empty, batch.log ended 14:26:55, label commit 0819c53 on main): console FREE since 2:27 PM, loop ended after its 20th pre-stated session (20/20 strict pass), labels fixed, future loops leave >= 60 s gaps, ROM B v2 P5 1/3 failure CLOSED (1537efd fix, B v3 24/24 f4b5604); plan = ONE <=45 min RDRAM slot AFTER the music/visualizer sessions (SOL6 per-shape bench, VI-off decode A/B, timing-tuning probe; owner at machine for a reset); owner told in chat; music/visualizer agents are not herdr panes so the OWNER must tell them it is free. RDRAM status for the owner: B-P1 inventory + B-P2 s1/v2 + EBUS A-P1 done (rdram_physical_answers_v1.md; 9th bit closed, capacity gain 0), W7 overlap 5/6 sessions (B3 failed, ROM B v2 pending); next = VI-blanked decode probe, SIM v2.4 VI term. I do NOT own the console (codesign does); never kill its loop myself.

- OWNER SELECTOR 14:3x 10-20 (verbatim answer): cloud probe -> "Authorize $30 probe (Recommended)" = the full option text now in the ledger entry 'OWNER AUTHORIZATION + PRE-REGISTRATION, CLOUD GPU PROBE' (RunPod Secure, 4090 + 5090 + H100 PCIe, six 100-step runs, per-second billing, verify classes + cost first, hard cap $30 all-in, destroy everything, owner creates the account and key, no longer run) -> package prep Luna zd 20261020-143146-10c9 (pane wB:pK, task 2026-10-20_task_cloud_probe_package_v1.md, CPU only) -> key location /Volumes/NVM/AI Agent Runtime/state/runpod/ (owner puts it there) -> NOT RUNNABLE until the account/key exist: ASK the owner for the account + key when the package receipt lands (selector), re-read the option text verbatim right before any paid run.
- OWNER 14:3x 10-20 (verbatim, mid-turn): "Are we pretty sure this is the most suitable service, any other research needed? Comfortable with the proposal if so." -> answered in chat: RunPod Secure is the best fit on the public evidence (only candidate with 4090 + H100/5090 in one per-second catalog, dedicated capacity, custom images, no egress fees; Lambda/Hyperstack lack 4090; Vast cheaper but marketplace host risk); not tested; the probe's pre-launch checks verify classes/billing/min prepay; no more research needed -> DONE.
- OWNER 14:3x 10-20 (verbatim, mid-turn): "The cloud 5090 is indeed an interesting potential comparison if what we need is compute without more memory. Separately, is there a way our training could benefit from using more VRAM, even on our 4090s, or on H100 etc? Should we consider A100 or any other cheaper cloud resource?" -> answered in chat from survey v2 (VRAM is not our limiter; levers = several jobs per GPU [local Part 3 measuring now, S >= 1.15 rule], larger micro-batch [128x4/32x16 compiled probes pending], bigger models only for the 817M/capacity arms; A100 80 GB SXM modeled 1.71x at ~$0.94/B vs 4090 $0.50/B and 5090 $0.44/B = dominated, not added; cheapest tokens = 4090/5090 class) -> OPEN FOLLOW-UP: one-line selector for a 'N concurrent runs on one H100/5090' add-on to the probe AFTER the local multi-job result (it is outside the six-run authorization, needs new owner text).
- OWNER SELECTOR ~15:0x 10-20 (verbatim answer to "...Do you want to create the RunPod account and key now so the probe can run?"): "Can you get Luna Medium to create the account for me?" -> package receipt 10c9 landed (docs/research_notes/2026-10-20_cloud_probe_package_receipt_v1.md; est. $2.75-$6.48 all-in vs the $30 cap); STAGE 1 dispatched: zd 20261020-150239-bbbf (Codex Luna MEDIUM as the owner asked, pane wB:pN, task 2026-10-20_task_runpod_account_signup_v1.md, commit 4074eba): account via Continue-with-Google on the owner's signed-in browser, stops at any payment/phone/KYC/auto-recharge, never touches funds or API key. The owner must add the prepay (<= $30, no auto-recharge) by hand; then STAGE 2 (API key into /Volumes/NVM/AI Agent Runtime/state/runpod/api_key via pbpaste, never printed; read-only API check) by a separate message from me; paid runs still need the verbatim re-read of the $30 option text. This delegation is for the account only, it is not a new spend authorization -> IN PROGRESS.
- OWNER 15:0x 10-20 (verbatim, mid-turn): "It seems like the N64 is maybe stuck, it has some graphical stuff onscreen but not much, let me know if it needs a reset." -> my read-only check: t64-codesign slot3 (v7 shape batch) last END 15:02:08, 6 sessions rc=0, no lock holder; relayed verbatim to t64-codesign (wA:p1) with a REPLY NEEDED: run scripts/sc64_console_reset.py after the batch and say whether the console responds or needs a physical reset; then tell the owner in chat -> ANSWERED 15:0x: t64-codesign (peer, verified by my own check of slot3.log earlier) reports console RESPONDS, no physical reset: v7 batch closed 15:03:09 (10/10 PASS, each AUX-rebooted), sc64_console_reset.py -> cart identify SCv2, 'SUCCESS: Console reset and verified responsive'; the screen is the boot/menu idle after the reboot, not a hang; console released to the Neural Dream (music/visualizer) agents. Owner told in chat. CORRECTED 15:2x (peer t64-codesign, not the owner): ROOT CAUSE of the 14:2x 'SOL5 Benchmark multiple times', the 15:0x 'N64 maybe stuck' screen and Neural Dream's 'visualizer still visible': sc64_session teardown's AUX reboot is a warm reboot into IPL3 that boots the ROM still staged in SC64 SDRAM (sc64aux.c:342-394), so every teardown RESTARTS the last ROM unattended; console healthy, no power cycle needed (owner may power-cycle for a blank screen); SC64_DEVICE_SHARING_PROTOCOL.md:91 is wrong. Fix = zd 20261020-152003-b85b (task 786d326): blank 'T64 IDLE (PARKED)' ROM uploaded at teardown, env T64_SC64_TEARDOWN_PARK=0 opts out; codesign reviews and tells me before it changes everyone's teardown. Owner told in chat 15:2x. UPDATE 15:5x (peer t64-codesign, not the owner): the park teardown is LIVE on main (7069211, reviewed OK by codesign): teardown uploads the pinned 'T64 IDLE (PARKED)' ROM (VI_CTRL=0), falls back to the AUX reboot, worst case 13 s, opt-out T64_SC64_TEARDOWN_PARK=0, sc64_console_reset.py parks too; console acceptance runs inside codesign's VI-mode decoder A/B (8 sessions, ~45 min from 15:5x); owner-visible effect = screen goes dark after each session instead of rerunning the last ROM; codesign confirms the result. CORRECTION 15:5x: the first real teardown fell back to the AUX reboot; effect NOT yet delivered (see handoff block). (the console is codesign's, I do not reset it).
- OWNER SELECTOR 15:1x 10-20 (verbatim answer, restart #26): RunPod account blocked (Luna medium bbbf found no browser surface and stopped before the Terms click; receipt 2026-10-20_runpod_account_receipt_v1.md, nothing entered) -> "I sign up myself (Recommended)" = "You go to runpod.io, Continue with Google, accept the Terms, and add a prepay of at most $30 with auto-recharge OFF (about 3 min). Then tell me; I send Luna the API-key step. Nothing else changes, no spend until the probe runs." -> OWNER-SIDE (15:1x mid-turn owner Q "Google or GitHub signin? Normally I'd use just email": answered in chat: email is fine, any method works, nothing downstream depends on it; turn on 2FA; no auto-recharge); when the owner says it is done: stage 2 (API key) by a message to bbbf (wB:pN) or a fresh Luna with the key task, then the verbatim re-read of the $30 option text before any paid run -> WAITING on owner.
- OWNER ~15:00 10-20 (verbatim, relayed by wrx80-lead via SendMessage, peer): "Can you allow the job to run the CPU to 100% and compete with other workloads on the CPU, maybe just set a lower priority than the training jobs? Also, can the training jobs be optimized to use the CPU more efficiently? Let's of course ensure torch.compile is being used and anything else." (job = Qwen3.8-Flash-Next CPU-decode server; WRX80 Lead sets it to Idle priority below the BelowNormal training and restores the Data Lead 18-thread cap ~15:25.) -> MY PART = the training jobs' CPU efficiency: new lever L19 in the program doc (train_t64cs.py main process 33 threads BelowNormal ~24 % of the 16C/32T host with the Data Lead at 4 threads; check torch.compile on EVERY long run [queue rows are still eager on torch 2.3.1: ties to the L1 queue integration], OMP/MKL/torch.set_num_threads caps vs oversubscription, data sampler/tokenization CPU, pinned memory/persistent workers, per-step host syncs [L2], CUDA graphs [L4 blocked]); measure CPU-seconds per 1M tokens eager vs compiled before/after; no host change needed from the WRX80 Lead unless affinity/priority -> IN PROGRESS (dispatch with NEXT (a)).

- OWNER 3:50 PM PDT 10-20 (verbatim, relayed by the Tensor64 data lead via SendMessage, peer, not the owner): "Start using the new dataset even before reaching 50B and keep going." -> G2 root BUILT (WRX80 F:\Tensor64\g2\out\g2_root_a, t64-document-superset-root-v1, 35,845,585 docs, 43,099,648,366 tokens, frozen 8K tokenizer, 4 sources dclm_edu0/fineweb_dedup0/cosmopedia0/wikipedia_en0); locked-eval pass still running (6.9B of 43.1B scanned, ETA ~6:00 PM PDT) and it rewrites sidecars + manifest LAST: DO NOT pin the manifest before it ends. After it ends the data lead builds capped views (weights dclm .387 / fineweb .500 / cosmo .08 cap / wiki .033; train budget 38B, val 200M, seed 20261020; specs experiments/t64_quality/view_spec_g2_{train,val}_v1.json) and sends me view paths, token counts and SHAs. Common Corpus family (OCR-noisy 1700s-1920s) stays out of the default view; G3a/G3b/Pile roots append later by ordinal. -> MINE (training side): when the view message arrives, pre-register the first G2-data wave (recipe/arm choice, compiled stack once L1 queue integration lands, val = the G2 val view plus the frozen fixed-val for continuity), take lane priority with t64-codesign, append rows; until then nothing to launch (no manifest pin before ~6 PM). No reply was needed -> RECORDED 3:5x PM, pending the view message.

- OWNER 16:1x 10-20 (verbatim, mid-turn): "How is runpod?" -> answered in chat (see LIVE 16:1x block) -> ANSWERED.
- OWNER 16:1x 10-20 (verbatim, mid-turn, two messages): "I added the $30 in credits" then "Actually the payment just failed I'll fix it" -> prepay NOT in place (the MCP shows no balance, so even a success is unverifiable by me; the owner's word is the evidence); no prepay selector was sent (moot). OWNER-SIDE: fix the payment (<= $30, auto-recharge OFF). When the owner says it went through: stage 2 = API key into /Volumes/NVM/AI Agent Runtime/state/runpod/api_key (owner creates it in the console; a Luna/Sonnet worker places it via pbpaste, never printed), then the verbatim re-read of the $30 option text + quoted hourly price before ANY paid call. No agent touches funds. -> WAITING on owner.

- OWNER 16:2x 10-20 (verbatim, mid-turn, after "Payment done" [the earlier "payment failed" was fixed]): "OK, can you run the test now? Payment done" / "Ideally use a real test that will help us move the project forward" / "feel free to coordinate with co-design lead. Make sure useful training data is available, etc." -> RELAYED verbatim to t64-codesign (wA:p1, REPLY NEEDED: the one real <= $30 test, public data it needs, whether the 100-step speed probe goes first) and the data lead (w8:p1): the data lead ANSWERED 16:1x (SendMessage, peer): slice doable from G2 public sources only, locked-eval pass must finish first (14.6B of 43.1B at 4:08 PM, ETA ~6:15 PM), 2.0B-token train + 75M val at the G2 weights, exporter by Luna (w8:pB, zd 20261020-160918-e6f4), tokens only, ~4.3 GB at F:\Tensor64\g2\out\pod_slice_v1 (WRX80), finished ~8 PM PDT; NOT cleared: retro family, Common Corpus/Pile historical, anything private/persona (none in G2); G2 is third-party copyrighted web text (FineWeb-Edu ODC-BY, DCLM-Edu CC-BY-4.0, Cosmopedia ODC-BY via Mixtral, Wikipedia CC BY-SA) -> THE OWNER MUST ACCEPT THAT FOR A RENTED POD: put it in the selector text. Codesign reply PENDING. NO SPEND: the authorization is six 100-step public-FineWeb runs; a real test needs a NEW selector text; the API key / MCP-access question is unanswered (the owner REJECTED my 2-question selector 16:2x [Cloud test + Access]: do not re-send it; fold both into ONE selector with the codesign plan as the text) -> WAITING on codesign, then one selector.
GLM CONTACT (17:0x 10-19): Mac + WRX80 GLM leads MERGED (owner request) -> one GLM Lead = herdr `glm-lead` (pane w1:pK, Opus
high); send GLM prompt requests/grades there, prompts only at launch time. Old "GLM-Mac Lead" retired.

- O-052 SWEEP (z-agent-lead 18:0x 10-19; owner words in /Volumes/NVM/AI Agent Runtime/transcripts/derived/relay-20261019/t64.md):
  (a) OWNER 10-09 07:57/07:59 (verbatim): "Can you generate commands for me to run as a human that don't need to stop at
  robots.txt?" / "Please launch the command now, mechanically under my specific human direction." -> launched 10-09 08:00
  (human-mirrors/private/2026-10-09/launch.json); n64dev DONE (10 files); n64brew INTERRUPTED 09:34 10-09 (901 files, never
  resumed) -> mine; DONE 10-20: the 23:48 relaunch FINISHED 23:57 PDT (347 files, 14 MB; 1,828 files total; only 404s on missing wiki
  pages), recorded in HUMAN_MIRROR_STATUS_2026-10-19.md. (Luna zd 20261019-180423-065b resumes the same command + writes HUMAN_MIRROR_STATUS_2026-10-19.md.)
  UPDATE 20:55: 065b stopped (original argv never recorded). OWNER SELECTOR ~20:55 10-19 (verbatim): "Relaunch rebuilt command
  (Recommended)" - "Luna runs wget --mirror -e robots=off with page requisites, a 1 s random wait and the same start page and
  output folder. Keeps the 901 files and fetches the rest. Runs for several hours against n64brew.dev. The rebuilt command is
  saved in the launch record." -> task 2026-10-19_luna_task_n64brew_mirror_relaunch_v1.md, zd 20261019-204715-017f FAILED 20:47
  (Luna stopped on the upstream-guard; the cursor wrongly said RUNNING) -> LAUNCHED BY LEAD 23:48 PDT: same argv via
  moshi_visible_run (pid 69215, tab wB:t6), launch.json relaunch_20261019, HUMAN_MIRROR_STATUS_2026-10-19.md written -> RUNNING;
  check `pgrep -f "wget --mirror"` and the log tail ("FINISHED" + "Downloaded:").
  (b) "Locate, improve, and maintain N64 reference skills and source mirrors" (sweep title; its quoted words are other lanes')
  -> 45 skills in /Volumes/NVM/n64-research/skills, last updated 10-10 (d0c6e86), not refreshed with SOL5 / SD-measured /
  RDRAM-probe findings -> OPEN: maintenance assigned to t64-codesign (N64 co-design owner) with the X2 smoke message.

## HANDOFF 2026-10-20 ~16:30 PDT (restart #28 -> #29, O-046 self-clear at ~205k; machine clock ~16:12 at writing, stamps run ahead; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt (3,955 chars; the /goal limit is 4,000, a longer text FAILS; prev in tmp/t64-lead/t64-lead.goal.prev-1615.txt); `/goal` re-set OK ~16:2x; on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the LIVE 16:1x block for state (its findings still hold). The Stop hook keeps saying the standing goal is unmet: expected; record waiting states, no long foreground waits.
OWNER ASKS THIS SESSION (all in the table above): "How is runpod?" (answered); "I added the $30 in credits" then "Actually the payment just failed I'll fix it" then "OK, can you run the test now? Payment done" / "Ideally use a real test that will help us move the project forward" / "feel free to coordinate with co-design lead. Make sure useful training data is available, etc." (relayed to t64-codesign + data lead; data lead answered; codesign PENDING). The owner REJECTED my two-question RunPod selector (Cloud test + Access): do not re-send; send ONE selector once codesign's plan exists.
STATE: GPU 0 = 97f5 (wB:pM) optimizer pilot PHASE B (10 arms, started ~16:05, cap 100 min, task 5acc961, marker T:\z-scratch\t64q1\pilot_b_done_t64lead.txt, receipt 2026-10-20_optimizer_pilot_gpu_b_receipt_v1.md); GPU 1 = 5750 (wB:pD) L2/L19 series (arm A0a began 15:59, its l2_release_t64lead.txt gates 8f5d's L7b, wB:pJ); 3090 = WRX80 Lead's. ef45 (L1) done; queue empty/paused; RunPod: MCP live (0 pods, $0), owner prepay reported done, NO api_key file, no spend. Peer replies pending: t64-codesign (wA:p1) on the one real <= $30 cloud test. Monitor b73ndkf23 DIES at the clear: re-arm `/bin/zsh "/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r26/wait_my_receipts.sh"` (30 min; patterns cover optimizer_pilot_gpu, l2_l19_gpu, moe_l7b, queue_compile, runpod).
NEXT (in order): (1) 97f5 Phase B receipt: spot-check vs progress.jsonl with MARGINAL rates (scripts in tmp/t64-lead/r28: dump_a.py pattern + the awk-free python in the transcript = elapsed_k = tokens_seen/tok_s), apply the pre-registered rule (ledger 59ad5b4/f624f14 PHASE B paragraph: Delta_s for QAT on, f = max(0.0089, f_obs), QAT-off sign, ratio >= 0.90, zero non-finite; seed 2003 only by my decision), ledger entry, program row L18, PASTE the lever table. (2) 5750 L2/L19 receipt -> spot-check, ledger L2 + L19 entries. (3) 8f5d L7b receipt -> L7 verdict by the four pre-registered conditions. (4) L1 smoke + deploy (see LIVE 16:1x: the queue is a 5-min scheduled --tick, no restart; backup, copy bbe2e01+ queue file to T:\z-scratch\t64q1\repo\experiments\t64_quality\, append experiments/t64_quality/queue_long_v2_append_smoke_compile_l1.json, run on an idle 4090, tell the WRX80 Lead in a batched note). (5) RunPod real test: when t64-codesign replies (the one test, arms/tokens/GPU class/cost/decision rule), write ONE owner selector whose option text carries: the test, data slice (G2 public 2.0B-token slice at F:\Tensor64\g2\out\pod_slice_v1, ~4.3 GB, ETA ~8 PM, after the locked-eval pass ~6:15 PM), the copyright acceptance the data lead asks for (third-party web text from FineWeb-Edu ODC-BY / DCLM-Edu CC-BY-4.0 / Cosmopedia ODC-BY / Wikipedia CC BY-SA on a rented pod), cost vs the $30 cap, the access method (MCP sign-in vs API key), destroy-everything; then re-read the authorizing option text verbatim and quote the hourly price before ANY create; the old six-run text is the fallback. (6) G2 view message from the data lead (~6:15 PM+; do NOT pin the manifest early) -> pre-register the first G2-data wave, compiled stack once (4) lands. (7) Batched message to t64-codesign for queue rows once a lane has a stated end. (8) Backlog L5/L8/fullgraph/time-to-quality.
LESSONS: the logged tok_s is cumulative (the 97f5 receipt used it: marginal ratio 0.969 vs 0.956); Mac tests that stub a Windows call hide real failures: check the real call on WRX80 (vcvars argv-list bug, fixed bbe2e01); the WRX80 queue is tick-based; AskUserQuestion with several questions can be rejected: ask one question; /goal text limit 4000 chars.

## LIVE 2026-10-20 16:1x PDT (restart #28 after the self-clear; machine clock 15:58 at restart; SUPERSEDES the ~16:05 HANDOFF for state, its NEXT list still applies except where noted)
- O-052 CHECK restart #28: the last-hour owner inputs (15:55 "Repeat the sign-in link", two 15:56 callback URLs) were handled at restart #27 (first code failed, flow lost; second `authenticate` + callback completed the OAuth; the codes are spent, never reuse). VERIFIED LIVE 16:1x: the runpod MCP tools ARE live in this restarted session (the handoff note that a restart must redo OAuth was wrong): list-billing last 7 days = $0, 0 records; list-pods = [] (one 503 on the first call, retry OK); get-organization 503 (API-side, not retried). OWNER 16:1x mid-turn "How is runpod?" -> answered in chat (state: sign-in + MCP OAuth done, 0 pods, $0 billed, NO api_key file [dir /Volumes/NVM/AI Agent Runtime/state/runpod/ does not exist], prepay unverifiable by the MCP and unconfirmed by the owner, Luna's 2026-10-20_runpod_account_receipt_v1.md is STALE [written before the owner signed up himself; untracked, leave]; nothing runnable until prepay + key; no spend) + one selector on prepay -> record the answer here.
- GOAL REVIEW (O-053) restart #28: KEPT with two edits (RunPod sign-in/OAuth done, only prepay + API key remain; item (4) names the opt-in queue rows 93cc019/bbe2e01, worker not restarted, G2-data wave as first compiled wave); prev text tmp/t64-lead/t64-lead.goal.prev-1558.txt; `herdr-goal self` scheduled 15:59 (log state/z-agent/goals/herdr-goal.log).
- L18 PHASE A CHECKED + PHASE B DISPATCHED: 97f5 receipt (0b60aa4) vs raw progress.jsonl on WRX80: final loss and fixed-val NLL match for both starred arms. FINDING: the receipt's tok/s medians are medians of the logged CUMULATIVE tok_s (includes compile), so the 5e-4 arm reads 222,973 vs marginal 296,513 and NorMuon*/AdamW* reads 0.956 vs marginal 0.969 (median) / 0.967 (mean) over steps 100-350; still >= 0.90. A results: AdamW* 2e-3 (4.1041 G), NorMuon* mult 2.0 (3.7246 G), edges 4e-3 / mult 4 both worse; the 0.38-nat gap is on the TUNED seed 1996, QAT off: it says nothing until Phase B (seeds 1997/2001, QAT on). Phase B = 10 arms (8 + 2 recipe-lr AdamW QAT-on), task docs/research_notes/2026-10-20_task_optimizer_pilot_gpu_b_v1.md (5acc961), prompted to 97f5 (pane wB:pM) 16:1x, GPU 0, cap 100 min, marker T:\z-scratch\t64q1\pilot_b_done_t64lead.txt, receipt 2026-10-20_optimizer_pilot_gpu_b_receipt_v1.md; marginal tok/s required; NO verdict, NO seed 2003 by the worker. I apply the pre-registered rule (ledger 59ad5b4/f624f14 PHASE B paragraph) and write the ledger entry.
- L1 QUEUE COMPILE (ef45 receipt, 93cc019) REVIEWED: argv/env paths for existing rows byte-identical (tests cover wave27/33/34); BUG FOUND by a WRX80 CPU check: the `vc_env` path ran `cmd /c "call \"...vcvars64.bat\" >nul && set"` as an argv LIST, whose backslash-escaped quotes cmd rejects (rc 1, 0 env lines; the Mac tests stubbed the call). FIXED bbe2e01 (single raw command string; WRX80: rc 0, 89 env lines). WRX80 deploy check (CPU only, scratch T:\z-scratch\t64q1\l1_deploy_check_t64lead\, nothing in the live queue touched): the new module validates the smoke row, builds the compiled argv (`--compile model`, interpreter = 2.14.1 venv), env has INCLUDE/LIB, cl.exe on Path, one `Path` key. WRX80's running queue module is byte-identical to main before 93cc019 (md5 ff47b316...), so deployment = copy the new file + restart the worker in a quiet gap. NOT DONE: GPU smoke of the unappended row, deploy, worker restart (needs the WRX80 Lead; queue is empty; no worker process matched 'queue' at 16:00, find how it is launched before asking).
- L1 DEPLOY FACT (16:1x): the WRX80 queue is NOT a resident worker: scheduled tasks 'Tensor64 English Long CUDA Queue' / 'English Facts CUDA Queue' run `english_facts_venv python queue_english_facts_long_wrx80_v2.py --tick` every 5 min (PT5M), so a replaced queue file takes effect at the next tick; NO worker restart is needed. Deploy = copy main's queue_english_facts_long_wrx80_v2.py (bbe2e01+) over T:\z-scratch\t64q1\repo\experiments\t64_quality\ (keep a backup copy; the running copy equals main before 93cc019, md5 ff47b316...), append the smoke row, run it on an idle 4090 (after 97f5 Phase B; 100 steps, ~3 min), then inform the WRX80 Lead in a batched note. Queue is empty/paused now, import verified under the queue interpreter (Python 3.12.9).
- STATE 16:1x: GPU 0 = 97f5 Phase B (from ~16:1x); GPU 1 = 5750 L2/L19 series (arm A0a started 15:59 with CPU measurement; its l2_release_t64lead.txt then gates 8f5d's L7b); 3090 = WRX80 Lead's. Monitor b73ndkf23 armed (receipt blobs; 30 min, re-arm on expiry; script r26/wait_my_receipts.sh, patterns include optimizer_pilot_gpu, l2_l19_gpu, moe_l7b, queue_compile, runpod).
- NEXT: (1) 97f5 B receipt -> marginal-rate spot-check vs progress.jsonl, verdict by the rule, ledger entry, program row L18, paste the lever table. (2) 5750 L2/L19 receipt -> ledger L2 + L19 entries. (3) 8f5d L7b receipt -> L7 verdict. (4) L1: GPU smoke of the compiled queue row on a free 4090 after (1), deploy + worker restart decision with the WRX80 Lead. (5) G2 view message from the data lead (~6 PM+; do not pin the manifest earlier). (6) RunPod: wait for the owner's prepay + key answer; verbatim re-read of the $30 text before any paid run. (7) Backlog L5/L8/fullgraph/time-to-quality.

## HANDOFF 2026-10-20 ~16:05 PDT (restart #27 -> #28, O-046 self-clear at ~200k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt (updated at restart #27, prev in tmp/t64-lead/t64-lead.goal.prev-1545.txt; `/goal` re-set by the harness at ~15:47); on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 15:4x HANDOFF/LIVE blocks for state. The Stop hook keeps saying the standing goal is unmet: expected; record waiting states, no long foreground waits.
OWNER ASKS THIS SESSION (all answered/recorded): 15:18 RunPod "I sign up myself" + sign-in method questions (answered); 15:37 "Set up Runpod ... agent-setup.md" -> DONE incl. the OAuth: the owner opened my authorize URL twice and pasted the callback URL; first code failed (flow lost in session), second `authenticate` + `complete_authentication` OK; runpod MCP tools live in the session that did it (local-scope plugin; a restarted session must redo OAuth via `authenticate`/`/mcp` if it needs the MCP); read-only check list-pods [] and list-billing $0 (30 days); 15:40 console question (answered earlier; park-ROM correction GIVEN in chat 15:5x: dark-screen effect not delivered yet, codesign fixing); 3:50 PM PDT dataset ask relayed by the data lead (in OWNER ASKS table, pending the view message). "Repeat the sign-in link" -> done twice.
STATE at ~16:05: GPU 0 = 97f5 (wB:pM) optimizer pilot Phase A (first NorMuon multiplier done, second running at 15:47; receipt 2026-10-20_optimizer_pilot_gpu_a_receipt_v1.md); GPU 1 = 5750 (wB:pD) L2/L19 GPU series (ledger ae5136a; task b40a39b; writes T:\z-scratch\t64q1\l2_release_t64lead.txt when done; receipt 2026-10-20_l2_l19_gpu_receipt_v1.md); 8f5d (wB:pJ) holds the L7b task (e400edf: 4 compiled X3 arms at 200M tokens, starts only when l2_release_t64lead.txt is newer than 15:45 and GPU 1 is idle, cap 2.5 h, marker moe_l7b_release_t64lead.txt, receipt 2026-10-20_moe_l7b_paired_200m_receipt_v1.md, rule pre-registered in the L7 ledger entry); ef45 (wB:pP, Codex Luna) L1 queue compile CPU phase (task 974c4c2; receipt 2026-10-20_queue_compile_integration_receipt_v1.md; must not restart the queue worker). Queue paused and EMPTY (hold script pid 77248 until pilot_release marker or ~19:00). 3090 = WRX80 Lead's. Receipts arrive as peer prompts to wB:p1 and as files. Monitor bcodii083 DIES at the clear: re-arm `/bin/zsh "/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r26/wait_my_receipts.sh"` (patterns now cover moe_l7b, optimizer_pilot_gpu, l2_l19_gpu, queue_compile, runpod; 29 min, re-arm on expiry).
NEXT (in order): (1) 97f5 Phase A receipt: spot-check vs progress.jsonl (marginal rates!), then Phase B (`python3 scripts/optimizer_pilot_dryrun.py B --a1-result ... --a2-result ...`; re-check optimizer_flag_v1.patch applies to main after 06a12a9), verdict by the pre-registered rule (ledger 59ad5b4/f624f14). (2) 5750 L2/L19 receipt: spot-check vs raw logs, write ledger entries L2 + L19 (ae5136a rule), update program rows, PASTE the lever table. (3) 8f5d L7b receipt -> L7 verdict by the pre-registered four conditions. (4) ef45 receipt: review the diff on Opus (existing rows' argv/env byte-identical), then a GPU smoke of the unappended smoke row in a free slot, then the worker-restart decision with the WRX80 Lead (quiet gap). (5) Data lead's G2 view message (~after 6 PM PDT; do NOT pin the manifest before it): pre-register the first G2-data wave, lane priority with t64-codesign, compiled stack once (4) lands. (6) RunPod: owner prepay + API key file; then the verbatim $30 text re-read before ANY paid run; MCP create tools are live in the session that authenticated: no create without the re-read + quoted hourly price. (7) One batched message to t64-codesign for queue rows once a lane has a stated end. (8) Then backlog: L5 bf16 residual, L8 fused CE, fullgraph, time-to-quality levers behind L18.
LESSONS: a callback code is bound to the session's pending flow: if `complete_authentication` says no flow in progress, call `authenticate` again and have the owner redo it at once; give workers the pane id wB:p1 for receipts; the L7 receipt `tok_s` is cumulative: marginal rates only.

## LIVE 2026-10-20 15:4x PDT (restart #27 after the self-clear; machine clock 15:42 at restart; SUPERSEDES nothing below, adds to the 15:4x HANDOFF)
- O-052 CHECK restart #27: the five owner inputs of the last hour (15:18 RunPod "I sign up myself", 15:18 and 15:36 sign-in method, 15:37 "Set up Runpod ... agent-setup.md", 15:40 "Are you actually using the console? ... blank") are in the HANDOFF block's OWNER ASKS THIS SESSION (a)-(d) and the OWNER ASKS table (lines 129-131): all answered or recorded. OWED: one-line correction to the owner that the park ROM's dark-screen effect is NOT yet delivered (first real teardown fell back to the AUX reboot; codesign fixing) -> put it in my next owner-facing message.
- GOAL REVIEW (O-053) restart #27: UPDATED (result 1 L7 done: ledger ca4e12e PROMISING not adopted, L7b pre-registered; list is now optimizer pilot L18 -> L2/L19 GPU phase (5750, ledger ae5136a) -> L7b 200M MoE paired test -> L1 queue integration + L19 follow-ups -> RunPod $30 probe; adds the marginal-rate constraint and "I do not own the SC64 console"); prev text tmp/t64-lead/t64-lead.goal.prev-1545.txt; `herdr-goal self` started 15:4x (log tmp/t64-lead/r27/herdr-goal-restart27.log).
- LIVE 15:43: GPU 0 busy (97f5 optimizer pilot Phase A, 86 %), GPU 1 idle at 0 % between 5750's L2/L19 arms (lane1_release marker 15:35, series dir l2_l19_20261020 touched 15:41), 3090 = WRX80 Lead's (44 %). Queue paused/empty (hold script). Monitor bcodii083 re-armed (receipt blobs; 30 min, re-arm on expiry).
- 15:45 DISPATCHED L1 queue compile integration, CPU phase: zd 20261020-154449-ef45 (Codex Luna via --auto bounded-code, Claude weekly 30 % > glide pace, pane wB:pP, task 2026-10-20_task_queue_compile_integration_v1.md commit 974c4c2): opt-in row fields python/compile/compile_mode/vc_env in the long-v2 queue module, default OFF, byte-identical argv/env for existing rows (tests on the Mac), deploy notes + an unappended 100-step smoke row; it must NOT restart the queue worker (the worker keeps old code until restarted: my / WRX80 Lead's decision in a quiet gap). Receipt to wB:p1 (pane id given by addendum). Next after it: GPU smoke of the compiled queue row in a free 4090 slot, then restart decision.
- 15:5x DISPATCHED L7b (the deciding 200M MoE paired test, rule pre-registered in the L7 ledger entry): to 8f5d (pane wB:pJ, context kept) via herdr prompt, task 2026-10-20_task_moe_l7b_paired_200m_v1.md (commit e400edf): 4 compiled X3 arms (legacy/static x seeds 1996/1997), GPU 1, waits for 5750's l2_release_t64lead.txt newer than 15:45 + idle GPU, cap 2.5 h, marker moe_l7b_release_t64lead.txt, receipt to wB:p1. GPU plan: GPU 0 = 97f5 optimizer pilot (A, then B); GPU 1 = 5750 L2/L19 -> 8f5d L7b; queue stays paused/empty until these free (ask t64-codesign for rows in one batched message when a lane has a stated end).
- 15:5x RUNPOD: ran `authenticate` on the plugin MCP (installed local scope): returns an OAuth URL for the OWNER to open (it creates/signs in the account in their browser; no key, no spend); told the owner in chat with the URL; if the owner pastes a localhost callback URL, pass it to `complete_authentication`. DONE 16:0x: the first callback failed ("no OAuth flow in progress": the pending flow was lost in this session; that code was spent), a second `authenticate` + the owner's pasted callback URL completed it ("Authentication complete"); runpod MCP tools are live in THIS session only (plugin local scope). READ-ONLY check: list-pods = [] (no pods), list-billing last 30 days = $0 total, 0 records; the MCP exposes no balance/prepay figure, so the owner's prepay is unverified. NOT done: no create/mutate call, no feedback/journal/how-found calls (owner did not ask). STILL OPEN (owner-side): prepay <= $30 with auto-recharge OFF; API key file /Volumes/NVM/AI Agent Runtime/state/runpod/api_key for experiments/cloud_probe/run_probe.py (stage 2). Spend rule unchanged: only inside the $30 probe selector text, re-read verbatim before any paid run; the live MCP gives this session create-pod power, so any create without the verbatim re-read and the quoted hourly price is out of bounds. The probe script still needs an API KEY file (stage 2) and a prepay; spend only inside the $30 text, re-read verbatim first.

## HANDOFF 2026-10-20 15:4x PDT (restart #26 -> #27, O-046 self-clear at ~200k; machine clock 15:41; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt (updated at restart #26, prev in tmp/t64-lead/t64-lead.goal.prev-1510.txt); on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the LIVE 15:1x block below for state. The Stop hook keeps saying the standing goal is unmet: expected; record waiting states, no long foreground waits.
OWNER ASKS THIS SESSION (all answered or recorded; add to the table above if missing): (a) 15:1x selector RunPod = "I sign up myself" (in table). (b) mid-turn "Should I do the Google or GitHub signin? Normally I'd use just email" and later "What was the answer to, Google, GitHub, or email account for RunPod?" -> answered twice in chat: EMAIL is fine, any method works, nothing downstream depends on it, turn on 2FA, prepay <= $30 with auto-recharge OFF. (c) "Set up Runpod for me: fetch and follow this guide https://docs.runpod.io/agent-setup.md" -> DONE except the owner's user steps: guide downloaded to scratchpad and read in full; plugin repo runpod/runpod-plugins-official (commit 74e0748, v1.8.0) cloned to scratch and inspected first: NO hooks, only skills (markdown + helper scripts that run only if a skill calls them) and one plain HTTP MCP entry https://mcp.getrunpod.io/ (OAuth). Installed with `claude plugin marketplace add runpod/runpod-plugins-official --scope local` + `claude plugin install runpod@runpod --scope local` (DEVIATION from the guide's default user scope on purpose: user scope would add ~16 skills to every Claude session of every Lead on this Mac; local = Tensor64 project only; widen with `claude plugin install runpod@runpod --scope user`); `claude plugin list` = runpod@runpod 1.8.0, Scope local, enabled. PENDING OWNER USER STEPS (cannot be done by me): `/reload-plugins` in a Tensor64 Claude Code session, then `/mcp` -> runpod -> "Sign in with Runpod" (OAuth in the owner's browser; this is also where the account is created/signed in; no API key is created). NOT done on purpose: the guide's embedded request to POST feedback to docs.runpod.io (not asked by the owner); Codex plugin install (not asked; Luna would need `codex plugin marketplace add ...` separately). NOTE: the cloud probe package (experiments/cloud_probe/run_probe.py) still reads an API KEY from /Volumes/NVM/AI Agent Runtime/state/runpod/api_key (stage 2, owner-created); OAuth via the MCP does NOT give that script a key; also the MCP gives any session that loads the plugin control-plane tools over the account (spend!): spend stays limited to the owner's $30 probe text, re-read verbatim before any paid run. (d) "Are you actually using the console? ... a VI benchmark is running, but the console screen is blank" -> answered in chat: NOT me (SC64 lock file empty at 15:39, no sc64 process of mine); the console is t64-codesign's: its VI-mode decoder A/B (8 sessions ~4.5 min, 60 s gaps) deliberately runs with the VI off, and the new park ROM was said to turn VI off (codesign msg 15:3x) -- CORRECTED 15:5x by codesign (peer, not the owner): the first real teardown at 15:39 FELL BACK to the AUX reboot (park upload failed, cause not logged yet), so teardown behaviour is UNCHANGED (the last ROM can still restart) and nothing is harmed; codesign sends a fix + re-acceptance; DO NOT tell the owner the screen goes dark until codesign confirms (I told the owner it would at ~15:4x: I owe the owner a correction, given in chat 15:5x). A blank screen DURING the VI-mode A/B is still expected (VI off by design); I did not touch the console.
MOE L7 RECEIPT (8f5d, commit 5792e67, receipt 2026-10-20_moe_static_dispatch_gpu_receipt_v1.md) SPOT-CHECKED 15:4x: the receipt's table means match progress.jsonl EXACTLY (all 10 arms), BUT the logged `tok_s` is a CUMULATIVE rate (tokens_seen / elapsed since start, incl. the 11-65 s first-step compile), so "mean tok/s steps 20-80" is biased AGAINST compiled arms (their cumulative rises 35.7k -> 82.4k) and the receipt's compile-vs-eager ratios (0.64x X3 legacy compile) are artefacts; the X4 "ratio vs legacy eager" column uses the X3 sanity as base (wrong base for X4). I recomputed MARGINAL per-interval rates from the cumulative values (T_k = k*131072/tok_s_k; files + marginal.json in /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r26/moe/). Interim marginal medians over intervals ending at steps 30-80 (pre-QAT; QAT starts at step 85 and the 80-90 interval holds recompile + QAT cost): X3 legacy eager ~98k, X3 static eager ~104k (rising 87k -> 113k through the run: warm-up), X3 legacy compile ~151k, X3 static compile ~175k (rising to 206k), X3 static compile + defer-stats ~182k; X4 legacy eager ~93k, X4 static eager ~103k, X4 legacy compile ~115k, X4 static compile ~137-145k (rising). So COMPILE IS A BIG WIN FOR MoE TOO (~1.5x legacy, ~1.8x static vs eager) and static dispatch adds ~+15-25 % on top under compile, ~+5-10 % eager; all still warm-up-contaminated, window choice matters. Parity NOT bitwise: logged-step |dloss| max 0.0456 (X3 compiled legacy vs static), 0.0806 (X4), eager X4 identical, eager X3 diverges after step 50 (0.0145); no MoE-specific noise floor and NO pre-registered adopt rule for this phase (state that in the entry: thresholds are POST-HOC). Absolute numbers are quiet-host, torch 2.14.1 + patch (compile flag now on main, 06a12a9). TO DO NEXT (in order): (1) write the L7 ledger entry: marginal table over a fixed window (suggest steps 30-80 median), ratios vs legacy EAGER per workload, caveat cumulative-metric artefact + warm-up trend + post-hoc rule, parity vs the 0.044 dense eager seed-pair gap, MoE seed floor unknown; verdict proposal = ADOPT static dispatch + compile for NEW MoE waves ONLY after a 200 M-token paired parity run with a MoE seed pair (pre-register first), i.e. status "PROMISING, not adopted"; update program doc row L7 and paste the lever table in chat; reply to 8f5d only if a re-measure is wanted (a longer window, 200 steps, would remove the warm-up ambiguity: cheap, fold into 5750's slot if it has time). (2) Tell the owner the MoE result in one line with the lever table.
WORKERS/STATE at 15:41: 5750 (wB:pD) CPU phase ACCEPTED (06a12a9 compile flag, 1bc322c --device-telemetry, 1ab647d audit) and GPU phase DISPATCHED (task 2026-10-20_task_l2_l19_gpu_phase_v1.md, ledger pre-registration ae5136a): it waits for T:\z-scratch\t64q1\lane1_release_t64lead.txt, which 8f5d REWROTE at ~15:39 -> the GPU 1 L2/L19 series should start now; receipt 2026-10-20_l2_l19_gpu_receipt_v1.md arrives as a peer prompt to wB:p1 and in the watch. 97f5 (wB:pM) optimizer pilot Phase A on GPU 0 (receipt 2026-10-20_optimizer_pilot_gpu_a_receipt_v1.md; then I check AdamW*/NorMuon* and schedule Phase B: `python3 scripts/optimizer_pilot_dryrun.py B --a1-result ... --a2-result ...`; NOTE optimizer_flag_v1.patch applies only AFTER the compile flag, now on main as 06a12a9: re-check that it still applies to main). 8f5d (wB:pJ) DONE. bbbf (wB:pN) DONE (no account; owner signs up). Queue PAUSED (hold script pid 77248 until pilot_release marker or ~19:00) and EMPTY: ask t64-codesign for rows once a lane is not claimed (one batched message). WATCH: the old Monitor ended on the MoE event; re-arm `/bin/zsh "/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r26/wait_my_receipts.sh"` (fires on moe/optimizer/l2_l19/runpod receipt blobs; its snapshot basis is the moment it starts). Pending owner selectors: none. Owner-side open: RunPod /reload-plugins + OAuth sign-in (and prepay <= $30 no auto-recharge, then stage 2 API key via Luna), tell music/visualizer agents the console is free (owner knows).
LESSONS: the receipt's 'tok_s' is cumulative since start, so compare compiled vs eager only with marginal per-interval rates or a long window; a worker receipt prompt sent by agent NAME landed in the t64-codesign pane: give workers the pane id wB:p1; inspect a third-party plugin repo for hooks before installing; prefer local scope for fleet-wide-costly skills.

## LIVE 2026-10-20 15:1x PDT (restart #26 after the self-clear; machine clock 15:07 at restart)
- O-052 CHECK: both owner inputs of the last hour (15:01 RunPod via Luna medium, 15:02 N64 stuck) are in OWNER ASKS (lines 129-130) and answered; new this session: RunPod selector 15:1x "I sign up myself" + sign-in method question (both in OWNER ASKS). GOAL REVIEW (O-053) restart #26: UPDATED (results 1 and 2 done: ledger 9734db6, bf5eceb; list is now MoE L7 -> optimizer pilot L18 -> L2 float-resolution re-measure -> L1 queue integration + L19 CPU -> RunPod $30 probe; cloud constraint rewritten to the owner's $30 selector text); prev text tmp/t64-lead/t64-lead.goal.prev-1510.txt; `herdr-goal self` scheduled 15:1x (log tmp/t64-lead/r26/herdr-goal-restart26.log).
- LIVE: 8f5d (wB:pJ) MoE arms: all five X3 arms done (exit 0), running the four X4 arms on GPU 1; 97f5 (wB:pM) optimizer pilot Phase A on GPU 0 (A1 arms stepping, loss logging at step ~100); both 4090s busy (GPU 0 90 %, GPU 1 78 %), queue paused by hold script pid 77248 (4 h cap from ~15:00) and EMPTY. bbbf (wB:pN) RunPod: no account (no browser surface for Luna; the owner signs up by hand). 5750 (wB:pD) given the L2 + L19 CPU-phase task 15:2x (task 2026-10-20_task_telemetry_sync_and_cpu_audit_v1.md, commit a9bab92; receipt 2026-10-20_telemetry_sync_cpu_audit_receipt_v1.md; no GPU). Monitor buxn2dve6 (receipt watch, expires ~15:42): re-arm.
- 15:2x FINDINGS: (1) the compile flag is NOT on main (only in the patch docs/research_notes/2026-10-20_torch_compile_trainer_flag_v1.patch and in the experiments/cloud_probe/ fork of trainer+hybrid, which has its own --compile and drifts from t64_quality); the patch applies to main with fuzz only and the optimizer patch (optimizer_flag_v1) applies AFTER it, not before (checked in a scratch copy tmp/t64-lead/r26/patchcheck). 5750 told STEP 0 = land the compile flag on main alone (default off), then Part A on top (two commits); 97f5's Phase B runs on its staged copy and is unaffected. (2) the owner N64 answer corrected (see OWNER ASKS line 130).
- 15:3x 5750 CPU PHASE ACCEPTED (receipt 2026-10-20_telemetry_sync_cpu_audit_receipt_v1.md; commits 06a12a9 compile flag default off, 1bc322c --device-telemetry default off, 1ab647d audit + scripts/measure_trainer_cpu.ps1; I re-ran test_mor_step_opts_v1 = 3 passed and read both diffs; Mac aot_eager tiny config 9 breaks -> 0; the '14 aten::item' are runtime events, not 14 source sites; Poisson loop depth .item() is CPU control flow, not in the fixed-4-loop L255 recipe). Its receipt prompt landed in the t64-codesign pane (name lookup), codesign forwarded it; future task files use pane id wB:p1. PRE-REGISTERED the GPU phase (ledger ae5136a: arms A0a/A1/A2/A0b/T2/T1 then A3/A4/A5, float-resolution steady tok/s over >= 120 s, floor f = max(1.5 %, A0a-vs-A0b), ADOPT rule, thread-cap rule) and DISPATCHED it to 5750 (wB:pD; task 2026-10-20_task_l2_l19_gpu_phase_v1.md commit b40a39b): it waits in one blocking loop for T:\z-scratch\t64q1\lane1_release_t64lead.txt (GPU 1 only, after 8f5d), writes l2_release_t64lead.txt when done; receipt 2026-10-20_l2_l19_gpu_receipt_v1.md -> I write the L2 + L19 ledger entries.
- NEXT: receipts 8f5d (L7 ledger entry), 97f5 A (check, then Phase B), 5750 (L2/L19 review); ask t64-codesign for queue rows before the 4090s free up; owner-side: RunPod signup + prepay, then stage 2.

## HANDOFF 2026-10-20 15:1x PDT (restart #25 -> #26, O-046 self-clear at ~255k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 14:5x block for state; that block's worker/hold-script details still apply except where noted here. The Stop hook keeps saying the standing goal is unmet: that is expected (it never closes); record waiting states, do NOT run long foreground waits (the owner rejected one at ~15:00): arm a Monitor (task on origin/main receipt blobs) and answer events.
DONE THIS SESSION: 5750 receipt (profile + Part 3) CHECKED and RECORDED: ledger bf5eceb 'COMPILED-STEP PROFILE, SPEED PROBES AND SAME-GPU CONCURRENCY' + program doc rows L2-L6/L15/L17. Lever table (tok/s, GB, MFU): compile 1.53-1.57x, 7.64 vs 8.81 GB, MFU eager 19.7 % -> compiled 30.6 % (analytic, 191.14 MFLOP/token); same-GPU concurrency REJECTED (S 1.065 / 1.039 / 1.043 = NEUTRAL, time slicing on WDDM); 32x16 REJECTED (-22.9 %); max-autotune REJECTED (236 s first step); reduce-overhead + fullgraph FAILED; defer-stats / 128x4 / dynamic=False UNRESOLVED because the worker's rates are 1-s timestamps over 27 s (+-3.7 %, 291,271 repeated = 7,864,320/27 s) - needs a float-resolution re-measure. MoE sanity gate diagnosis + waiver (torch 2.3.1 queue stack replay = 97.6k, not the stack). Owner asks answered: N64 stuck? (codesign: console responds after sc64_console_reset.py, no physical reset; released to Neural Dream agents); RunPod account via Luna medium (stage 1 dispatched, see below).
WORKERS NOW: 8f5d (wB:pJ) MoE remaining arms on GPU 1 (receipt = same file, expect my 2 replay rows + host-load notes) -> L7 ledger adopt/reject entry; 97f5 (wB:pM) optimizer pilot GPU A1+A2 on GPU 0 (hold script pid 77248 published GPU 0 at 15:00; worker was in its 2-min util gate; receipt 2026-10-20_optimizer_pilot_gpu_a_receipt_v1.md) -> then Phase B via a fresh task (scripts/optimizer_pilot_dryrun.py B --a1-result --a2-result; pre-registered verdict rule); bbbf (wB:pN, Codex Luna MEDIUM) RunPod account stage 1 (task 2026-10-20_task_runpod_account_signup_v1.md; stops at payment/phone/KYC; receipt docs/research_notes/2026-10-20_runpod_account_receipt_v1.md; THEN tell the owner in chat+selector that the PREPAY (<= $30, no auto-recharge) is theirs to add by hand; stage 2 API key via a separate message to bbbf: Settings -> API Keys, least permission, pbpaste to /Volumes/NVM/AI Agent Runtime/state/runpod/api_key chmod 600, never printed, clear clipboard, read-only API check; before any paid run re-read the owner's $30 option text verbatim from the ledger entry 'OWNER AUTHORIZATION + PRE-REGISTRATION, CLOUD GPU PROBE'); 5750 (wB:pD) finished (lane0_release written); cloud package 10c9 done (receipt 2026-10-20_cloud_probe_package_receipt_v1.md; est. $2.75-$6.48 all-in). Monitor bu6kh7tg1 (receipt watch) expires ~15:35: re-arm one.
NEXT (in order): (a) dispatch the L2 follow-up to 5750 (wB:pD, done pane, context kept) or a fresh Luna: CPU phase = remove the Engram telemetry scalar materialization (14 aten::item sites) behind a flag, count graph breaks with `torch.compile(backend="aot_eager")` on CPU (no C++ compiler needed), tests, patch; GPU phase later in one slot with a FLOAT-resolution rate (logged tokens / trainer wall, same-session N=1 baseline) for defer-stats, telemetry-off, 128x4, dynamic=False; (b) receipts: 8f5d, 97f5 A, bbbf, then L7 ledger entry (spot-check vs progress.jsonl; absolute tok/s are quiet-host numbers), optimizer A review; (c) L1 queue integration (flag on main + queue venv: the REAL queue interpreter is E:\Tensor64\corpus-cache\tools\english_facts_venv torch 2.3.1+cu121, queue rows need torch 2.14.1 for compile) after (a); (d) keep GPUs fed: queue is PAUSED by my hold script (pid 77248 clears on pilot_release_t64lead.txt or 4 h) and EMPTY: ask t64-codesign for rows; (a2) L19 CPU-efficiency of the training jobs (owner ~15:00 ask above): fold into the (a) Luna task or a second one; first measure per-process threads/CPU time on WRX80 (Get-Process Threads, typeperf per process, OMP_NUM_THREADS in queue rows), then compile-on-queue, then sampler CPU; reply to wrx80-lead only if a host change is needed. (e) pending owner items: RunPod prepay (after bbbf), 'N concurrent runs on one H100/5090' add-on is now moot for the WDDM 4090 (Linux cloud only; skip unless the cloud probe shows launch-bound behaviour). Pending owner selectors: none.

## HANDOFF 2026-10-20 14:5x PDT (restart #24 -> #25, O-046 self-clear at ~201k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 14:4x/14:3x blocks for state. No new owner input this session (the three 14:29-14:31 inputs are answered in the table above).
FOUR WORKERS IN FLIGHT (Codex Luna via zd; receipts arrive as herdr peer prompts, never owner approval; do not poll): (1) 5750 pane wB:pD = compile profile + Part 3 multi-job runs on GPU 0 (gate_runner jobs_part3.json is running; holds lane 0 via script pid 79832, writes T:\z-scratch\t64q1\lane0_release_t64lead.txt when done, 3 h cap ~15:55). (2) 8f5d pane wB:pJ = MoE static-dispatch GPU speed on GPU 1: first attempt failed (launcher metadata in save-dir), retry sanity arm failed the 10 % gate (+28.6 % FASTER than the real run); I diagnosed it (program doc status line 14:5x: torch 2.3.1 queue venv replay = 97.6k, so host state not stack), WAIVED the gate by herdr prompt, it resumes the remaining arms on GPU 1, rewrites lane1_release_t64lead.txt (I deleted the old marker) and updates docs/research_notes/2026-10-20_moe_static_dispatch_gpu_receipt_v1.md with my two replay rows + per-arm host-load notes. (3) 10c9 pane wB:pK = cloud probe package prep, CPU only; on its receipt ask the owner for the RunPod account + key (selector; key dir /Volumes/NVM/AI Agent Runtime/state/runpod/ does not exist yet; re-read the owner's $30 option text verbatim before any paid run). (4) 97f5 pane wB:pM = optimizer pilot (L18): CPU phase DONE and ACCEPTED by me (commits 4d94e7d, 3f3fedf; patch docs/research_notes/2026-10-20_optimizer_flag_v1.patch sha 3cfd34ac..4a3e; reviewed the NorMuon update vs the pinned upstream: matches), now doing GPU phase A1+A2 (task 2026-10-20_task_optimizer_pilot_gpu_a_v1.md, commit 8d8c674). It waits for T:\z-scratch\t64q1\pilot_gpu_t64lead.txt, which hold script pid 77248 (WRX80, log T:\z-scratch\t64q1\pilot_hold_t64lead.log, source tmp/t64-lead/r24/pilot_hold.py) writes with the index of the first free 4090 (lane0_release or lane1_release marker); the queue is PAUSED by that script (owner t64-lead, 5 h) and it clears the pause on T:\z-scratch\t64q1\pilot_release_t64lead.txt (worker writes) or 4 h. Lane0 handoff script pid 79832 survives and restores lanes ["0","1"] on lane0_release.
LEDGER/DOCS THIS SESSION: ledger 59ad5b4/f624f14 'PRE-REGISTRATION, OPTIMIZER PILOT' (rule: PROMISING iff Delta <= -f on both test seeds 1997/2001, f = max(0.0089, f_obs), QAT-off same sign, tok/s ratio >= 0.90, no non-finite; tune seed 1996; 50 M tokens, 381 steps, lr 1e-3 recipe; AdamW lr grid {5e-4,1e-3,2e-3}, NorMuon --muon-lr-mult {0.5,1,2}); program doc row L18 + status lines. FACT CHECK: queue venv = E:\Tensor64\corpus-cache\tools\english_facts_venv torch 2.3.1+cu121 (queue module PYTHON constant), t64q1-venv is 2.6.0 and is NOT the queue stack; neither has torch.optim.Muon.
NEXT (in order): (a) receipts as they arrive: 8f5d MoE (spot-check numbers vs progress.jsonl, L7 ledger entry adopt/reject with before/after tok/s, peak GB, parity, host-load caveat); 5750 profile/Part 3 (lever table paste, re-rank L2-L6/L15/L17, multi-job S rule >= 1.15 in ledger 7ddc799, then the owner selector for the 'N concurrent runs on one H100/5090' add-on); 10c9 (ask owner for RunPod key); 97f5 A receipt (check AdamW*/NorMuon*, edge extensions, real partition table, then schedule Phase B: `python3 scripts/optimizer_pilot_dryrun.py B --a1-result ... --a2-result ...`, fresh task, same hold script pattern; pre-registered extra seed 2003 only per the rule). (b) compile integration into the queue (flag on main + venv with torch 2.14.1 for queue rows + compile-cost measurement) after the profile receipt fixes the flags; (c) keep 4090s fed: the queue is empty, ask t64-codesign for rows (W5E done, nothing queued); (d) one ledger entry per lever adopted/rejected, lever table pasted in chat each time. Pending owner selectors: none. Owner-side open: RunPod account + key (after 10c9), tell the music/visualizer agents the console is free (owner was told).
LESSONS: a gate that compares a new measurement with an old real-run rate can fail in the 'faster' direction; replay the exact argv under the queue interpreter before blaming the stack, and check which python the queue actually uses (grep PYTHON in the queue module) instead of trusting a number in a note; herdr agent prompt to a 'done' codex pane re-activates it with its context (cheaper than a new zd task); `date` first: I stamped a ledger entry 15:0x at 14:38.

## LIVE 2026-10-20 14:3x PDT (restart #24 after the 14:32 self-clear; machine clock 14:34 at restart)
- O-052 CHECK: the three owner inputs of the last hour (14:29 cloud-probe selector, 14:30 "most suitable service?", 14:31 VRAM/A100 question) are in OWNER ASKS above and answered; no new owner input. GOAL REVIEW (O-053) restart #24: KEEP unchanged (standing perf program; proof = ledger entry per lever + lever table in chat; no clock deadlines); `herdr-goal self` re-armed 14:3x (log tmp/t64-lead/r24/herdr-goal-restart24.log).
- LIVE: 5750 (wB:pD) preparing Part 3 multi-job groups on GPU 0, 1h41 in; 8f5d (wB:pJ) first attempt FAILED before any step (its launcher wrote command.json into the trainer save dir -> FileExistsError; receipt says so, no GPU numbers); retry already authorized by me before the clear, lane-1 hold script released at 14:32:51 (queue empty, no tick, GPU 1 stays the worker's; it rewrites lane1_release_t64lead.txt when done); 10c9 (wB:pK) cloud package prep, CPU only. Untracked 8f5d receipt is the worker's, left alone. RunPod key dir /Volumes/NVM/AI Agent Runtime/state/runpod/ does not exist yet (ask the owner when the 10c9 receipt lands).
- 14:3x NEW WORK (goal item 3): L18 OPTIMIZER PILOT PRE-REGISTERED (ledger 59ad5b4/f624f14 'PRE-REGISTRATION, OPTIMIZER PILOT'; program doc row L18). Survey rank 1; tuned AdamW vs hybrid NorMuon, 50 M tokens, compiled, seeds 1996 tune / 1997+2001 test, floor f = max(0.0089, f_obs), rule in the entry. CPU phase dispatched: zd 20261020-143913-97f5 (Codex Luna, pane wB:pM, task 2026-10-20_task_optimizer_pilot_cpu_v1.md; patch + CPU tests + arm list + dry-run launcher; NO GPU). GPU Phase A (<= 14 arms) and B (8-10 arms) are two ~1 h slots on an idle 4090 AFTER the CPU receipt and after 5750/8f5d release a lane; I generate A2/B argv from A1/A2 results with the launcher. Quality-neutral queue integration of compile (L1) is still open and separate.
- WAIT: background script tmp/t64-lead/r24/wait_receipts.sh (exits on any new 2026-10-20_*receipt* blob on origin/main, 2 h cap); peer prompts also arrive. Four workers in flight: 5750, 8f5d, 10c9, 97f5.
- NEXT: unchanged (see the 14:4x NEXT list below) plus: review the 97f5 receipt (patch applies, adamw path identical, partition table, NorMuon source) -> schedule L18 Phase A1 in the first free 4090 slot.

## LIVE 2026-10-20 12:5x PDT (restart #22 after the self-clear; machine clock ~12:45-13:05 at restart)
- GOAL REVIEW (O-053) restart #22: tokenizer goal MET; REPLACED 13:0x by the owner's standing perf-program goal (see OWNER ASKS 13:0x; text in goals/t64-lead.txt; the old text is goals/t64-lead.done-20261020.txt). Original note: GOAL MET, NOT KEPT. Verified live: ledger d49023d is on main and origin/main (HEAD 2eb2f20 == origin/main), entry holds the per-arm table (T08/T12/T16 + T08b),
  bpb on fixed val and G1 (plus post-hoc in-window G1), MC600, bytes/token, noise floors, checkpoint and tokenizer SHAs, stream proof (training_order_sha256 d33aa771..), verdict INCONCLUSIVE; table re-shown in chat this session.
  The owner then asked (mid-turn) for a persistent optimization responsibility -> new goal text written, `herdr-goal self` run in the background at turn end (replace, not clear).
- VERIFIED LIVE: queue state 397 succeeded / 67 skipped / 4 failed / 2 running (W5E_X3_..._200m on 4090 lane 0, W5E_X4_..._200m on lane 1, both ~86% util) / 2 queued; 3090 idle (WRX80 Lead's). Both 4090s fed.
- DONE: ledger line for the torch compile receipts a523948/93be926 (compile 1.55-1.59x, 200M curve gate strict FAIL at step 150, arms stay eager). Cloud: owner's "revisit cloud after the tokenizer verdict" condition is met -> owner selector sent (default HOLD, no spend).
- OWNER ~13:1x 10-20 (verbatim, mid-turn): "Please launch some Luna research on cloud providers and what type of cloud GPU might be suitable / interesting for our workload. It seems like we don't even use all the memory on the 4090's. Similar question is if we can do parallel training on the 4090s with useful speedup. I'm happy to do cloud spend, I just want a sense of whether we can meaningfully accelerate this workload or if it will just be a similar speed with more unused VRAM." -> Luna zd 20261020-125739-35e9 (pane wB:pG, cloud GPU fit survey v2) + zd 20261020-125739-b550 (pane wB:pH, parallel training research); program L16/L17; NOT a spend authorization (no provider/cap): paid probe waits for a selector built from the survey's probe design -> RUNNING. Facts I measured for the tasks: NCCL unavailable on WRX80 Windows torch, P2P False, GPUs PCIe Gen4 x16 PXB.
- 13:0x DISPATCHED (both Codex Luna via zd --auto; Claude weekly 24% > glide pace): (1) zd 20261020-125348-5750 pane wB:pD = compile seed-2 parity + compiled-step profile + speed probes (task 2026-10-20_task_torch_compile_seed2_and_profile_v1.md; pre-registered in ledger eef14d5); waits for T:\z-scratch\t64q1\lane0_free_t64lead.txt, writes lane0_release_t64lead.txt when done; (2) zd 20261020-125358-4391 pane wB:pE = training-efficiency prior-art survey (task 2026-10-20_luna_task_training_efficiency_survey_v1.md). Receipts arrive as herdr peer prompts; do not poll.
- LANE-0 HANDOFF script (WRX80 pid 79832, T:\z-scratch\t64q1\lane0_handoff_t64lead.py, log lane0_handoff_t64lead.log; source tmp/t64-lead/r22/lane0_handoff.py): set queue pause 12:53 -> waits for the lane-0 job (W5E_X3 200m, ~9 min left at 12:55) -> lanes ["1"] -> clear pause -> writes lane0_free marker -> waits for the worker's release marker (4 h cap) -> restores lanes ["0","1"]. If the worker dies without a marker, create lane0_release_t64lead.txt by hand. Lane 1 keeps running W5E_X4 200m.
- 13:0x also zd 20261020-125556-affb pane wB:pF = MoE static-dispatch code task, CPU phase (task 2026-10-20_task_moe_static_dispatch_v1.md; GPU speed phase scheduled by me after).
- NEXT: (1) wait for the Luna receipts (no polling; 5 workers: 5750, 4391, affb, 35e9, b550); (2) review the seed-2 receipt (spot-check E(s)/G_k(s) numbers against progress.jsonl) -> ledger verdict entry + cloud selector follow-up -> program doc L1/L3/L4/L6 rows; (3) W5E DONE line to t64-codesign when W5E_X3/X4 200m rows finish; (4) one ledger entry per lever.
- PEER (t64-codesign 13:3x, not owner): vocab cost on N64 done (docs/research_notes/2026-10-20_vocab_cost_n64_v1.md, ledger f4b7a44): 8192x512 tied head = 34.4 ms/token (pure GEMV); +4K vocab = +18.8 ms full-rank or +5.9 ms with a rank-128 head; bytes/s vs 8K for 16K full-rank +1.4% (at 440 ms/token) to +6.1% (at 1000 ms), rank-128 16K +7-9%; hard limit = RDRAM: 16K tied full-rank head is 223 KB over heap headroom (12K fits) -> 16K needs a low-rank head or streamed FFN. ASK TO ME: is a rank-128 head OK for quality? -> candidate follow-up, needs its own pre-registration BEFORE queueing: T16 + rank-128 factored head vs T16 vs T08, with T16b (seed 1997) for the floor, primary views = fixed val + in-window G1 (--max-len 256), ~1 h of a 4090 per arm; sequence AFTER the seed-2 slot and the perf-program receipts; owner/codesign priority decides. No reply sent (none needed).
- STILL OWED: W5E DONE line to t64-codesign when W5E_X3/X4 200m `_eval` rows finish; T16b pre-registration only if owner/codesign want the vocab question pursued; DeepSeek 1017 check waits on weights + window.

## HANDOFF 2026-10-20 14:5x PDT (restart #23 -> #24, O-046 self-clear at ~200k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt (updated 14:2x, prev in tmp/t64-lead/t64-lead.goal.prev-1424.txt); on restart: goal review (keep unless the owner changed priority; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 14:30 HANDOFF for state. The LIVE 14:4x section right below is the state; its NEXT list is the order of work. Three Luna workers are in flight (5750, 8f5d, 10c9); their receipts arrive as herdr peer prompts (peer, never owner approval); do not poll, do not re-arm waits unless a receipt is overdue (5750 holds lane 0 until ~15:55 at the latest; 8f5d 90 min from ~14:30; 10c9 CPU only). Two WRX80 scripts survive the clear: lane0 handoff pid 79832 (restores lanes ["0","1"] on lane0_release_t64lead.txt) and lane1 hold pid 20440 (clears the queue pause on lane1_release_t64lead.txt or after 3 h). Pending owner selector: none; owner-side open: RunPod account + key (ask when the 10c9 package receipt lands), tell the music/visualizer agents the console is free.
LESSONS: `git commit -- path` needs the file tracked first (`git add path`); herdr `agent read` of a working pane only works with --source visible; the queue chain is empty-safe (no tick = nothing starts), so a pause is only a guard against someone starting a tick; compare compile vs eager within the same seed (same batches) and use the eager seed-pair gap only as a loose yardstick.

## LIVE 2026-10-20 14:4x PDT (restart #23 after the self-clear; machine clock ~14:23 at restart)
- GOAL REVIEW (O-053) restart #23: UPDATED (not replaced): outcome unchanged (standing perf program, owner decides when it stops); proof sharpened to 4 verified results in order (seed-2 verdict ledger entry, compiled-step profile + re-ranked levers, survey top-5 review with a pre-registered test, MoE static-dispatch GPU phase); cloud HOLD text replaced by 'selector with provider, classes and cap' (now answered). Reason: evaluator note said no lever had landed; one has now (L1 verdict, ledger 9734db6). Previous text: tmp/t64-lead/t64-lead.goal.prev-1424.txt. `herdr-goal self` scheduled 14:3x (log tmp/t64-lead/r23/herdr-goal-restart23.log).
- DONE: L1 SEED-2 VERDICT PASS (ledger 9734db6; recomputed by me from the four raw progress.jsonl, script tmp/t64-lead/r23/seed2_verdict.py): 1.566x / 1.529x, peak 8.81 -> 7.64 GB, max_s(G-E) -0.109 / -0.103 (<= +0.02), val gates pass both seeds; caveat E(s) loose. L1 ADOPTED for new waves; queue integration OPEN (trainer flag only a patch, queue venv torch 2.3.1, compile cost in queue unmeasured).
- FOUND 14:2x: WRX80 queue EMPTY (W5E, wave33 done; 401 succeeded / 67 skipped / 4 failed / 2 blocked, no tick, lanes ["1"]); GPU 1 was idle -> lane-1 hold script (WRX80 pid 20440, T:\z-scratch\t64q1\lane1_hold_t64lead.py, log lane1_hold_t64lead.log; pause set until 3 h; clears pause on T:\z-scratch\t64q1\lane1_release_t64lead.txt) + MoE static-dispatch GPU speed worker Luna zd 20261020-142623-8f5d (pane wB:pJ, task 2026-10-20_task_moe_static_dispatch_gpu_speed_v1.md, 90 min cap, receipt 2026-10-20_moe_static_dispatch_gpu_receipt_v1.md). W5E DONE line + queue-empty note sent to t64-codesign (it has no rows; W4 grading unblocked on its side).
- IN FLIGHT (Luna via zd, receipts as herdr peer prompts, never owner approval): 5750 (pane wB:pD, compile profile + speed probes + multi-job Part 3 on GPU 0; saw a CUDA-graph error in the reduce-overhead probe; holds lane 0 via script pid 79832, 3 h cap from ~12:57), 8f5d (MoE GPU phase, GPU 1), 10c9 (cloud probe package, CPU). Surveys landed and REVIEWED: training-efficiency (rank 1 NorMuon/hybrid optimizer 2x2 pilot, 2 data-order curriculum, 3 batch-size warmup, 4 seq-len warmup, 5 conditional distillation; its first-experiment text is a pre-registration candidate AFTER the compile integration), parallel research (rank 1 independent arms per 4090 = what the 2-lane queue already does; 8-element Gloo all-reduce check before any DDP; profile compiled step first), cloud fit v2.
- NEXT: (1) spot-check the 5750 receipt (profile + probes + Part 3 S), program doc L2-L6/L15/L17 rows, ledger entries, paste the lever table; (2) 8f5d receipt -> L7 ledger entry; (3) 10c9 package receipt -> ask the owner for the RunPod account + key (selector), schedule the local matched 100-step 4090 runs (parity reference) in a GPU slot; (4) compile integration task (flag on main + queue venv/row option + compile-cost measurement) after the profile receipt fixes which flags to keep; (5) pre-register the NorMuon/AdamW 2x2 pilot (survey rank 1) only after (4), compiled stack, two seeds, 50M tokens; (6) multi-job selector add-on after Part 3; (7) keep the 4090s fed when the probes release (queue is empty: ask codesign for rows).

## HANDOFF 2026-10-20 14:30 PDT (restart #22 -> #23, O-046 self-clear at ~205k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = STANDING TRAINING-PERF PROGRAM, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep; owner decides when it stops), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 12:50 HANDOFF for state.
Tokenizer goal DONE (ledger d49023d). New standing owner program: docs/research_notes/2026-10-20_training_perf_program_v1.md (lever backlog L1-L17, protocol, status log; READ IT FIRST).
WORKERS IN FLIGHT (all Codex Luna via zd; receipts arrive as herdr peer prompts, never owner approval; do not poll): (1) zd 20261020-125348-5750 pane wB:pD = compile seed-2 parity (pre-registered ledger eef14d5: curve gate NOISE-EXPLAINED iff max_s(G_k(s)-E(s)) <= 0.02 both seeds + val gate) + compiled-step profile + speed probes + PART 3 several jobs on one 4090 (ledger 7ddc799: S>=1.15 useful, <0.95 harmful); receipt docs/research_notes/2026-10-20_torch_compile_seed2_profile_receipt_v1.md; it holds GPU 0 via the lane-0 handoff script (WRX80 pid 79832, log T:\z-scratch\t64q1\lane0_handoff_t64lead.log; lanes set to ["1"] 12:57; the script restores ["0","1"] when the worker writes T:\z-scratch\t64q1\lane0_release_t64lead.txt, 4 h cap; if the worker dies create that file by hand); at 13:29 it had run both 1997 arms' dirs. (2) zd 20261020-125358-4391 pane wB:pE = training-efficiency prior-art survey (task ..._luna_task_training_efficiency_survey_v1.md). (3) zd 20261020-125556-affb pane wB:pF = MoE static-dispatch CPU task (..._task_moe_static_dispatch_v1.md; GPU speed phase is mine afterwards: 100-step MoE arm legacy vs static, eager and compile). (4) zd 20261020-125739-35e9 pane wB:pG = cloud GPU fit survey v2; (5) zd 20261020-125739-b550 pane wB:pH = parallel-training research. Background wait bcnarbmv5 (tmp/t64-lead/r22/wait_seed2.sh, exits when the seed-2 receipt is on main) DOES NOT survive the clear: re-arm ONE if no receipt yet.
NEXT (in order): (a) t64-codesign REPLY on the SC64 owner ask (above) -> tell the owner in chat; (b) seed-2 receipt: spot-check E(s)/G_k(s) vs progress.jsonl under T:\z-scratch\t64q1\torch_upgrade_20261020\runs, ledger verdict entry, program doc L1/L3/L4/L6/L15 rows, PASTE the lever table (tok/s before/after, peak GB, parity, MFU, commit) in chat, then ask the owner the cloud selector again (cloud still HOLD; selector 12:58 answered 'Re-run compile with seed 2 first'); (c) Luna surveys: cloud fit v2 and parallel research -> a paid-probe selector only from the survey's probe design with provider, GPU classes and cap (owner said 'happy to do cloud spend' but gave no cap = NOT an authorization); (d) training-efficiency survey: review its ranked top 5 against our workload; (e) MoE dispatch receipt -> schedule GPU speed phase; (f) W5E DONE line to t64-codesign when W5E_X3_..._eval, X4_200m, X4_eval have run (X3 200m succeeded; X4 200m was running on lane 1 at 13:3x); (g) rank-128 head follow-up for the vocab question (codesign ask 13:3x): pre-register BEFORE queueing; (h) one ledger entry per lever adopted or rejected; torch compile receipts already recorded (f931bd9). Cursor/program doc/ledger commits: f931bd9, eef14d5, 5aebffd, 06bf550, 7ddc799, d9cae33 (all pushed). Pending owner selectors: none.
LESSONS: queue chain re-picks on the finished future's lane regardless of lanes.json, so a lane handoff needs pause -> wait drain -> set-lanes -> clear-pause (script tmp/t64-lead/r22/lane0_handoff.py); zsh: an unquoted `=====` is a command and unquoted --include=*.c fails; `git rev-parse --short A B` fails with two revs; herdr agents without names are addressed by pane id (herdr --session claude agent prompt wB:pD ...).

## HANDOFF 2026-10-20 12:50 PDT (restart #21 -> #22, O-046 self-clear at ~201k; machine clock; READ OWNER ASKS first; Lead on Opus high). SUPERSEDES the 11:15 HANDOFF for state.
GOAL MET at ~12:45: tokenizer question ANSWERED, ledger commit d49023d (pushed) + per-arm table pasted in chat. On restart: `herdr-goal clear self` (goal done) unless a new goal text sits in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; log it here.
RESULT (details in the ledger entry d49023d and tmp-free durable copy /Volumes/NVM/Tensor64-Private/working/t64q1/tokenizer_cmp_20261020/ + MANIFEST.zhash): pre-registered verdict INCONCLUSIVE for T12 and T16 (floor f_G1 = 0.5664 from the T08/T08b pair, spread 0.2832; f_val 0.0046).
 val bpb T08 .9682 / T08b .9671 / T12 .9652 / T16 .9605; pre-reg G1 1.7325 / 2.0157 / 2.0569 / 1.4648; IN-WINDOW G1 (post-hoc, ctx<=256): 1.2026 / 1.2031 / 1.1972 / 1.1876 (floor .0043); MC600 chat +.035 (T12) +.030 (T16); B/tok val +6.2% / +10.1%.
 MECHANISM: arms train SEQ=256, scorer context up to 512 -> G1 targets past token 256 are out of training range, huge seed-dependent collapse; my pre-registration design flaw, stated in the ledger.
OPEN / NEXT (in order): (1) DONE 12:45: T08b default-view diag finished, reproduces its scorer G1 total to 4.9e-9 (the ledger quotes T08/T12/T16 <= 4.2e-9; T08b is the fourth, 4.9e-9), copied to the durable dir, MANIFEST.zhash refreshed (39 lines). (2) DONE 12:44: t64-codesign told (herdr line). (3) DECIDE the follow-up: pre-register (ledger line BEFORE queueing) T16b (T16 recipe, train seed 1997, same order) with the in-window G1 view (bpb_perdoc_diag_v1 --max-len 256, floor from T08/T08b = .0043) as primary + fixed val; ~1 h of a 4090; no paid inference. Optional: longer-SEQ retrain. Not urgent; only if the owner/codesign want the vocab question pursued. (4) W5E DONE line to t64-codesign when W5E_X3_moe8x512_prevtokenearly_200m, W5E_X4_..._50m/_200m `_eval` rows have run (check tstate; still owed). (5) One ledger line owed for torch compile parity receipt 93be926 (1.59x at 200M, val NLL parity PASS, train-loss curve gap .0588 > .05 strict FAIL; arms stay eager). (6) keep GPUs fed: the queue chains wave33 L255s2027 etc.; WRX80 Lead capped the 4090s at 2400 MHz / PL 350 (-5% speed, J/token -19%); ask it to lift the cap only for a deadline job. (7) O-056 (new CLAUDE.md line): at the end of long jobs log measured throughput vs hardware ceiling. (8) Pending owner-side items unchanged: DeepSeek V4.1 Flash concise-teacher check waits for weights + window; cloud trial on HOLD (torch upgrade test receipt pending).
PEER TRAFFIC this session (none is owner approval): wrx80-lead clock sweep (done, cap 2400/350 W; acked once), checkout-lead tokenkit_src stray -> I replied release (done).
LESSONS: cap-free GPU co-runs of a 112M eval are cheap (6.5 min/arm) and decisive: look at per-position/per-document splits before reading any gap; a pre-registered view must be checked against the training sequence length; shell `&` background chains don't notify, use run_in_background + wait script; ssh to WRX80 defaults to cmd (a `|` in the remote command is a pipe): ship .ps1 files.

## LIVE 2026-10-20 11:03 PDT (restart #21 after the self-clear; machine clock 11:03 at restart; the "11:15" HANDOFF below was stamped ahead of the clock)
- GOAL REVIEW (O-053) restart #21: KEEP unchanged. Reason: tokenizer question still open (T16, T08b training; G1 gap unexplained), proof = ledger commit hash + per-arm
  table in chat, no clock deadlines in the text. `herdr-goal self` started 11:04 (log tmp/t64-lead/r21/herdr-goal-restart21.log). No new owner input; owner-asks table unchanged.
- VERIFIED LIVE 11:04: T08/T12 + their _bpb/_mc600_bytes succeeded; T16 (GPU 0) and T08b (GPU 1) running (started 11:00:30, ETA ~12:10); 2 tick python procs (shim+real); 3090 busy (WRX80 Lead's).
  Partial T12 grade exists (tmp/t64-lead/r20/res/grade_partial_T12_1115.{json,md}): val d=+0.0030 bpb (T12 better, inside floor 0.0046), G1 d=-0.3244 (worse, floor 0.0205) -> REJECT by rule;
  MC600 chat diff +0.035 [+0.008,+0.063] favours T12. G1 = web/educational prose (all ASCII, 2,000 docs, 8.7 MB, median 3.0 KB, max 70 KB), i.e. OOD vs the L255 mix.
- G1-GAP DIAGNOSTIC (does not change the pre-registered scores): new experiments/t64_quality/bpb_perdoc_diag_v1.py (same segmentation/context as bpb_rescore_v1 G1 path; per-doc NLL,
  byte-position bins, per-token-id NLL; --reference checks totals), deployed to WRX80 repo (untracked there), runner tmp/t64-lead/r21/diag_run.ps1 -> T:\z-scratch\t64q1\diag_t64lead\<ARM>_g1_perdoc.json.
  Co-runs on GPU 1 BelowNormal 4 threads next to T08b (smoke OK 20 docs 5.7 s); T08 then T12 full run started ~11:10 (bg task, tmp/t64-lead/r21/diag_full.out). Local copies of G1 docs/val windows/tokenizers: tmp/t64-lead/r21/diag/.
- 11:2x G1-GAP FINDING (T08 vs T12, diag outputs tmp/t64-lead/r21/diag/T08_g1_perdoc.json, T12_g1_perdoc.json; totals reproduce the arms' bpb_rescore G1 nats/token to 1e-9 = gate PASS):
  the gap is POSITION-dependent, not document-dependent. By byte offset inside the doc (T08 / T12 bpb): 0-256 B 1.331/1.332, 256-512 B 1.151/1.145, 512-1024 B 1.154/1.149 (T12 equal or
  slightly better), then >=1 KB (~token 256) T08 1.76 / T12 2.11, 2-4 KB 1.91/2.37, 4-8 KB 1.94/2.39 (T12 +0.4-0.46 worse); 90% of docs worse for T12; no single-doc outlier
  (top 10 docs 7% of excess nats); longer docs worse (q1 short docs 1.300/1.315, q5 1.826/2.205). CAUSE (verified): arms TRAIN at SEQ=256 tokens (queue SEQ=256, trainer cfg
  max_seq_len=max(512,seq_len)), but the pre-registered G1 scorer slides with contexts up to model max_seq_len=512 (257 context + 256 targets), so after the first ~256 tokens EVERY G1 target is
  scored at positions the model never trained on; both arms degrade there (T08 1.15 -> 1.76), T12 much more. So the pre-registered G1 view mostly measures length extrapolation, and the fixed val
  windows (<=256 tokens, ~1 context token) measure in-window quality, where T12 ties/leads (-0.003 bpb). The pre-registered REJECT clause (d_G1 < -f) is NOT softened; the ledger will state the verdict by
  rule AND this mechanism. POST-HOC in-window G1 view (context capped at 256 tokens = training length) added to the diagnostic (--max-len 256; labelled post-hoc, not a score); T08/T12 run 11:2x
  (tmp/t64-lead/r21/diag_len256.out), T16/T08b to follow when trained. Candidate follow-up (needs its own pre-registration, owner-visible): arms trained at SEQ>=512 or a length-matched G1 view.
- 11:50 IN-WINDOW G1 (POST-HOC, context capped at 256 tokens = training SEQ; tmp/t64-lead/r21/diag/T08_g1_perdoc_len256.json, T12_...len256.json): T08 1.2026 bpb, T12 1.1972 -> d_G1(in-window) = +0.0054 bpb
  (T12 better, INSIDE the 0.0205 G1 floor = tie), T12 better on 66% of docs, flat profile by token index (T08 1.14-1.29, T12 1.14-1.30). So the pre-registered G1 number (T08 1.7325 vs 1.2026 in-window) is mostly the
  models' collapse beyond the trained 256-token window (+0.53 bpb for T08, +0.86 for T12). Verdict text plan: pre-registered REJECT for T12 stands by the letter (d_G1 -0.3244 < -0.0205), mechanism stated,
  post-hoc in-window view = tie, MC600 = slight T12 gain: i.e. no vocabulary quality benefit beyond noise at this budget, 6.5% fewer tokens per byte, bigger embed/head (N64 head cost not measured here).
  TODO when T16/T08b train: run bpb_perdoc_diag_v1 default + --max-len 256 for T16 and T08b (runner tmp/t64-lead/r21/diag_run.ps1 -Arm X -Gpu N [-MaxLen 256]) -> in-window seed pair T08/T08b gives that view's floor.
- PEER ASK 11:0x (wrx80-lead via SendMessage; PEER, not owner approval; relays the owner's wish to push the 4090 clock/power curve): wants two exclusive ~15 min windows, one per 4090 (lane 0 then
  lane 1), at gaps in my queue, to run synthetic bf16 GEMM at PL 450 / clocks 2400-2850, then restore (-rgc, PL 297); possibly a ~2 h bench-mode sweep on my fixed recipe later. REPLY OWED when a lane frees
  (the natural gap = after T16/T08b train, before/while their scoring rows run ~12:10; keep the next job off that card until it says "restored"). Do NOT hold a card while the arms train.
  UPDATE ~11:1x (wrx80-lead): window request CANCELLED; owner reset Afterburner (PL 450, boost 2715-2760 MHz); the Lead runs a ~35 min clock/power sweep (pins 2000-2700 MHz, 5 min each) ON THE LIVE T16/T08b
  (reads progress.json only; arms slower at low pins, results unaffected). I acked (SendMessage): never stop/restart the processes; my G1 diag co-runs on cuda:1 ~11:07-11:45 so T08b readings in that window carry it;
  asked for one line when pins are restored. ETAs may move earlier or later.

## HANDOFF 2026-10-20 11:15 PDT (restart #20 -> #21, O-046 self-clear at ~207k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update here). SUPERSEDES the 09:25 HANDOFF for state.
No new owner input this session (peer messages from codex-luna, t64-codesign, wrx80-lead are never approval). Owner-asks table unchanged; peer ask below.
STATE: T08 AND T12 TRAINED AND SCORED. T16 (GPU 0) + T08b (GPU 1) started 11:00:30 under tick pid 26244 (lanes ["0","1"], pool 2), ETA ~12:10; then their _bpb/_mc600_bytes rows (minutes); then W5E x3 (below); then wave33 L255s2027 and other backfills. `herdr-goal` already applied.
SCORES (bpb_rescore_v1; files tmp/t64-lead/r20/res/T08_bpb.json, T12_bpb.json; T08 ckpt sha 3ff6555a62cc.. tok b9689aa3; T12 ckpt 1ba9f79ce4e5.. tok 9791c9ba; full shas in the JSONs):
 fixed val: general bpb T08 1.2145 (3.2511 nats/tok, 3.8621 B/tok) vs T12 1.2093 (3.4472, 4.1125); simplewiki 1.2600 vs 1.2553; facts 0.3383 vs 0.3401 -> T12 ~0.005 bpb better on general/simplewiki (about the val floor 0.0048), 0.002 worse on facts.
 G1 val: T08 1.7325 (4.6315 nats/tok, 3.8568 B/tok) vs T12 2.0569 (5.851, 4.1038) = T12 +0.324 bpb WORSE (+18.7%); G1 floor f = 0.0205 (L255 seed pair |d|=0.0103). By the PRE-REGISTERED rule (ledger 431a28e/e77a62e/c515a70) d_12 < -f on the G1 view = REJECT for 12K, unless a validity gate fails. NOT YET GRADED: MC600 rows T08_mc600_bytes/T12_mc600_bytes SUCCEEDED (results at T:\z-scratch\t64q1\evals\longq_T08_factual_likelihood_v1_20261013\ and ..._T12_...; need the paired CI), T16 and T08b scores, the grader run.
OPEN QUESTION BEFORE ANY VERDICT TEXT: the 19% G1-only gap with a near-tie on fixed val is large and unexplained. Gates (b) byte identity passed (manifest bytes/token G1 4.1038 matches the 4.104 reference). Candidate explanations to test, cheapest first: (1) T16 trend (monotone worse with vocab = systematic, a lone T12 bad = artifact); (2) G1 content (g1_val_documents.jsonl, 2,000 docs 8.7 MB; what sources? OOD vs the L255 mix? rare-token undertraining at 12K) via a per-document NLL split (bpb_rescore_v1 has no per-doc output; a diagnostic needs a small patch + a ~4 min GPU slot, both 4090s are training: use a gap or a short co-run); (3) sliding-context handling for long G1 docs when the context is fixed in tokens (12K sees more bytes per window; the pre-reg note says this is deliberate). Report the G1 gap honestly even if the cause stays open; the rule is pre-registered and the REJECT clause is not mine to soften.
WHAT I FIXED/LEARNED THIS SESSION (all committed except as noted):
- Queue pool size: a tick started with lanes ["1"] has ThreadPoolExecutor max_workers=1; `--set-lanes` later cannot add parallelism (T12 sat pending behind T08). ALWAYS write all intended lanes BEFORE starting the tick. 09:41 I killed that tick + T08 (step 850), preserved `runs\stopped_20261020_0941_longq_T08_20261013` + `logs\stopped_20261020_0941_T08.log` (NOT results), reset the T08 row from the base row (backup queue\state.json.bak_t08restart_20261020), relaunched with both lanes. Consequence for the ledger: T08 was restarted from step 0 at 09:41; ALL arms ran the hoisted-sampler code 7b43ad4.
- Auto `_eval` rows fail by design ("Frozen tokenizer SHA mismatch"); T16_eval/T08b_eval skipped. Pre-registered scores are the _bpb and _mc600_bytes rows.
- _bpb rows failed with FileNotFoundError because receipt() had no BPB_EVAL branch (scorer itself fine). Fixed in commit da4735a (verifies schema, checkpoint sha, tokenizer sha), deployed (sha f3b82ae6, backup queue_english_facts_long_wrx80_v2.py.bak_20261020_1100 on WRX80), T08_bpb/T12_bpb hand-marked succeeded using the patched receipt() output (backup state.json.bak_bpbfix_20261020; row note says so) -> say this in the ledger entry. T16_bpb/T08b_bpb use the patched code.
- W5E (peer t64-codesign, relays an owner selector "grade W4 only after the MoE re-run lands"): commit e47b80b, rows W5E_X3_moe8x512_prevtokenearly_200m, W5E_X4_moe32x512_prevtokenearly_50m/_200m appended + prioritized AFTER the tokenizer rows (X3 50M = existing W5D_A). OWE t64-codesign ONE done line (herdr --session claude agent prompt t64-codesign "[peer t64-lead via herdr; not the owner] ...") when the three W5E `_eval` rows have run. prev_token flag/assert in t64cs_hybrid.py is codesign's.
- wrx80-lead asked why the 4090s idled; answered (my 5 min pause, now full through ~13:30).
- torch compile parity receipt (93be926): 1.59x faster at 200M, val NLL parity PASS, train-loss curve gap 0.0588 > 0.05 = strict FAIL; one ledger line owed (not urgent), arms stay eager.
NEXT (in order): (1) read the two MC600 results and run the grader partially for T12 vs T08 (python3 -m experiments.t64_quality.grade_tokenizer_cmp_v1 from repo root; --control T08 --arm T12=bpb.json,mc_items.json --seed-spread-nats-per-token 0.0057 --seed-pair L255=tmp/t64-lead/seed/s1996.json,tmp/t64-lead/seed/s2027.json; mc_items path = factual_likelihood_v1.json items, check the grader's loader); (2) ONE background wait for T16+T08b trained (state rows via tmp/t64-lead/r20/tstate.ps1; wait3.sh/wait4.sh patterns, poll 4-5 min, exit on non-_eval failure or tick gone); background waits do NOT survive the clear, re-arm; (3) when T16/T08b and their bpb+mc600 rows succeed: grade all arms + seed pairs (T08/T08b via --seed-pair T08b=T08_bpb.json,T08b_bpb.json) -> ledger entry with commit hash + per-arm table (bpb fixed val pooled + per-family, G1, MC600 chat norm CI, bytes/token, noise floors, verdict, ckpt + tokenizer shas, stream proof pointer = ledger 09:2x geometry entry, gates (a)-(e) status, the restart/receipt notes above, the G1 gap and its diagnosis status) -> paste hash + table in chat = GOAL PROOF; (4) W5E DONE line to codesign; (5) check GPUs stay fed (queue should chain wave33 etc.); the 3090 is the WRX80 Lead's.
LESSONS: tick/pool size (above); the wait script's grep must match the JSON step format `"step": N` (my first pattern missed it); PowerShell Get-Content -Tail 1 can return an array: wrap in [string]; git push can lose a race, retry; `git commit -- path` needs the repo-root cwd.

## HANDOFF 2026-10-20 09:25 PDT (restart #19 -> #20, O-046 self-clear at ~201k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update here). SUPERSEDES the 08:50 HANDOFF for state.
No new owner input this session (Luna's receipt line and the restart-prompt line were PEER messages, never approval). Owner-asks table unchanged.
STATE: ALL ARMS ARE QUEUED AND T08 HAS STARTED. Commits pushed: 4bf484a (build_tokenizer_cmp_v1.py + bpb_rescore_v1.py), 6343f1f (ledger geometry entry, receipt sha fac27142.., queue JSON sha 36ce50fb.., trainer/queue/adapter/sampler/eval changes incl. train_t64cs.normalize_tokenizer_dir that I found missing: the queue rows pass tokenizer.json FILES, Luna fixed + tested, 31 tests pass). Deployed to WRX80 repo T:\z-scratch\t64q1\repo by sequential scp (hashes verified; engram_v2.py and t64cs_hybrid.py deliberately NOT deployed, WRX80 t64cs_hybrid.py is dirty from the DPO worker; Mac HEAD changes to both are default-neutral). Import smoke OK. `--append-jobs` done 09:2x (12 rows + auto Tnn_eval rows); `--set-priority` (via FILE T:\z-scratch\t64q1\prio_t64lead.json; inline JSON quoting breaks over ssh/PowerShell) = T08,T12,T16,T08_bpb,T12_bpb,T16_bpb,T08_mc600_bytes,T12_mc600_bytes,T16_mc600_bytes,T08b,T08b_bpb,T08b_mc600_bytes. LANES set to ["1"] ONLY (GPU 0 was promised to the torch 200M-parity worker, Luna wB:pC zd 20261020-082931-58f8, until 09:30; its GPUs looked idle 0 MiB at 09:22). Queue tick started 09:22:53 via Invoke-CimMethod, pid 68208 (NEVER schtasks /run t64q1_main). T08 state=running attempt 1 on lane 1 (GPU 1); log T:\z-scratch\t64q1\queue\english_facts_long_20261013\logs\T08.log showed corpus validation passed and "~1.12 epochs ... cap" family lines; GPU 1 935 MiB at 0% = still building the sampler, training NOT yet confirmed.
09:25 FINDING + FIX (commit 7b43ad4, deployed, sha 2ac66092): py-spy showed T08 (pid 71996) CPU-bound in ByteMatchedDocumentOrderSampler.__init__ (v2_training_adapter.py:133) because `set(banned.get(family,()))` was rebuilt for each of the 632,086 order rows (est. 10-20 min of startup, ~80 s CPU burned at 09:24, GPU 1 idle at 935 MiB). Fixed by hoisting the sets (semantics unchanged, 25 tests pass). T08 runs the OLD loaded code (finishes init by itself; do NOT kill unless it is still without step lines by ~09:50, then kill pid 71996 + its venv shim 74068 and let the tick retry or restart the job); T12/T16/T08b use the fix. Note in the final ledger entry that T08's sampler init ran the pre-7b43ad4 (perf-only) code. py-spy: T:\z-scratch\t64q1\pyspy_20261020\bin\py-spy.exe dump --pid N (script tmp/t64-lead/r19/spy.ps1).
NEXT (in order): (1) VERIFY T08 trains: tail logs\T08.log for step lines (expect ~170k tok/s eager, ~62 min for 5556 steps) and GPU 1 util; if it died, read the traceback and fix (likely sampler/order/ckpt-state issues in the new ByteMatchedDocumentOrderSampler; byte-order mode skips empty microbatches and rescales grads for the final partial step). (2) After ~09:30 check the parity worker is done (its herdr receipt, or GPU 0 at 0 MiB for a few minutes) then `--set-lanes` with a FILE containing ["0","1"] (write the JSON to a file, scp, pass the path; the running chain re-reads lanes every 60 s and starts T12 on GPU 0). If the tick pid 68208 died, restart it by Invoke-CimMethod (script tmp/t64-lead/r19/launch.ps1 is the template: set-lanes/priority steps there need FILE args). Keep both 4090s fed; the 3090 is NOT mine (wrx80-lead blocked on an owner selector; on-policy DPO launcher ready, receipt 5cd67be, run not started; retry the GO via `herdr --machine WRX80 agent prompt wrx80-lead` when it is unblocked). (3) While arms train: review the torch 200M-parity receipt (zd 58f8) when it arrives (spot-check numbers, one ledger line, tell the owner only on a result); commit leftover cursor edits with explicit paths. (4) GRADE when T08, T12, T16, T08b and their _bpb and _mc600_bytes rows have run (outputs EVALS\longq_<id>_bpb_v1_20261013\bpb_rescore_v1.json and the factual-eval dir for MC600 items): bpb per arm already produced by the queue rows; then `python3 -I experiments/t64_quality/grade_tokenizer_cmp_v1.py --control T08 --arm T12=bpb.json,mc_items.json --arm T16=... --seed-spread-nats-per-token 0.0057 --seed-pair L255=tmp/t64-lead/seed/s1996.json,tmp/t64-lead/seed/s2027.json --seed-pair T08b=T08_bpb.json,T08b_bpb.json --out X.json` (check its --help for the exact flag names; amendment c515a70 rules) -> ledger entry with the commit hash + per-arm table (bpb on fixed val and G1, MC600 secondary, bytes/token, noise floor, verdict, checkpoint and tokenizer shas, the stream proof in the 09:2x geometry entry) -> paste commit hash and table in chat = GOAL PROOF. Validity gates (a)-(e) of the pre-registration must be reported; INCONCLUSIVE is likely unless the vocabulary effect exceeds 0.02 bpb on G1. (5) If an arm fails or is blocked: record what is missing in cursor + ledger, one line to the owner, do not call the question answered.
LESSONS: zsh does not word-split an unquoted variable holding paths (use an array); PowerShell over ssh strips inline JSON double quotes (pass JSON files); `--status` prints JSON plus trailing text (use raw_decode, script tmp/t64-lead/r19/status2.py, copy T:\z-scratch\t64q1\status2_t64lead.py, run with the english_facts venv python from the repo cwd).

## LIVE 2026-10-20 09:27 PDT (restart #20 after the 09:25 self-clear; machine clock 09:26 at restart)
- GOAL REVIEW (O-053) restart #20: KEEP unchanged. Reason: tokenizer question still open (no arm has finished), proof = ledger commit hash + per-arm table in
  chat, no clock deadlines in the text. `herdr-goal self` scheduled 09:27 (log tmp/t64-lead/r20/herdr-goal-restart20.log). No new owner input; owner-asks unchanged.
- 09:27 VERIFIED: T08 (pid 71996 + shim 74068) still in sampler init, GPU 1 935 MiB 0%; parity worker receipt landed (93be926: compile 1.59x faster at 200M,
  val NLL parity PASS, train-loss curve gap 0.0588 > 0.05 = strict FAIL; not an adoption for the arm recipe, arms stay eager). GPU 0 idle -> `--set-lanes ["0","1"]` DONE 09:27:17.

- 09:4x QUEUE FINDING + RESTART: T08 trained fine alone (173k tok/s) but `--set-lanes ["0","1"]` did NOT start T12: the tick began with lanes ["1"], so its
  ThreadPoolExecutor has max_workers=max(len(lanes),len(admitted))=1; lane-refresh submitted T12 to the pool but no thread was free (py-spy: one worker in
  subprocess.run, MainThread in wait at line 1147). A pending future would also have serialized the whole chain (T12 then T16 ...) on ONE thread. Emulation
  (tmp/t64-lead/r20/dbg_lane.py) showed pick_next=T12 and admission passes, so the cause is the pool size. LESSON: start the tick with ALL intended lanes in
  lanes.json; --set-lanes can only add lanes if the tick already started with >=2. FIX: taskkill /T of the tick tree (T08 at step 850, ~6 min lost; trainer stdout
  goes to a log FILE so the kill is clean), run dir -> `stopped_20261020_0941_longq_T08_20261013` and log -> `stopped_20261020_0941_T08.log` (kept, NOT a result),
  T08 row reset to the base row (backup queue\state.json.bak_t08restart_20261020), new tick pid 68064 at 09:41:32 with lanes ["0","1"] (T08 and T12 both fresh).
  Bonus: ALL arms now run the same hoisted-sampler code (7b43ad4); the "T08 ran pre-7b43ad4 sampler" caveat is void.

- 09:42 CONFIRMED: T08 (GPU 0, 171.6k tok/s, 9.8 GB) and T12 (GPU 1, 162.3k tok/s, 11.1 GB) both TRAINING from step 0 in parallel, both GPUs ~90%; ETA ~71 min
  each (~10:55 PDT), then the chain takes T16 + T08_bpb/T12_bpb/mc600 rows + T08b on the freed lanes. Long wait = tmp/t64-lead/r20/wait3.sh (background; exits on
  T08+T12 succeeded, any T* failed, tick gone, or GPUs idle while running); state helper tmp/t64-lead/r20/tstate.ps1 (copied to WRX80 T:\z-scratch\t64q1\tstate_t64lead.*).
  Grader CLI (run from repo root): `python3 -m experiments.t64_quality.grade_tokenizer_cmp_v1 --control T08 --arm NAME=BPB_JSON,MC_ITEMS_JSON ... --seed-spread-nats-per-token 0.0057
  --seed-pair NAME=A_BPB_JSON,B_BPB_JSON --out X.json` (-I breaks the package import; use -m). 3090 (GPU 2) still not mine.

- 10:53 T08 AND T12 TRAINING SUCCEEDED (attempt 1 each; final.pt + receipt.json in T:\z-scratch\t64q1\runs\longq_T08_20261013 / longq_T12_20261013; T08 final.pt 449,913,782 B;
  sha256 to be taken at grading). Their auto `_eval` rows FAILED by design ("Frozen tokenizer SHA mismatch" in eval_english_facts_checkpoint_v2.locked_tokenizer: the generic
  eval locks to the frozen E: tokenizer; fresh tokenizers can never pass) = HARMLESS, the pre-registered scores are the `_bpb` and `_mc600_bytes` rows. I SKIPPED T16_eval and
  T08b_eval (skip.json union). Chain behaviour: a freed lane runs its OWN arm's eval companions first (pick_next_for_lane preference), so T08_bpb/T12_bpb are running now and
  T16/T08b start after them (priority list unchanged). Background wait #2 = tmp/t64-lead/r20/wait4.sh (exits when the 4 T08/T12 eval rows succeed, any non-_eval T* fails, or tick gone).
- PEER ASK 10:5x (t64-codesign via herdr; PEER, not owner approval; it relays an owner selector "grade the W4 4-way review only after the MoE re-run lands"): re-run X3/X4 with
  moe_route_source=prev_token_early at the W5 budget. DONE 10:56: commit e47b80b, rows W5E_X3_moe8x512_prevtokenearly_200m, W5E_X4_moe32x512_prevtokenearly_50m/_200m (clones
  of the W5P rows, one change; X3 50M = existing W5D_A 4.152), deployed sha 3fba6094, appended, priority AFTER the tokenizer rows; codesign told (one line). OWE codesign one DONE line when the 3 _eval
  rows ran. The prev_token flag/assert in t64cs_hybrid.py is codesign's (not touched).

## LIVE 2026-10-20 08:45 PDT (restart #19 after the self-clear; machine clock 08:43 at restart; the "08:50" HANDOFF block below was stamped ahead of the clock)
- GOAL REVIEW (O-053) restart #19: KEEP unchanged. Reason: tokenizer question still open, proof = ledger commit hash + per-arm table shown in chat, no clock deadlines
  in the text. `herdr-goal self` scheduled (log tmp/t64-lead/herdr-goal-restart19.log). The only "input" in the restart prompt (08:35) is a PEER line from Luna
  (compile running, plan a1b95995..., 4 thr BelowNormal, CPU only, T: limiter on, failed roots preserved): not owner input, nothing to answer; owner-asks table unchanged.
- VERIFIED LIVE 08:44: WRX80 status_t64lead.ps1 -> MANIFEST=False PROCS=2 (72720,72804) DIRS corpora_{08k,12k,16k}.tmp. Compile still in progress; steps follow the
  HANDOFF 08:50 NEXT list (wait via r18/wait_fg.sh, receipt review + parity, commit Luna's leftovers, ledger geometry, deploy/append/priority, grade, ledger proof).

- 08:5x COMMIT 4bf484a (pushed): build_tokenizer_cmp_v1.py (sha256 85dc49c6.., byte-identical to the running WRX80 compile copy, Mac mtime 08:27:43) +
  bpb_rescore_v1.py (3988336b..). Still uncommitted Luna files: test_tokenizer_cmp_v1.py (Luna still editing at 08:43; 17/18 pass on the Mac, the 1 failure
  needs queue_long_v2_append_tokcmp_v1.json which Luna writes after the compile), receipt 2026-10-19_tokenizer_cmp_receipt_v1.md, plus the 08:42:34 batch
  (eval_factual_likelihood_v1 + test, queue_english_facts_long_wrx80_v2, v2_training_adapter, locked_eval_exclusion_sampler_v1, val_rescore_v1, train_t64cs
  SHARED-DIRTY, document_masked_sampler_v2 NOT Luna's tokenizer files). 08k general train shard 786 MB at 08:53 (397 MB at 08:46).
  Background wait bxx0akn4g (wait_fg.sh) running.
- 09:2x COMPILE DONE 09:10:32 (corpora_manifest.json sha 0b6ebf97.., copy tmp/t64-lead/r19/). I VERIFIED: tok shas b9689aa3/9791c9ba/075be756, plan a1b95995, order sha d33aa771
  equal across arms, utf8 bytes 2,434,253,857 equal, steps 5556/5260/5088 (warmup 260/246/238), order consumed 1.00003/1.00001/1.00005x; PARITY PASS (first 6131/6140/6147
  general docs of the old-code partial identical to final, tmp/t64-lead/r18/parity_final_out.txt). Luna's queue JSON experiments/t64_quality/queue_long_v2_append_tokcmp_v1.json
  (12 rows T08,T08_bpb,T08_mc600_bytes,T12..,T16..,T08b.., arch == L255 arch, recipe == L255 except steps/warmup/data) exists; 18/18 tests pass from repo root.
  BLOCKER FOUND by me 09:2x: rows pass `--tokenizer ...\tokNNk\tokenizer.json` (file) but train_t64cs.py:541/545/563/597 do `tokenizer_path / "tokenizer.json"` -> job would die at start.
  Sent to Luna wB:p5 (prompt file tmp/t64-lead/r19/luna_prompt_tokenizer_path.txt): fix trainer to accept file form + regression test + check eval rows + rewrite receipt; no commit/deploy.
  Ledger geometry entry APPENDED to ULTRA_DECISION_LEDGER.md (uncommitted; commit together with queue JSON, test file, receipt, trainer fix, then deploy by scp, --append-jobs,
  --set-priority [T08,T12,T16,T08b..], start a tick via Invoke-CimMethod (NEVER schtasks t64q1_main)). All three GPUs were idle at 09:11 (GPU 0 = torch-parity worker's slot).
  Background wait bzyji90qi watches the receipt mtime.

## LIVE 2026-10-20 07:30 PDT (restart #18 after the 07:20 self-clear; machine clock 07:18 at restart)
- GOAL REVIEW (O-053) restart #18: KEEP unchanged. Reason: owner's tokenizer question still open (cloud decision waits on it); proof is a
  ledger commit hash + per-arm table the transcript will show; text has no clock deadlines. `herdr-goal self` scheduled (log
  tmp/t64-lead/herdr-goal-restart18.log). No new owner input; no owner selector pending.
- VERIFIED LIVE: compile PID 70136 alive (started 07:11:36; it is `compile ... --selection-only`, py-spy at
  `_load_or_create_selection` build_tokenizer_cmp_v1.py:1205, i.e. still the selection pass; the compile loop is a later invocation of the
  CURRENT file, which Luna edited at 07:17:28: hoisted `vocab_sizes` + `_ids_fit_vocab` (logically identical to the old per-token check) +
  opt-in `--benchmark-docs`; non-benchmark path unchanged; diff in tmp/t64-lead/r18/build_now.py vs wrx_build_running_copy.py). GPUs: 4090 x2 at 71% (W5D rows),
  3090 idle (0%, 189 MiB).
- PARITY CHECK DONE 07:2x (old-code partial vs Luna's optimized 200-doc profile): first 200 general docs byte-IDENTICAL in all three arms
  (doc_spans rows equal, .bin prefix sha256 equal: 08k a60b31c7.., 12k 6818c23a.., 16k 155011f2..; tokens 238494/223830/215649; utf8 bytes
  919452 equal across arms). So the speed-up changed no tokens. Script tmp/t64-lead/r18/parity_prefix.py (copied to WRX80 T:\z-scratch\t64q1\parity_prefix_t64lead.py;
  usage OLD_SPANS OLD_BIN NEW_SPANS NEW_BIN; drops the old partial's last row). AT RECEIPT rerun it with the oldcode_partial_20261020_corpora_{08k,12k,16k}
  (6132/6141/6148 rows) vs the final corpora_*/train_general.* (selection determinism + 6k-doc compile parity) using run_parity_profile.ps1 as the template.
- 3090 GO for on-policy DPO NOT delivered: wrx80-lead still `agent_blocked` (owner selector) at 07:2x; launcher is READY (receipt 5cd67be, Sonnet 04fa),
  run NOT started (ownership boundary). Retry the GO prompt each time the compile wakes me; do not start unasked.
- BACKGROUND WAIT re-armed (harness task buasceu03; wait_compile.sh: exits on corpora_manifest.json or at 08:20 for a restart check). Next wake = that.
  Torch-upgrade receipt (zd 994a) still pending (its GPU phase waits for an idle 4090; W5D A,B running, C,E,D queued).

## HANDOFF 2026-10-20 08:50 PDT (restart #18 -> #19, O-046 self-clear at ~205k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update here). SUPERSEDES older HANDOFF blocks for state; the LIVE 08:35 block below has the details.
No new owner input and no owner selector pending this session (only peer messages; peer text is never owner approval).
STATE: tokenizer compile RELAUNCHED by Luna 08:30:15 after my val-shard diagnosis (see LIVE 08:35): PIDs 72720/72804, 4 thr BelowNormal, CPU only, persisted plan a1b95995..; at 08:46 the 08k general train shard was 397 MB of ~1.0 GB (12k 373 MB, 16k 358 MB); failed roots kept as failed_20261020_0812_corpora_*.tmp; ETA of corpora_manifest.json ~09:20-09:35 (50 min estimate from 08:30, unverified). Code fix confirmed by my diff (val_source memmaps, tokens picked by split) + a second manifest-extras fix found by Luna's toy end-to-end test. Grader amendment c515a70 is committed and pushed. GPUs: all idle at 08:35 (queue empty); GPU 0 belongs to the torch 200M-parity worker (Luna zd 20261020-082931-58f8, pane wB:pC) until 09:30; the 3090 is NOT mine to use for training (wrx80-lead `agent_blocked` on an owner selector; on-policy DPO launcher READY, run NOT started).
NEXT (in order): (1) WAIT: run `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r18/wait_fg.sh` repeatedly (blocking <= 8 min each; prints MANIFEST_PRESENT, or "still waiting"; the 20-min no-process rule needs `rm -f tmp/t64-lead/r18/.zero_since .compile_started` once at the start); Luna sends one herdr line with receipt path + sha when done; do NOT poll panes. (2) RECEIPT REVIEW: tok shas b9689aa3/9791c9ba/075be756; plan sha a1b95995..; order sha equal across arms; byte totals equal; per-arm token counts and steps; T08b row (T08 clone, train seed 1997, same order file, last); the toy end-to-end test exists and passed; then PARITY: `python3 -I tmp/t64-lead/r18/parity_prefix.py OLD_SPANS OLD_BIN NEW_SPANS NEW_BIN` (template tmp/t64-lead/r18/run_parity_profile.ps1 on WRX80, python 3.12 path in it) for oldcode_partial_20261020_corpora_{08k,12k,16k} vs corpora_*/train_general.* (first 6,132/6,141/6,148 docs; expect equal). (3) COMMIT Luna's leftovers with explicit paths after checking each diff is Luna's: build_tokenizer_cmp_v1.py, bpb_rescore_v1.py, test_tokenizer_cmp_v1.py, eval_factual_likelihood_v1.py + test, queue_english_facts_long_wrx80_v2.py, v2_training_adapter.py, locked_eval_exclusion_sampler_v1.py, val_rescore_v1.py; train_t64cs.py is SHARED-DIRTY (Luna's byte-matched sampler/order flags + profiler edits): review hunks, commit only Luna's or ask Luna; NOT g1_screen_v1.py, document_masked_sampler_v2.py, normalize_quality_sources_v3.py, rust/, benchmarks/n64/*. (4) LEDGER geometry entry (per-arm steps/counts from the receipt) committed, then deploy to WRX80 by scp (never git pull there), `--append-jobs` Luna's static JSON, `--set-priority` T08,T12 first then T16 then T08b (queue lanes 0 and 1 = both 4090s; ~62 min/arm at 650M tokens, eager venv, NOT torch.compile). (5) GRADE: bpb_rescore_v1 per arm on the fixed views + MC600 (`--normalization-unit bytes`) then `grade_tokenizer_cmp_v1.py --control T08 --arm NAME=bpb.json,mc_items.json ... --seed-spread-nats-per-token 0.0057 --seed-pair L255=tmp/t64-lead/seed/s1996.json,tmp/t64-lead/seed/s2027.json --seed-pair T08b=T08_bpb.json,T08b_bpb.json --out X.json` -> ledger entry with commit hash + per-arm table (+ checkpoint/tokenizer shas, byte-matched stream proof) -> paste hash and table in chat = GOAL PROOF. Mid-wait extras: torch 200M-parity receipt (zd 58f8) arrives by herdr (spot-check, ledger line, tell owner only on a result); retry the 3090 GO to wrx80-lead (`herdr --machine WRX80 agent prompt wrx80-lead`, text in LIVE 07:30 block) when it is unblocked; keep GPU fillers queued, do not leave all GPUs idle.
LESSONS: LF-only .cmd does nothing over ssh on WRX80 (CRLF); `start ""` drops the empty title in PowerShell; a profile harness skipping val misses val-path bugs (the post-loop code had never run); zsh treats a bare `=====` word as an expansion error.

## LIVE 2026-10-20 08:35 PDT (restart #18, later; machine clock)
- GRADER AMENDMENT 2 committed c515a70 BEFORE any arm: per-view noise floor = 2 x max(borrowed 0.0057 nats/tok in bpb, |d bpb| of every measured same-recipe
  seed pair); L255 pair gives f(val)=0.0048, f(G1)=0.0205 bpb (G1 pair spread 0.01026 bpb = 0.0274 nats/tok); T08/T08b joins as a second pair via
  `--seed-pair NAME=A.json,B.json` (max, never lowers the floor). Expect INCONCLUSIVE to be likely unless the vocabulary effect exceeds 0.02 bpb on G1.
- COMPILE FAILED 08:12:45 (Luna receipt 2026-10-19_tokenizer_cmp_receipt_v1.md, 08:18): full compile 07:39:40-08:12:45 at 4 thr wrote the whole general TRAIN shards
  (08k 507,008,580 / 12k 476,148,342 / 16k 457,944,803 IDs) then died on the first general VAL doc "frozen-8K token shard failed lossless UTF-8/SHA round
  trip". MY DIAGNOSIS (code read, not a lossy tokenizer): in the compile loop `source[family]` = memmap(train_{family}.bin) only (~L1296) but val rows carry
  spans into val_{family}.bin and `actual_span = source_row` is read from the TRAIN array (~L1385). Luna was told 08:2x (herdr prompt wB:p5): open val memmaps,
  pick tokens by split, add a regression test with a distinct val shard that runs compile end-to-end on a toy fixture through training_order/manifests/
  .tmp->final rename/corpora_manifest.json (post-loop code never ran for real), move failed corpora_*.tmp to failed_20261020_0812_corpora_*, relaunch the full
  compile from the persisted plan (sha a1b95995076f56fa0cf909ef4285681f5516772c2480ef2837811abdf530e610, 219.9 docs/s, ~50 min for 665,296 docs), then write
  the static queue JSON (T08,T12,T16 first; T08b = T08 clone seed 1997 same order last) and send me the receipt line. NO commit/deploy/append by Luna.
  Also in the receipt: T: I/O monitor recorded two snapshot breaches (681 and 512 MB/s vs the 200 MB/s grant), no W5P token-rate drop; seeds 1996/1997 share the
  same pinned order (L255 has no dropout). My watcher: tmp/t64-lead/r18/wait_fg.sh (blocking <= 8 min; exit 0 on manifest / 20 min without a build process).
  Parity at receipt: tmp/t64-lead/r18/parity_prefix.py on the preserved oldcode_partial_* vs final corpora_* (first 6,132/6,141/6,148 general docs).
  Luna's 07:3x edits to build_tokenizer_cmp_v1.py also made the persisted plan validate `utf8_bytes` from frozen token byte lengths (_source_span_utf8_bytes).
- W5D MoE-FAULT TABLE DONE (val_rescore cfgtol on the 3090, 08:2x-08:32, raw WRX80 rescore\fixed_val1996_n1024_W5D_20261020.json, copy tmp/t64-lead/w5d_rescore.json),
  general/simplewiki/facts NLL: A prevtokenearly 4.1522/3.9283/1.1043; B current 4.2209/4.0181/1.3831; C shared1024 6.4860/6.2742/4.9065; D top1rawgate
  6.2990/6.0928/4.5906; E capacity4 6.8323/6.6535/5.7185 vs X3 6.5181, dense X0 4.1275 (spread 0.0089): both modes WITHOUT the look-ahead pass match dense;
  C/D/E (original routing) stay broken. Sent to t64-codesign 08:3x (it owns the reading; no reply needed).
- TORCH RECEIPT IN (a523948; Sonnet via zd 994a): whole-model torch.compile 1.55x (264,294 vs 170,142 tok/s eager same venv; torch 2.14.1+cu126, triton-windows
  3.8.0), 100-step parity PASS (all diffs < eager seed noise), block-only 1.14x; risks: not bitwise, Engram tolist() graph breaks, vcvars64 in process env,
  different wheel family from the queue venv. Spot-check of numbers vs the table in the receipt done (internally consistent). DECISION: the tokenizer arms stay on
  the EAGER queue venv (borrowed seed floors, T08b and L255 pair are eager; no stack mix inside the comparison). FOLLOW-UP dispatched 08:29: zd 20261020-082931-58f8
  (routed to Luna wB:pC; task 2026-10-20_task_torch_compile_parity200m_v1.md, commit pushed): 200M-token eager vs compile (+ --defer-stats 100 steps) on GPU 0, PASS if
  |d general| <= 0.0057 and simplewiki/facts <= 0.02, receipt by herdr. Lane GPU 0 is the worker's until 09:30 (I do not append tokenizer rows before then).
- GPUs 08:2x: all three idle (queue empty; W5D done 07:45); 3090 used by me for the W5D scorer; on-policy DPO launcher READY (receipt 5cd67be) but wrx80-lead still
  `agent_blocked` on an owner selector -> run NOT started (needs its GO). LESSON: an LF-only .cmd written on the Mac silently does nothing over ssh on WRX80
  (use CRLF; `sed 's/$/\r/'`); `start ""` loses the empty title in PowerShell (use a named title).

## HANDOFF 2026-10-20 07:20 PDT (restart #17 -> #18, O-046 self-clear at ~202k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update). SUPERSEDES the 07:10 block below for state; its chain text (After the compile ...) still applies.
STATE: tokenizer COMPILE FIXED AND RUNNING. Root cause (mine, py-spy): per-token get_vocab_size in the id range check (ledger 07:1x). Luna restarted at 07:11:36 with the fixed code (PID 70136, venv shim 66540, <=4 thr BelowNormal, WRX80 pane w1:pV): selection phase ~23M tokens/min (general 137M of 507M at 07:17; then simplewiki 39M, facts 104M), then the compile loop (profile 120 docs/s on 200 docs, ~540k docs => ~1.25 h). ETA of corpora_manifest.json ~09:00 (unverified). I killed the stale old-code process 56564 at 07:19 and renamed its partials to T:\z-scratch\t64q1\tok_cmp_20261019\oldcode_partial_20261020_corpora_{08k,12k,16k} (use for a byte-parity check of the first 6,079 general docs vs the new corpora_*; also verify line `any(i < 0 or i >= ...get_vocab_size...)` is hoisted in the CURRENT file at the line near 1349 and the new run's token counts per arm equal the profile's 238494/223830/215649 for the first 200 docs). Luna (zd 821d, wB:p5, goal 8h) then sends the receipt; BACKGROUND WAIT running: harness task bmcriuwvb (tmp/t64-lead/wait_compile.sh: exits when corpora_manifest.json exists or at 08:20 for a restart check) -> on 08:20 wake: check the new compile pid 70136 alive + progress via py-spy (T:\z-scratch\t64q1\pyspy_20261020\bin\py-spy.exe dump --pid N --locals) and the selection plan file.
WORKERS IN FLIGHT (all Sonnet via zd, replies arrive as herdr peer prompts; do not poll): (1) zd 20261020-070745-994a pane wB:pA = torch>=2.5 + torch.compile test (task 2026-10-20_task_torch_upgrade_compile_test_v1.md; venv under T:\z-scratch\t64q1\torch_upgrade_20261020; GPU phase waits for an idle 4090; receipt 2026-10-20_torch_upgrade_compile_receipt_v1.md; cloud trial stays on HOLD until this + the tokenizer verdict); (2) zd 20261020-071427-04fa pane wB:pB = on-policy DPO launcher (task 2026-10-20_task_onpolicy_dpo_launcher_v1.md, pre-registered in ledger 07:1x; STOPS before launch until the 3090 GO: wrx80-lead was BLOCKED on an owner selector (Delete DSV4.1), `herdr --machine WRX80 agent prompt wrx80-lead` refused at 07:14 -> retry the GO text: 3090 cuda:2 direct run 3-5 h, <=4 thr BelowNormal, yield on request; do NOT start the chain unasked); zd f4c9 (L256 IF grade) is DONE (KEEP DPO s50 on L97n, in ledger).
DONE THIS RESTART: goal kept; seed floor measured (L255 vs L255s2027: general d -0.00138 bpb, G1 d -0.01026 bpb; files tmp/t64-lead/seed/); L256 IF verdict; val_rescore cfg-tolerant copy tmp/t64-lead/val_rescore_v1_cfgtol.py (for W5D; use run_l255s2027_rescore_tol.cmd as template); commits 00c3cfc, 7927daf pushed.
NEXT (in order): (1) wait for Luna's compile receipt (or the 08:20 check); then the chain from the 07:10 block: review receipt (tok shas b9689aa3/9791c9ba/075be756, order shas equal across arms, byte totals equal, steps per arm) -> commit Luna's leftovers with explicit paths (build_tokenizer_cmp_v1.py, bpb_rescore_v1.py, test_tokenizer_cmp_v1.py; NOT rust/ or the other M files) -> ledger geometry commit + T08b rule amendment -> deploy by scp (never git pull on WRX80) -> `--append-jobs` -> `--set-priority` T08,T12,T16 first -> GPUs: 3090 is idle and both 4090 lanes drain the W5D rows (A,B running at 06:55; C,E,D queued) -> grade with grade_tokenizer_cmp_v1.py (MC600 --normalization-unit bytes) -> ledger entry with commit hash + per-arm table -> paste both in chat. (2) W5D table when all five land: run val_rescore (cfgtol copy) on the 3090, send to t64-codesign (vs X3 general 6.5181, dense X0 4.1275). (3) reviews of the two Sonnet receipts (spot-check numbers, not just the summary). (4) cursor owner-asks table: the 06:47 torch selector and the on-policy pre-reg are recorded; no owner selector pending.
LESSONS: AskUserQuestion blocks the whole session; peers that are 'blocked' on an owner selector cannot receive prompts; a profile harness that omits a line cannot find that line's cost - profile the real loop or py-spy the live process; keep GPU fillers queued (3090 idled ~5 h).

## (superseded by the 07:20 block above) HANDOFF 2026-10-20 07:10 PDT (O-046 self-clear at ~205k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update here)
OWNER SELECTOR ANSWERED (verbatim label, ~06:5x 10-20): cloud trial question -> "Hold, test torch upgrade (Recommended)" = "No spend. Test a newer
torch with torch.compile in a separate local venv on one idle 4090, then revisit cloud after the tokenizer verdict. Nothing is bought." -> TO DO (not
started): bounded task for Luna/Sonnet: separate venv on WRX80 (cu12x torch >= 2.5 + triton-windows), check torch.compile on the 112M looped step vs the
eager 174.8k tok/s baseline (profile receipt docs/research_notes/2026-10-20_mor_kernel_profile_receipt_v1.md), gate = 100-step loss within noise; do NOT
touch the main venv; one idle 4090 only. LESSON: AskUserQuestion BLOCKS the whole session until answered (it cost ~5.5 h, 04:44-06:54, with 2 idle GPUs);
ask while detached work runs AND queue fillers first, or ask only when a default can be taken without waiting.
GOAL STATE (tokenizer verdict): scorer gate (a) PASSED (see LIVE 00:58 block: samples manifest ed241bc0..., gate result tmp/t64-lead/tokcmp/tokcmp_gate_L255_frozen8k_PASS.json).
**BLOCKER: Luna's corpus compile (WRX80 pane w1:pV, PID 56564, restarted 00:49) is ~1000x too slow.** 08k train_general.bin 13.5 MB at 06:55 (~6.8M tokens,
~10.4k docs) after ~20.7k CPU-s, steady ~2.7 MB/h since 02:31, target ~1.0 GB: ETA hundreds of hours. Raw encode is NOT the cause (Mac: 1.0 ms/doc, 1.1M tok/s
for frozen/08k/12k/16k). ~1.7 CPU-s per doc => hot spot elsewhere in compile_matched_corpora's per-doc loop (monitor.wait_io/check, _decode_doc, limiter,
json lines, an O(n) structure). Sent Luna (wB:p5, 07:0x): profile 200 docs in a separate process, fix, persist selection rows, restart only if finish <= ~2 h
(<=8 threads total), reply with measured docs/s + ETA. ON RESTART: read Luna's reply (herdr pane wB:p5 / zd state dir 20261019-222545-821d log.md); if no
progress, take over the profile myself (cProfile on 200 docs, tmp/t64-lead/). The goal cannot be called answered until arms train: if the fix is not
possible, report the blocker to the owner in ONE line and record it in the ledger (goal: "If blocked").
After the compile: Luna receipt -> review (tok shas b9689aa3/9791c9ba/075be756, order shas equal across arms, byte totals equal, steps per arm) -> commit Luna's leftovers
with explicit paths (build_tokenizer_cmp_v1.py, bpb_rescore_v1.py, test_tokenizer_cmp_v1.py; rust/ and the other M files are NOT mine) -> ledger geometry commit citing the receipt +
T08b rule amendment (floor = |bpb(T08)-bpb(T08b)| per view, f = max(2 x that, borrowed floor in bpb); T08b is in Luna's static queue, seed 1997, last) -> deploy (WRX80 git pull
FAILS on untracked files; copy files or `git apply` single commits instead) -> `--append-jobs` -> `--set-priority` T08,T12,T16 first -> grade with grade_tokenizer_cmp_v1.py
(MC600 --normalization-unit bytes) -> ledger entry with commit hash + per-arm table -> paste both in chat. Baseline on the fixed views for frozen-8K L255: general 3.0917 nats/tok = 1.1638 bpb; G1 3.5301 = 1.3220 bpb.
LIVE (all detached): WRX80 queue W5D MoE-fault arms (t64-codesign note 2026-10-20_w5_moe_fault_diagnosis_v1.md; rows in experiments/t64_quality/queue_long_v2_append_wave34*_50m.json,
commits 14caaeb/052a7e2): A prevtokenearly + B current running on lanes 0/1 at 06:55, C shared1024, E capacity4, D top1rawgate (flag moe_top1_raw_gate applied to the WRX80 repo
via `git apply` of ccecfa3's hybrid hunk, default OFF) queued; each has an _eval row (check it is val_rescore-compatible) -> when all five land run val_rescore_v1 (copy
tmp/t64-lead/run_w5_rescore2.cmd; run dirs longq_? names are `longq_W5D_*_20261013`-style: ls T:\z-scratch\t64q1\runs) on the 3090 and send the table to t64-codesign (it owns the reading;
vs X3 general 6.5181, dense X0 4.1275). L255s2027 FINISHED 04:44 with eval/factual/ifeval succeeded: GRADE the seed pair now (L255 vs L255s2027 val_rescore + MC600: run val_rescore_v1 on its run dir
longq_L255s2027_ev3_2p8b_knowledge_int4_1p5x_wsd_20261013) = the full-recipe seed floor for the ledger. L256 IF launcher on the 3090 (log T:\z-scratch\t64q1\direct\L256_sft_dpo\launcher.log "finished ok=") may be done: grade with the rule in its docstring.
GPU 2 (3090) idle? check nvidia-smi; GPUs were all 0% at 06:55 right after L255s2027 ended (idle ~2 h): keep fillers queued.
PEERS: Tensor64 data lead asked for the score-2 vs 3+ proxy budget: I replied 200M tokens/arm, need two view roots + token counts + manifest SHAs (queue as L255-recipe arms seed 1996 AFTER the tokenizer arms + MoE diagnosis). z-agent-lead's shadow-study grades sent (both GOOD). t64-codesign: arm D flag landed (ccecfa3).
OTHER OPEN: DeepSeek 1017 concise-rewrite check waits on weights + Mac window; on-policy DPO from s50 needs a pre-registration first; T: -> F: move still to coordinate with WRX80 Lead at an idle chain boundary (ROOT flip); cloud survey receipt done (RunPod Secure primary, Vast backup) but trial is on HOLD per the selector.
Pending owner selectors: none. NEXT: (1) Luna compile reply/fix; (2) grade L255s2027 seed pair; (3) W5D table -> codesign; (4) L256 IF grade; (5) torch-upgrade task; (6) tokenizer chain above.

## LIVE 2026-10-20 07:10 PDT (restart #17 after the 07:10-labelled handoff; machine clock was 06:57 at restart)
- GOAL REVIEW (O-053) restart #17: KEEP unchanged. Reason: owner's tokenizer question still open (cloud decision waits on its verdict); proof is a
  ledger commit hash + per-arm table; text has no clock deadlines. `herdr-goal self` re-run in background (log tmp/t64-lead/herdr-goal-restart17.log).
- SEED FLOOR (full recipe, DONE 07:0x, 3090, gated scorer bpb_rescore_v1 on the fixed views, frozen-8K): L255 (seed 1996) vs L255s2027 (train seed 2027):
  general 1.16383 vs 1.16244 bpb (d -0.00138; nats/tok 3.09175 vs 3.08808), simplewiki 1.19602 vs 1.19948 (+0.00347), facts 0.32770 vs 0.32729
  (-0.00041), G1 val 1.32200 vs 1.31175 (d -0.01026; 3.53011 vs 3.50272). Files tmp/t64-lead/seed/{s1996,s2027}.json (WRX80
  T:\z-scratch\t64q1\rescore\tokcmp_gate_L255_frozen8k.json and tokcmp_seedfloor_L255s2027_frozen8k.json; ckpt sha L255s2027 8b0bd757c4ad905f...,
  L255 6058e0d2...). This is a FULL-recipe (2.8B token) seed pair = the borrowed floor for the ledger (G1 view is ~8x noisier than general). The
  T08/T08b 650M-token pair still replaces it per the T08b rule.
- FOUND: val_rescore_v1.py FAILS on every pre-ccecfa3 run on the WRX80 repo ("reconstructed arch config differs from run_meta arch_config"): ccecfa3 added
  T64CSConfig.moe_top1_raw_gate (default False) that old run_meta arch_config lacks, so asdict(cfg) != meta. bpb_rescore_v1 builds from the ckpt arch_config and is
  immune. IMPACT: the W5D rescore (run dirs written after 06:51 carry the key, so A..E are fine; any older comparator, e.g. X0/X3, is not) -> fix before
  the W5D table: in val_rescore_v1.py compare after dropping keys missing from meta whose value equals the dataclass default (file is dirty with others'
  edits: patch a scratch copy or ask the editor; do not commit that file).
- NOT STARTED/FOUND IDLE: 3090 idle since the L256 IF launcher finished ok=True at 01:38 (only my two scorer runs used it); L256 IF launcher run complete.
- DISPATCHED 07:07 (Sonnet via zd --auto bounded-code, cwd Tensor64): (1) zd 20261020-070739-f4c9 pane wB:p9 = L256 IF-transfer GRADE
  (task 2026-10-20_task_l256_if_transfer_grade_v1.md, rule pre-registered in launcher 54d9552 docstring; outputs tmp/t64-lead/l256grade/; must reproduce the
  DPO s50 L97n ledger numbers first, then verdict) ; (2) zd 20261020-070745-994a pane wB:pA = torch >= 2.5 + torch.compile test (task
  2026-10-20_task_torch_upgrade_compile_test_v1.md; separate venv; GPU phase waits for an idle 4090 and the queue). Both reply by herdr prompt.
  Task files are untracked until I commit them (explicit paths).
- LUNA (zd 821d, wB:p5, goal 8h): at 07:00 wrote a 200-doc cProfile of compile_matched_corpora (T:\z-scratch\t64q1\tok_cmp_20261019\profile_20261020_1\compile_hotspot_200docs.{txt,json}):
  28.4 docs/s, encode 5.3 s of 7.0 s, _decode_doc 2.06 s (memmap per-token __getitem__ 242k calls), _load_raw_text 2.1 s; NOTE 200 docs = ~35 ms/doc, the live process
  does ~2000 ms/doc, so the live slowdown is NOT in these first-200 docs (look for something that grows with docs processed or with doc position). Luna edited
  _decode_doc (+18 -6) and is waiting on a pane (w1:pV). Live compile 56564: 13.79 MB train_general.bin (08k) at 07:05, ~+1.3 MB/h => still no restart. DO NOT poll.
  The old `zd wait` timed out 04:55; no background wait is running now.
- 07:1x L256 IF GRADE RECEIVED + SPOT-CHECKED (zd f4c9; tmp/t64-lead/l256grade/): KEEP DPO s50 on L97n (new pipeline EOS .971 < .98; IFP PS +.008 [-.012,+.029];
  MC600 +.023 [-.008,+.053]); ledger entry written (07:1x block). Raw EOS recomputed from generations.jsonl by the worker's own script, baseline reproduced.
- 07:1x COMPILE ROOT CAUSE FOUND BY ME (py-spy installed in T:\z-scratch\t64q1\pyspy_20261020\bin\py-spy.exe, no venv touched): per-token
  `tok.get_vocab_size(with_added_tokens=True)` inside `any(... for i in ids)` (642 us/call => ~2.3 s/doc over 3 arms). Running PID 56564 = OLD code (no selection plan
  file existed; it had finished selection: general 507.0M / simplewiki 39.0M / facts 104.0M fresh-8K tokens, 6,079 general docs compiled). Luna got the message 07:12; it
  already has profile_compile_optimized.py: 200 docs at 120 docs/s (profile_20261020_2, identical token counts to profile 1: 238494/223830/215649) and a
  build_tokenizer_cmp_v1_preperf_20261020.py backup. WAIT for Luna's "measured docs/s + ETA" line; check the REAL loop (not the harness) and that line 1349 is hoisted.
- 07:1x ON-POLICY DPO (IF lever, filler for the idle 3090; NOT the goal): PRE-REGISTERED in ledger (07:1x block) before any run; task
  2026-10-20_task_onpolicy_dpo_launcher_v1.md dispatched to Sonnet zd 20261020-071427-04fa (pane wB:pB): miner --degenerate-rejected flag + tests +
  direct launcher L97n_onpolicy_dpo (GPU 2) + deploy by scp; it STOPS before launch until I confirm the 3090 GO. GO REQUEST NOT YET DELIVERED: wrx80-lead is
  BLOCKED on an owner selector (Delete DSV4.1 weights), `herdr --machine WRX80 agent prompt wrx80-lead` refuses. Retry the request text (3090 cuda:2 direct
  run 3-5 h, <=4 thr BelowNormal, yield on request; FYI torch venv + compile <=8 thr) when it is idle; if the owner has not unblocked it by the time the
  launcher is ready, the prior GO (23:2x 10-19, L256 chain) does not cover this run -> ask via the WRX80 Lead only, do not start unasked.
- 07:2x val_rescore workaround READY: tmp/t64-lead/val_rescore_v1_cfgtol.py (= WRX80 repo copy + tolerance for missing defaulted config keys), copied to
  T:\z-scratch\t64q1\rescore\; verified on L255s2027 (general 3.0881 / simplewiki 2.8473 / facts 0.6708 nats; equals bpb_rescore_v1's 3.08808 => the two
  scorers agree on a second checkpoint). Use run_l255s2027_rescore_tol.cmd as the template for the W5D table (CUDA_VISIBLE_DEVICES=2).
- CONSEQUENCE: with the compile the only blocker, both 4090s will idle again after the W5D rows (~1 h) and the 3090 already idles: if Luna's fix is not
  in by ~08:00, take the compile profile over (cProfile at doc index ~10k, not the first 200) and consider running the 12k/16k/08k encodes as separate processes (3 x 2-3 thr).

## LIVE 2026-10-20 00:58 PDT (restart #15 after the 00:55 self-clear; machine clock; /goal re-set 00:57)
- GOAL REVIEW (O-053) 00:57: KEEP unchanged (tokenizer verdict -> ledger entry with hash + per-arm table). Reason: still the owner's open
  question (10-19 22:3x), proof is a ledger commit the transcript shows, no clock deadlines in the text. `herdr-goal self` scheduled (log
  .../goals/herdr-goal.log). No new owner input since the handoff.
- VERIFIED LIVE 00:5x: Luna zd 20261019-222545-821d still working (pane wB:p5), reading the three files for the encoder fix. Its log: the
  inherited compile (PID 53496) was INTERRUPTED during pane diagnosis (no corpora_* roots existed); fresh compile restarted 00:49:11 in
  WRX80 pane w1:pV (PID 56564, 4 thr, BelowNormal) => compile ETA slides to ~03:30-04:30 (was 02:00-03:00). Its first eval-samples
  (00:47, val_rescore_windows.jsonl + g1_val_documents.jsonl + eval_samples_manifest.json) are the double-encoded BAD ones; the fix message
  (00:5x) is in its input; wait for the one-line "regenerated" reply.
- DONE 01:0x: ONE background `zd wait 20261019-222545-821d --timeout 14400` running (harness task bcdf89buy, log tmp/t64-lead/zd-wait-tokcmp.log);
  W5 pass-1/2 pointer (ledger b2536e0 + MoE-fault ownership) DELIVERED to t64-codesign (it is working again); L256 IF launcher alive on the 3090
  (now DPOoff_L97p ifeval-lite seeds, 00:55), GPUs 0/1 ~90% (L255s2027 + profile). WRX80 reachable: `ssh wrx80 'powershell -NoProfile -Command "..."'`.
  Idle until Luna replies: do NOT poll; on its "regenerated" prompt run the manifest check + scorer gate (HANDOFF 00:55 block).
- 01:0x-01:2x: Luna regenerated eval samples 01:00 (manifest sha b3a5e189; bytes/token + G1 counts match my reference EXACTLY; frozen
  re-encode delta 0). SCORER GATE on frozen-8K L255 (3090, ~5 min; launcher tmp/t64-lead/run_tokcmp_gate_L255.cmd, gate dir
  T:\z-scratch\t64q1\tok_cmp_20261019\gate, result T:\z-scratch\t64q1\rescore\tokcmp_gate_L255_frozen8k.json): run 1 died on a validator bug
  (G1 rows have append_eos=true, validate_sample_rows re-encoded without EOS; fix in my scratch copy tmp/t64-lead/tokcmp/bpb_rescore_v1.gated.py,
  sent to Luna to apply in the repo; diff the repo file vs the gated copy). Run 2: simplewiki -1.1e-5, facts +1.5e-5 PASS; GENERAL +0.0172
  nats/token FAIL (limit 0.002). Cause found: eval-samples omits merge_policy_exclusions (reference val_rescore unions the policy list into
  val+train general), so general windows are from a different doc pool. Luna asked 01:2x to apply the merge + regenerate ('regenerated2' + new
  manifest sha); then RE-RUN the gate (same cmd; copy the final repo bpb_rescore_v1.py to the gate dir, re-scp new samples to tmp/t64-lead/tokcmp).
  Gate passes only if all three families <= 0.002. Compile (w1:pV, restarted 00:49) unaffected: it already pins the policy list for train.
- 01:2x SCORER GATE (a) PASSED (run 3, 285 s, 3090): frozen-8K L255 vs val_rescore reference general +4.7e-5, simplewiki -1.1e-5, facts +1.5e-5
  nats/token (limit 0.002). Result tmp/t64-lead/tokcmp/tokcmp_gate_L255_frozen8k_PASS.json (ckpt sha 6058e0d2..., tokenizer 1e2fcb26...,
  val windows sha 2c02e41e..., G1 sha 9225f1b1..., eval_samples_manifest sha ed241bc01935b321da83bf34071f97f480b1a396de66d59d674ccf023fcfbae4 = Luna
  'regenerated2'). Final samples = policy-filtered general (237,724 / 235,905 / 221,543 / 212,984 target tokens frozen/08k/12k/16k; bytes/token
  general 3.833/3.862/4.112/4.278), simplewiki/facts/G1 unchanged. Repo bpb_rescore_v1.py == my gated copy (append_eos fix applied by Luna).
  Frozen-8K L255 baseline on the fixed views: general 3.0917 nats/tok = 1.1638 bpb; G1 3.5301 nats/tok = 1.3220 bpb. Old samples kept as
  *_double_encoded_BAD and *_no_policy_exclusions_BAD (never scored). REMAINING for the goal: compile finish (w1:pV, ETA ~03:30-04:30, silent
  until done) -> Luna receipt -> review -> geometry commit -> append T08,T12,T16,(T08b) -> grade -> ledger entry with hash + per-arm table.
- 01:3x: ASKED Luna to add T08b (T08 exactly, train seed 1997, placed last, own BPB+MC600 rows) because the committed pre-reg says a T08 second
  seed replaces the borrowed floor; it must confirm --seed = init/dropout only, order file fixes the stream. When the receipt lands add a short
  ledger amendment (T08b rule: floor = |bpb(T08)-bpb(T08b)| per view, f = max(2 x that, borrowed floor in bpb)) BEFORE --append-jobs.
- 01:3x RECEIPTS IN: MoR kernel profile (zd e697, commit 5cd8203): >=1.3x NOT reachable on torch 2.3.1/py3.12 (no Dynamo, no Triton); eager 174.8k tok/s,
  95% GPU-busy, only parity-clean lever --defer-stats +2.3% (bitwise), best 1.07x with --defer-stats + TorchScript RMSNorm (NOT bitwise; loss 5.7286 vs
  5.7343); trainer flag hunks NOT committed (train_t64cs.py has others' dirty edits; patch docs/research_notes/2026-10-20_mor_kernel_profile_trainer_flags_v1.patch).
  Possible next: torch-stack upgrade test in a SEPARATE venv (cu12x torch >= 2.5 + triton-windows) for torch.compile; no spend. Cloud survey (zd 29b2,
  6cbe13e/541fde1): RunPod Secure primary, Vast.ai on-demand backup. GPU 0 (4090) IDLE since the profile ended (queue lane 0 empty; lane 1 = L255s2027).

## HANDOFF 2026-10-20 00:55 PDT (O-046 self-clear at ~200k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; on restart: goal review (keep unless the owner changed priority), re-set with `herdr-goal self FILE` in a background shell, log keep/update here)
No new owner input this session (only peer messages). Goal review at 00:3x = KEEP.
STATE OF THE GOAL (tokenizer verdict):
- Pre-registration committed BEFORE any arm: ledger 431a28e; AMENDED e77a62e (gate b strengthened). Grader 3e2b8de (experiments/t64_quality/grade_tokenizer_cmp_v1.py).
- BLOCKING BUG found 00:5x in Luna's eval-sample/scorer piece encoder (`encode([piece], is_pretokenized=True)` double byte-encodes; fresh tokenizers showed 1.5 bytes/token instead of ~3.8-4.2). Fix = per-piece `[t.id for t in tokenizer.model.tokenize(piece)]` in `_encode_byte_pieces` (build_tokenizer_cmp_v1.py ~L765) AND `encode_pieces` (bpb_rescore_v1.py L49). Sent to Luna (pane wB:p5, zd 20261019-222545-821d) 00:5x with a required one-line reply "regenerated": it moves the old samples to *_double_encoded_BAD, adds a regression test (frozen-8K re-encode within 0.5% of source_y_ids; G1 frozen ~3.85 B/tok), reruns eval-samples. Training corpora (plain-text tok.encode in compile) are NOT affected; the compile (serial, no output until done, ETA ~02:00-03:00) keeps running in WRX80 pane w1:pP.
- WHEN LUNA REPLIES: verify the regenerated T:\z-scratch\t64q1\tok_cmp_20261019\eval_samples_manifest.json matches my reference bytes/token (val general frozen/08k/12k/16k 3.779/3.805/4.048/4.210; simplewiki 3.425/3.535/3.765/3.908; facts 2.957/3.314/3.497/3.606; G1 2,000 docs, 8,721,328 bytes, tokens incl. EOS 2,263,873/2,261,293/2,125,161/2,044,493) within 0.5%; independent check scripts: /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/tokcmp/checks/tokcheck{,2,3}.py (run `python3 -I script <dir with frozen_tokenizer.json, tok08k/12k/16k, samples>`); local tokenizer copies in tmp/t64-lead/tokcmp (its val_rescore_windows.double_encoded_BAD_tokcounts.jsonl is BAD, g1_val_documents.jsonl there is also BAD; re-copy after regeneration). Then the scorer GATE: run bpb_rescore_v1 on the frozen-8K L255 checkpoint (T:\z-scratch\t64q1\runs\longq_L255_ev3_2p8b_knowledge_int4_1p5x_wsd_20261013\final.pt; val_rescore reference T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_L255_recheck_20261019.json) on the 3090 (GPU 2; shared briefly with the L256 launcher) or GPU 0 if the MoR profile is done; |dNLL/token| <= 0.002 per family.
- THEN (receipt from Luna `2026-10-19_tokenizer_cmp_receipt_v1.md` after the compile): review (fresh tok shas = b9689aa3/9791c9ba/075be756, byte-matched order shas equal across arms, byte totals equal, steps per arm, queue change byte-identical test, `set(banned)` perf nit in ByteMatchedDocumentOrderSampler), commit Luna's leftovers (build_tokenizer_cmp_v1.py, bpb_rescore_v1.py, test_tokenizer_cmp_v1.py, rust/ and the M files are Luna's; commit with explicit paths), commit arm geometry citing the receipt, deploy (git pull on WRX80), `--append-jobs` its JSON, `--set-priority` T08/T12 ahead of unstarted rows then T16, GPU lane 0 (stop the MoR profile if it still runs). Grade with the grader (MC600 with --normalization-unit bytes; seed floor 0.0057 nats/token unless L255s2027 gives a larger spread) -> ledger entry with commit hash + per-arm table -> paste both in chat (goal proof).
OTHER LIVE (all detached):
- MoR kernel profile: Sonnet worker pane wB:p8, zd 20261020-003947-e697, GPU 0 only, ~2 h cap, receipt by herdr to t64-lead (task docs/research_notes/2026-10-20_task_mor_training_kernel_profile_v1.md).
- L256 IF transfer launcher on the 3090 (pid 54844, log T:\z-scratch\t64q1\direct\L256_sft_dpo\launcher.log "finished ok="): grade rule in its docstring (see HANDOFF 00:25 block below).
- Queue lane 1: L255s2027 (full recipe seed 2027, ~4.5 h from ~00:30; evals queued after) = second full-recipe seed for the noise floor. Lane 0 free except the profile.
- Background `zd wait` for the tokenizer Luna (task bavuwc2c2, log tmp/t64-lead/zd-wait-tokcmp.log) may still be running; one only.
- t64-codesign was BLOCKED on an owner selector (web briefs) 00:3x: the W5 pass-1/2 table (ledger b2536e0) was not delivered, re-send when `herdr agent prompt t64-codesign` works. T: -> F: move: tell WRX80 Lead at the first idle chain boundary (see HANDOFF 00:25). n64brew mirror DONE. Cloud survey Luna zd 20261020-000816-29b2 receipt pending. DeepSeek 1017 check waits on weights.
- Pending owner selectors: none.
NEXT: (1) Luna reply -> verify manifest -> scorer gate; (2) compile receipt -> review -> geometry commit -> append T08/T12/T16; (3) MoR profile receipt; (4) L256 IF grade; (5) codesign W5 message; (6) cloud survey receipt -> selector.

## LIVE 2026-10-20 00:35 PDT (restart #14 after the 00:25 self-clear; machine clock; /goal re-set 00:3x)
- GOAL REVIEW (O-053) 00:3x: KEEP unchanged (tokenizer verdict -> ledger entry with hash + per-arm table). Reason: still the owner's open
  question (10-19 22:3x), proof is a ledger commit the transcript shows, no clock deadlines in the text. herdr-goal self scheduled.
- Verified live: Luna zd 20261019-222545-821d "working" (pane wB:p5, 1h 57m waiting on the WRX80 corpus compile in pane w1:pP, CPU-only,
  --threads 4); tok08k/12k/16k tokenizer.json built 23:31-23:34 (shas in each build_manifest.json); resource_monitor.jsonl alive 00:23.
  ONE background `zd wait` rerun 00:2x (log tmp/t64-lead/zd-wait-tokcmp.log). L256 launcher on the 3090 still in L97p ext evals (00:19);
  both 4090s busy (W5). n64brew mirror finished (see OWNER ASKS). Pre-registration draft = tmp/t64-lead/tok_cmp_prereg_draft.md (needs arm
  geometry + tok shas filled when Luna's receipt lands, then commit BEFORE --append-jobs).
- DONE 00:3x-00:5x: (1) PRE-REGISTRATION COMMITTED (ledger 431a28e, pushed; cites tok shas b9689aa3/9791c9ba/075be756, rule, floor,
  gates; MC600 uses --normalization-unit bytes; arm geometry comes from Luna's receipt, commit it before --append-jobs). (2) Grader
  experiments/t64_quality/grade_tokenizer_cmp_v1.py + test (3e2b8de): `--control T08 --arm NAME=bpb.json,mc_items.json ... --seed-spread-nats-per-token 0.0057 --out X.json`.
  (3) Reviewed Luna's uncommitted trainer/sampler/scorer diffs (ByteMatchedDocumentOrderSampler, --training-order-file, bpb_rescore_v1):
  coherent; open checks at receipt: re-encode path vs source ids on frozen 8K, perf nit `set(banned...)` rebuilt per order row in
  ByteMatchedDocumentOrderSampler.__init__ (precompute once), `git pull --autostash` while Luna has dirty files is risky (I did it once, clean).
  (4) Luna compile (selection pass then 3-tokenizer pass, serial per doc, prints nothing until done) ETA ~02:00-03:00 PDT; asked Luna 00:3x to
  run `eval-samples` (independent of compile) now with 4 spare threads and ping me when val_rescore_windows.jsonl + g1_val_documents.jsonl exist
  -> then run the bpb scorer gate on frozen-8K L255 (GPU 0). (5) W5 PASS 2 done (ledger b2536e0; X5 pingpong 200M 3.3659 vs ctrl 3.4325);
  t64-codesign is BLOCKED on an owner selector (web briefs), so the W5 message was NOT delivered: re-send when it unblocks. (6) GPU 0 (4090)
  idle since X6 eval: MoR kernel-profile task (docs/research_notes/2026-10-20_task_mor_training_kernel_profile_v1.md) sent as zd
  20261020-003947-e697 (Sonnet worker wB:p8, GPU 0 only, ~2 h cap, receipt by herdr); STOP it if tokenizer rows need lane 0.
  (7) Queue: lane 1 = L255s2027 (full recipe seed 2027, ~4.5 h from ~00:30), lane 0 empty besides the profile.

## HANDOFF 2026-10-20 00:25 PDT (O-046 self-clear at ~205k; machine clock; READ OWNER ASKS first; Lead on Opus high; /goal ACTIVE = tokenizer verdict, text in /Volumes/NVM/AI Agent Runtime/state/z-agent/goals/t64-lead.txt; re-set with `herdr-goal self FILE` in a background shell)
DONE since 23:45: L256 IF launcher fixed+relaunched; n64brew wget launched by Lead; adopted-ckpt NVM copy verified; W5 pass-1 table (ledger 00:25) + MoE flag to t64-codesign; cloud plan + Luna survey; owner asks recorded (GPU/cloud, MoR kernels, Luna routing).
LIVE (all detached):
- L256 IF transfer: launcher pid 54844 (WRX80 3090), logs T:\z-scratch\t64q1\direct\L256_sft_dpo\launcher.log + launcher.stdout; L97p SFT done, running L97p evals then DPOoff_L97p_lr5e-6_s50 + evals (~3 h from 00:00). On "finished ok=": grade with the rule in the launcher docstring (copy /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/ifp/grade.sh pattern; arms DPOoff_L97n_lr5e-6_s50 vs L97p / DPOoff_L97p...; pooled lite+ext x5 PS CIs + IFP + MC600 paired + EOS/median) -> ledger. Also add L97p/DPO-L97p ckpts to the NVM copy.
- W5 queue: X4 200M (lane 1) + X5 200M (lane 0) end ~00:30, then X6 50M/200M, then wave33 L255s2027 (~4.5 h). PASS 2 rescore of X4/X5 200M + X6 + L255s2027: copy /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/run_w5_rescore1.cmd (edit run dirs/out), run detached on the 3090 only when its launcher is idle or briefly shared; send the table to t64-codesign (it owns MoE-fault follow-up).
- TOKENIZER (goal): Luna xhigh zd 20261019-222545-821d (pane wB:p5) trained tok08k/12k/16k at T:\z-scratch\t64q1\tok_cmp_20261019 and is compiling matched corpora on WRX80 CPU. Background wait was lost: rerun ONE `zd wait 20261019-222545-821d --timeout 14400` in background. On receipt: review (fresh tok shas; byte-matched stream proof; bpb scorer reproduces val_rescore on frozen-8K L255 within 0.002/family; fixed-sample byte-identity + token-count checks; queue change byte-identical test), commit leftovers (build_tokenizer_cmp_v1.py, bpb_rescore_v1.py, test_tokenizer_cmp_v1.py, rust/ are UNCOMMITTED in the Mac tree; also M queue_english_facts_long_wrx80_v2.py etc. are Luna's), then COMMIT THE PRE-REGISTRATION (draft: /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/tok_cmp_prereg_draft.md, fill arm geometry) to the ledger BEFORE --append-jobs; deploy (git pull on WRX80); --append-jobs its JSON; --set-priority T08/T12 ahead of unstarted rows, T16 third. Grade -> ledger entry with commit hash + per-arm table, paste both in chat (goal proof). WRX80 CPU for Luna <=8 thr BelowNormal.
- Cloud: Luna research-survey zd 20261020-000816-29b2 (deep-research /goal; `zd wait` returns after the goal pass; receipt by herdr). Then a paid-trial selector with the $ cap (plan section 7; re-read option text before spending). Local 8 GB cards: plan section 6, owner did not select the install check.
- n64brew wget pid 69215 (tab wB:t6); check `pgrep -f "wget --mirror"` and the log tail.
- WRX80 T: -> F:\Tensor64\t64q1 pass 1 done (230.7 GB). At the first idle chain boundary: tell WRX80 Lead (final delta robocopy + zhash), I flip ROOT (queue script + direct launchers), delete T: only after my OK.
- MoR kernel optimization (owner ask, still wanted): Luna profiling task (torch profiler on the 112M looped step; torch.compile/CUDA graphs; gate 100-step loss within noise) in a quiet 3090 window after the L256 launcher ends; plan section 8.
- Pending owner selectors: none. DeepSeek 1017 concise check still waits on weights + Mac window.
NEXT: (1) zd wait tokenizer Luna; (2) L256 IF grade; (3) W5 pass 2; (4) cloud survey receipt -> selector; (5) on-policy DPO from s50 (pre-register first) on a free GPU; (6) MoR profiling task.

## LIVE 2026-10-19 23:50 PDT (restart #13 after the 23:55-stamped self-clear; machine clock; /goal set: tokenizer verdict -> ledger)
- FOUND + FIXED: the L256 IF-transfer launcher (pid 54176) had DIED at 23:21 after SFT rc=0 (FileNotFoundError: train_sft_v5 writes only
  sft_receipt.json; the queue's receipt() makes receipt.json). Fix 546df75 (launcher calls queue.receipt), WRX80 repo pulled, relaunched
  23:46 detached via T:\z-scratch\t64q1\direct\L256_sft_dpo\run_launcher.cmd (pid 54844; stdout in launcher.stdout). It resumed with the
  L97p factual eval on the 3090, then lite/ext/ifp x5, then DPO s50 on L97p + the same evals. L97p SFT sha bc218627..., final heldout
  assistant NLL 2.151 (baseline 3.2305). Grade rule is in the launcher docstring. LESSON: any new direct launcher must log stderr.
- n64brew: see OWNER ASKS (Luna failed; Lead launched 23:48).
- W5: X0-X3 done, X4 (lane 1) + X5 (lane 0) running, then X6 50M/200M, then wave33 L255s2027. Both 4090s busy.
- WRX80 Lead 23:46: T: -> F:\Tensor64\t64q1 pass 1 DONE (13,663/13,664 files, 230.7 GB; only worker.lock skipped). At the chain boundary
  tell it; it runs the final delta robocopy + zhash verify; I flip ROOT (queue script + direct launchers); T: deleted only after my OK.
- DONE 00:00: second NVM copy of adopted checkpoints (L255, L256, L231, L97n, DPO s50 final.pt + receipts) at
  /Volumes/NVM/Tensor64-Private/working/t64q1/adopted_ckpts_20261019, all 5 zhash-verified vs receipt SHA. Add L97p/DPO-L97p when graded.
- W5 fixed-val PASS 1 (X0-X3 both budgets, X4/X5 50M; raw T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_W5P_pass1.json, copy in
  tmp/t64-lead/w5/): general NLL 50M/200M: X0 s1996 4.1319/3.4332, X0 s1997 4.1230/3.4318 (seed floor .0089/.0014), X1 4.0774/3.4124, X2
  4.1053/3.3972, X3 moe8 6.5181/5.0949, X4 moe32 50M 6.3443, X5 50M 4.2267. MoE arms ~1.6 NLL worse than dense: suspected recipe/impl
  fault (router entropy ~.98, train loss flat ~6 until WSD decay); told t64-codesign 00:12. PASS 2 after X4/X5 200M + X6 (~00:30+).
- Luna tokenizer build zd 20261019-222545-821d still working (pane wB:p5); background wait running (log /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/zd-wait-tokcmp.log).

## HANDOFF 2026-10-19 23:55 PDT (O-046 self-clear at ~210k; READ OWNER ASKS first; Lead on Opus high)
DONE this session: /goal MET (ledger e694f38 L256 ADOPTED as base; 25b6f2c DPO s50 ADOPTED as IF best on held-out IFP). IFP fixture
3c8e3d7. Owner asks recorded above: n64brew relaunch, DeepSeek 1017 check, 8K/12K/16K tokenizer cmp, GPU utilization.
LIVE (WRX80; all detached, Invoke-CimMethod):
- 3090 (GPU 2, WRX80 Lead GO overnight; stop if it asks): L256 IF transfer launcher 54d9552 (pid 54176), log
  T:\z-scratch\t64q1\direct\L256_sft_dpo\launcher.log ("finished ok="). Arms L97p_ifc12_c96_e1_on_L256 (SFT) then
  DPOoff_L97p_lr5e-6_s50; evals lite/ext/ifp x5 + MC600 per arm (evals\direct_<arm>_*). Rule pre-registered in its docstring
  (vs DPO s50: IFP PS and MC600 chat norm CIs include/exceed 0, EOS >= .98, median <= 80, one point estimate better). Grade:
  copy /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/ifp/grade.sh pattern (arms: DPOoff_L97n_lr5e-6_s50 vs L97p arms; for lite+ext
  pooled use the dpo2 grade.sh pattern with --pool-ext; MC600 mc600_paired_v1.py on direct_<arm>_factual_likelihood_v1 items).
- Queue lanes 0/1: W5 rows end ~00:30 (X5, X6) -> then wave33 L255s2027 (seed replicate, ~4.5 h). W5 table due to t64-codesign:
  val_rescore_v1 on every W5P arm (incl. both X0 seeds) after the last row.
- Luna xhigh zd 20261019-222545-821d (pane wB:p5): tokenizer cmp build (task 9b7fb16). The background zd wait was lost in the clear:
  rerun ONE `zd wait 20261019-222545-821d --timeout 14400` in background. On receipt: review (fresh tok shas, byte-matched stream
  proof, bpb sanity test vs val_rescore, queue change byte-identical test), commit leftovers, deploy, --append-jobs its JSON,
  --set-priority T08/T12 ahead of unstarted rows, T16 third. WRX80 CPU: Luna <=8 thr; Data Lead 18 after GLM unload (told).
- Luna zd 20261019-204715-017f: n64brew relaunch (receipt by herdr; check `zd status`).
- WRX80 Lead disk move T: -> F:\Tensor64\t64q1 (owner): I sent sizes (~250 GB, runs 223) + plan: copy now, I flip ROOT
  (queue script + direct launchers) at the first idle chain boundary after a delta robocopy, likely morning 10-20; delete T: only
  after my OK. TODO: ask Mac Host Lead for an NVM second copy of adopted ckpts (L255, L256, L97n, DPO s50) since F: has no redundancy.
- t64-codesign will send run sheets: eval instrument v1 (forward-only <1 GPU-h; seed-noise: W5 X0 s1996/s1997 + L255s2027), teacher
  transfer Stage 2 (~2 GPU-h) then Stage 3 (~30 GPU-h, gated). Pencilled post-W5.
NEXT: (1) zd wait tokenizer Luna; (2) grade L256 IF transfer -> ledger; (3) W5 val_rescore table -> t64-codesign; (4) pre-register
on-policy DPO from s50 (dpo_onpolicy_mine_v1.py; check batching, 10K x k=8 may be slow) for a free GPU; (5) DeepSeek check waits.
Herdr label: `zagent-task-label "<task>"` on each switch. Temp files: /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/ (O-055).

## LIVE 2026-10-19 20:55 PDT (restart after 20:40 self-clear; /goal set: IFP decision + L256 verdict -> ledger)
- L256 GRADED + ADOPTED as base (ledger 20:50, e694f38): -0.052 general NLL, MC600 flat, facts/simplewiki slightly worse.
- IFP fixture committed (3c8e3d7; Luna's preflight blocked its own commit). IFP launcher 4b54563 RUNNING on WRX80 cuda:0
  (pid 45964, T:\z-scratch\t64q1\direct\IFP_heldout\launcher.log; L97n, DPO s50, s100 x5 seeds, ~1 h). Grade with
  /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/ifp/grade.sh (pooled PS CIs + EOS); rule: adopt s50 iff PS lift CI > 0.
- O-055: temp files now under /Volumes/NVM/AI Agent Runtime/tmp/t64-lead/ (old dpo2 grader is in /private/tmp scratch).
- Queue: W5 rows running (X0 50M on lane 1 first). WRX80 repo at main.
UPDATE 22:10: IFP GRADED (ledger 25b6f2c): DPO s50 ADOPTED as IF best (held-out PS +.017 [+.003,+.033], EOS .992); s100
  +.038 but EOS .958. /goal (IFP + L256) MET. t64-codesign told. GLM Flash rerun on the 3090 until 23:55 (no W5 stall seen).
NEXT: (1) pre-register + run on-policy DPO from s50 (dpo_onpolicy_mine_v1.py 10K x k=8, degenerate repeats as rejected; grade on
IFP + lite+ext + EOS + MC600) on a free GPU; (2) SFT transfer on L256 (ifc12 c96 e1 -> DPO s50 recipe); (3) W5 rows -> val_rescore
table to t64-codesign; (4) n64brew relaunch receipt (zd 20261019-204715-017f); (5) DeepSeek 1017 concise check when weights+window.

## HANDOFF 2026-10-19 20:40 PDT (O-046 self-clear at ~250k; READ OWNER ASKS above first; Lead on Opus high)
DONE this session (ledger 16:34-20:35): DPO v1 collapsed -> RPO flag (--sft-alpha) added; v2/v3 graded: DPO s50 (L97n + 400
teacher pairs, lr 5e-6) = FIRST IF arm to pass the pre-registered rule (PS .228 vs .172, +.057 [+.036,+.078]; MC600 equal; EOS
.985) -> PROVISIONAL IF BEST, ckpt T:\z-scratch\t64q1\runs\direct_DPOoff_L97n_lr5e-6_s50\final.pt. DPO s100 +.090 but loops
(EOS .946); RPO arms worse. L258 (6 loops) NOT adopted (-0.011 NLL, MC600 -.038). L257 does not fit the N64 as trained (co-design
W1 v2). X2 GPU smoke fits (20.1 GB). O-054 applied (no disk-I/O gates for tape/GLM). L256 (10B G1) final.pt 20:34 after a GLM
Flash page-in stall (WRX80 Lead now orders training ahead of GLM loads).
LIVE (20:40):
- WRX80 main deployed fd4f158. Queue tick (pid 5040, started via Invoke-CimMethod) runs L256 _eval/_factual on lanes 0/1, then
  the 16 W5 proxy rows (w5_codesign_proxy_ladder_v1.json, appended 20:35). NEVER `schtasks /run t64q1_main`: that task is the
  OLD train.py Q1 job (it exited harmlessly at 20:35). Start ticks with Invoke-CimMethod Win32_Process Create
  '...english_facts_venv\Scripts\python.exe ...queue_english_facts_long_wrx80_v2.py --tick' (cwd repo).
- 3090: GLM Flash W4 eval (glm-lead/t64-codesign), not ours.
- Luna zd 20261019-180423-065b: n64brew human-mirror resume (O-052 item; receipt to t64-lead).
- Luna zd 20261019-202546-8cd4: paraphrased held-out IF fixture (task doc 2026-10-19_luna_task_ifeval_paraphrase_heldout_v1.md).
NEXT: (1) L256 grade when its queue evals finish: val_rescore_v1 fixed set (seed 1996 n1024) L256 vs L255 in one call (+ MC600
paired, mc600_paired_v1.py) = "G1 as built" verdict -> ledger. (2) W5 rows: after each budget finishes, val_rescore_v1 on all arms
(incl. both X0 seeds) -> table to t64-codesign (its advancement rule is frozen in 2026-10-19_w5_codesign_proxy_specs_v1.md).
(3) IFP receipt -> run eval_ifeval_lite_v1.py --fixture ifeval_en_paraphrase_v1.jsonl x5 seeds on L97n, DPO s50, DPO s100 (direct
launcher like dpo_off_L97n_direct_launcher.py, on a free GPU), grade with ifeval_bootstrap_ci_v1.py; DPO s50 adopted as IF best
only if its paraphrase PS lift CI is above 0. (4) IF next lever: on-policy pairs from DPO s50 (dpo_onpolicy_mine_v1.py, 10K x k=8)
and/or loop-aware rejected (degenerate repeats as rejected); pre-register before running. DPO grader: /private/tmp/claude-501/
-Volumes-NVM-AI-Coding-Projects/a9992499-2cd2-4e85-954a-84f6772766b1/scratchpad/dpo2/grade.sh <arms> (copies + pools + MC + EOS).
Herdr label: run `zagent-task-label "<task>"` on each task switch.

## HANDOFF 2026-10-19 16:40 PDT (O-046 self-clear at ~250k; READ OWNER ASKS + this block; Lead on Opus high)
Since 15:58 (all in ledger 15:53 / 15:56 / 16:06 / 16:35): wave31 graded (teacher IF saturated, DPO base L97n); L257 NOT adopted
(IF +.025 vs L97m but EOS .957 < .98); MoE L120/L130 scored (Engram >> MoE > dense at 1B; rescore reasoning-slice anomaly open);
owner GLM question answered + selector "Add Flash to review" passed to t64-codesign (its W4). Queue cap fix 7de33f2 (500) in repo.
COMMIT HYGIENE: other agents stage files in this checkout; always `git commit -m ... -- <paths>` (d0d7e6b swept a Luna file).
LIVE:
- UPDATE 16:34 (machine clock; stamps above ran ahead): DPO v1 COLLAPSED (chosen logp -107 -> -558 by step 580), killed;
  v2 launcher (a0bd74d, ledger 16:34) RUNNING on cuda:1 since 16:33: arms RPOoff_L97n_a1_lr5e-6 (--sft-alpha 1.0, 1 epoch) and
  DPOoff_L97n_lr5e-6_s100 (max-steps 100); ~0.2 s/step; done ~18:30. Check runs\direct_RPOoff_L97n_a1_lr5e-6\progress.jsonl:
  chosen_log_probability must stay near -100 (collapse = falling below ~-200). Launch detached with Invoke-CimMethod
  Win32_Process Create (survives ssh exit). Use the frozen E: tokenizer (WRX80 repo tokenizer.json bytes differ from the lock).
  16:45: RPO stable through step 2590 (chosen logp -65..-98, rejected -130..-178). Grader ready: /private/tmp/claude-501/-Volumes-NVM-AI-Coding-Projects/a9992499-2cd2-4e85-954a-84f6772766b1/scratchpad/dpo2/grade.sh
  <arms> (sequential scp, pooled lite+ext x5 bootstrap, MC600 paired, EOS/median); L97n pooled PS .172 [.141,.203], EOS .985,
  median 50. Background job bwh4jxa71 waits for the 2nd "finished ok=" line, then grades both arms (if lost after a clear, rerun
  grade.sh RPOoff_L97n_a1_lr5e-6 DPOoff_L97n_lr5e-6_s100).
- W5 PROXY LADDER (t64-codesign draft e2c1429: experiments/t64_quality/w5_codesign_proxy_ladder_v1.json, 14 jobs = X0-X6 x
  {50M,200M}, train only; final JSON + SIM column still coming). Lead answered 16:5x: base OK (=L255 131k tok/step), Engram+MoE
  compose (Mac CPU smoke all 7 archs OK; params X0 112M .. X2 817M), slot = first chain after L256 + deploy (<=500 cap); asked for
  X0 seed 1997 at both budgets and slope-based advancement for X1/X2. MY TODO: after DPO evals (~18:45) run a 20-step X2 GPU
  smoke on cuda:1 (peak mem, tok/s; ~21/24 GB predicted) and send it; optionally run X0/X1 50M directly on cuda:1 until 20:15;
  then val_rescore_v1 rows for every proxy. Check `ssh wrx80 "type T:\z-scratch\t64q1\direct\DPO_off_L97n\launcher.log"` for "finished ok=". L97n ext x5 done
  (evals\direct_L97n_ifc12_c96_e1_on_L231_ifeval_ext_v1_seed*). GRADE per ledger 15:56 rule: pooled lite+ext x5 PS vs L97n
  (ifeval_bootstrap_ci_v1.py --pool-ext; arms = lite gens (L97n: evals\longq_L97n_*ifeval_lite_v1*; DPO: evals\direct_<arm>_ifeval_lite_v1_seed*)
  + ext gens), MC600 paired (mc600_paired_v1.py; DPO: evals\direct_<arm>_factual_likelihood_v1), EOS>=.98/median<=80 pooled 5 seeds.
  Copy files with SEQUENTIAL scp (parallel scp drops). Scratch grading helpers: scratchpad wave31/ (mc_pairs.py pattern).
  If neither lr wins -> on-policy mining 10K prompts x k=8 from L97n (dpo_onpolicy_mine_v1.py) on a free GPU.
- cuda:0 L256 (10B G1) ends ~20:15; 3090 L258 ends ~19:30 (direct evals: factual + ifeval lite x5 + val rescore, then grade vs L255
  and Q3-L258 (GLM -0.018, Luna -0.020 pre-registered)).
- ~20:15 chain exits -> deploy main on WRX80 (`cd /d T:\z-scratch\t64q1\repo && git pull`; check tokenizer.json CRLF drift:
  `git status`), next tick runs L256 evals; APPEND t64-codesign proxy specs (arrive ~19:30) in that first new chain.
- t64-data: dedup relaunched 16:05 (died silently once), ETA 19:30, G2 receipt ~21:30; G3b fetch ~17:00. If it dies silently again,
  ask it for a liveness check. Luna tooling reviewed OK (9603458, 8df586a, sampler report).
NEXT: (1) DPO grade ~18:15 -> ledger. (2) ~19:30 L258 evals+grade. (3) ~20:15 deploy + L256 evals + proxy rows. (4) wave/IF next step.

## HANDOFF 2026-10-19 15:58 PDT (live state; older blocks below are history)
DONE since 15:55: Co-design Lead LAUNCHED (t64-codesign, claude w1:pJ, Opus xhigh; owns capacity W1/W2/W4 + reviews + arch pick).
4 capacity Luna tabs closed. wave31 GRADED (ledger 15:53): teacher IF lever saturated (ifc12 = nothing on L231, worse on L255);
DPO base = L97n. Queue --tick chain hit MAX_CHAINED_JOBS=24 at 15:17 (cuda:1 idle): fixed in repo 7de33f2 (cap 500), deploys at
chain exit. RUNNING DIRECT on cuda:1: L97o evals (PID 13140, ~16:05) -> waiter PID 38932 -> DPO-off L97n x2 lrs + evals (ledger
15:56 grade rule; log T:\z-scratch\t64q1\direct\DPO_off_L97n\launcher.log; ~2-3 h).
UPDATE 16:10: L97o evals done (8/8); L257 NOT ADOPTED (ledger 16:10: IF +.025 vs L97m, knowledge equal, EOS .957 fails .98
guard); told t64-codesign. DPO launcher started 16:05 (SHAs ok); background wait on its 'finished' line.
UPDATE 16:09 (t64-codesign batch, ledger 16:08 4a8a3c8): (a) it sends W5 proxy-run specs (3-5 W1 candidates + controls,
50M/200M ladder) by ~19:30 -> APPEND them in the first new chain after L256 (deploy main first). (b) SIM: '615 ms' for L257 is a
pre-SOL5 table (+32.7% vs measured L255 439.8) -> L257 likely ~460-480 ms real; recalibrated table comes with its W1 v2. (c) MoE
L120/L130 (1B tokens, never scored) now scoring on cuda:1 next to DPO (direct\moe_L120_L130_score: fixed val seed1996 n1024 with
L255 ref + MC600 factual) -> DONE 16:35 (ledger e02fc3a: Engram >> MoE > dense at 1B; reasoning-slice anomaly open), sent. (d) DCLM-Edu card correction forwarded to t64-data.
NEXT: (2) DPO-off grade when launcher.log says finished (pooled lite+ext x5 vs L97n ext x5 + lite; tools
ifeval_bootstrap_ci_v1.py --pool-ext, mc600_paired_v1.py; copy files with sequential scp, parallel scp drops). (3) ~19:30 L258
direct evals on the 3090 + grade + Q3-L258; ~20:15 L256 ends -> chain exits -> deploy main on WRX80 (git pull in
T:\z-scratch\t64q1\repo), new tick runs L256 evals. (4) Q8 spot-check now belongs to t64-codesign (charter item 6).
(5) Data Lead got 2 speedups (Luna tooling now, 8 fetch streams); its ETAs: dedup ~19:00, root+locked-eval ~21:00.

## HANDOFF 2026-10-19 15:55 PDT (O-046 self-clear at ~255k; READ OWNER ASKS ABOVE + the capacity plan Q tracker FIRST; Opus high)
Live: plan docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md (Q1-Q12 tracker, W0-W7); memory
goal-tensor64-capacity-maximization-20261019. Ledger 15:5x has the W0/W3/W5 results + owner decisions.
NEXT, in order:
1. LAUNCH "T64 Co-design Lead: model research + N64 co-design" (owner: Opus xhigh). Write its charter
   docs/research_notes/2026-10-19_codesign_lead_charter_v1.md: owner's verbatim words (OWNER ASKS 14:5x + ~15:47 + selectors), scope
   (capacity plan W1/W2/W4 + Q1-Q8 rows: simulator fixes, streamed/MoE/SD/INT2/CPU-RSP primitives, Pareto, proxy-ladder specs it
   appends itself, 2 physical N64 validations with HIL lock + ask owner for reset/AUX, GLM Full + Sol 6.1 xhigh + ONE scoped Fable 5 run,
   then the architecture pick), inputs (W0 budget sheet, W3a/W3b cards, W5 audit, sim docs 10-14/10-15, SOL5), rules (bounded work to
   Codex Luna; T64 Lead keeps lane priority; ledger entries; own cursor + OWNER ASKS block; O-052). Launch via the z-agent-herdr skill
   (native Herdr Claude session, Opus, effort xhigh, --dangerously-skip-permissions like the other Leads), then tell z-agent Lead
   (SendMessage) about the new lead in one message (no reply needed).
2. wave31/31b: background wait by0cogoat may be gone after the clear; check queue status for L97m/n/o rows. Grade per ledger 14:46
   (pooled lite x5 PS/IS with prompt-bootstrap CIs, MC600 via experiments/t64_quality/mc600_paired_v1.py vs bases, EOS/median) ->
   L257 adoption decision -> DPO base (DPO-off 2 lrs on 40,651 pairs, T:\z-scratch\t64q1\dpo_ifc12_20261019) -> tell wrx80-lead
   cuda:1 free (owner: free GPUs to Qwen labeling; note Qwen is now off the data critical path).
3. Data P0 (W7): wrx80-lead was asked 15:5x for ~20 data threads (reply goes to the Data Lead, cc me); Data Lead got all four levers
   (SendMessage 15:5x) and owes an ETA table. Queue its candidate data-view proxy runs (50-200M tokens) on request.
   wrx80-lead GRANTED (16:00, told Data Lead): <=20 threads total for WRX80 data jobs, BelowNormal; <=55 GB RSS with >=32 GB free;
   HF fetch to F: only, <=8 streams, ~600 MB/s; never T:/E:. Idle CPU Qwen :19192 stops after the Data Lead confirms the pilot is done
   (frees 157 GB RAM + 8 threads).
4. Close Luna tabs for zd 20261019-152255-b72f/-b680/20261019-152256-057c/-7a70 (panes w2:p28..w2:p2B; `herdr --session codex tab list`).
5. ~19:30 L258 direct evals on the 3090 + grade vs L255/L257 (+ Q3 L258); ~20:15 L256 grade ("G1 as built"); ~21:00 chain exit ->
   deploy main on WRX80 (git pull in T:\z-scratch\t64q1\repo; dpo + ext fixture), append DPO-off + ext rows.
6. Q8: spot-check 3-4 primary sources in the W3a/W3b cards (open links) and note it in the plan tracker.

## HANDOFF 2026-10-19 14:00 PDT (O-046 self-clear at ~252k; read this first; Lead on OPUS HIGH, owner)
Read the 09:20 block below + its UPDATEs only for detail; this block is the live state. Ledger entries 09:25-13:58 hold all grades.
Messaging: herdr prompts are REJECTED while a pane is blocked; then use SendMessage (names from ListAgents, e.g. "Tensor64 data lead
[105725]", "GLM-Mac Lead: Colibri GLM-5.3 Metal tuning [f60251]", "z-agent Lead: Herdr, Moshi, agents, usage"). For Luna work use
`zd send --new codex --session codex --model gpt-6-luna --effort xhigh --from t64-lead --task FILE`, then ONE background
`zd wait ID --timeout 14400`; if it returns input_required (Codex selector), read the pane, ask the owner, and answer with
`herdr --session codex pane send-keys <pane> shift+left` / `down` / `enter` (owner's choice only).
STATE 14:00 (machine clock):
- WRX80: cuda:0 L256 (10B G1) ETA ~20:15; cuda:1 L257 (FFN 2048) ETA ~14:25, then queue runs its _factual/_ifeval; 3090 L258
  (6 loops, owner kept it) started 09:23, ETA ~19:30, evals DIRECT afterwards. Grade L257/L258 vs L255 3.0917 (adopt if > 0.018
  better) AND grade the pre-registered Q3s (ledger 13:30: GLM L257 -0.045 [-0.09,-0.01], L258 -0.018; Luna L257 -0.008, L258 -0.020).
- OWNER: free GPUs go to Qwen3.8-Flash-Next labeling (WRX80 Lead has a GPU server profile ready). When L257's evals finish, unless
  wave31/DPO needs cuda:1 right then, `--set-lanes ["0"]` and tell wrx80-lead to start Qwen on cuda:1. IF arms outrank labeling.
- luna-ifc12 (codex w2:p1D) released 13:30 with the resp_v fix; uncommitted in the tree: 2026-10-19_sft_ifc12_dataset_receipt_v1.md +
  queue_long_v2_append_wave31_ifc12_on_L255.json (it is still working; it reports by herdr to w1:p5 or read its pane). On receipt:
  review, make sure wave31 has L97m (L255) AND L97n (L231), validate, append (no `fixture` key while the old chain runs), close tab.
- DPO path LANDED (ledger 13:58): next = follow-ups (a)-(d) there, then append DPO-off (14,320 teacher pairs, 2 lrs) on the best
  wave31 checkpoint, mine on-policy pairs on a GPU (10K prompts x k=8), DPO-on matched; grade lite+ext x5 with guards. Close tab w2:p1V.
- Data: G2 copy NVM -> WRX80 F: (done; no tape/GLM wait applies, O-054). t64-data runs
  dedup on WRX80 (in-house MinHash, G1 params + exact-hash pass + keep rule + FP check), then root/locked-eval/receipt; Qwen CPU
  label pilot on WRX80. It messages me at copy-verified and dedup-done.
- GLM-Mac: nothing queued from T64; it asks at launch. Candidates: research topics 2 (IF in WSD decay) / 5 (cross-tokenizer KD).
- Done today: checkout cleanup (allowlist z-agent 9a32fe4, tmp-t64 quarantined), n64-toolchain moved to NVM (symlink).
NEXT: (1) luna-ifc12 receipt -> wave31. (2) ~14:30 L257 grade + Q3 grading + cuda:1 to Qwen. (3) DPO follow-ups + DPO-off arms.
(4) ~19:30 L258, ~20:15 L256 grades.

UPDATE 13:59 (machine clock; the 14:00 stamp above ran ahead): (1) DONE luna-ifc12 -> wave31: Lead copied the corpus to WRX80
(7/7 SHA), APPENDED wave31 (16 rows, L97m on L255 + L97n on L231); runs on lane 1 after L257's evals. Tabs w2:t1D/w2:t1V closed.
wrx80-lead told: cuda:1 goes to Qwen only AFTER wave31 evals (I message it then). (3) DPO: reference.eval() done; new pair set
ifc1+ifc2 restricted to SFT train ids = 40,651 pairs sha 7598b5bf.., at T:\z-scratch\t64q1\dpo_ifc12_20261019\
teacher_pairs_ifc12_train.jsonl. DPO-off arms (lr 5e-6 + 5e-5, base = best wave31 arm) need the queue `dpo` code deployed (git pull
in T:\z-scratch\t64q1\repo, now at 2867c78) = only after the running chain exits (~21:00). Ledger 13:59; pushed 95739df.
NEXT: (2) L257 grade + Q3s when its evals finish; (2b) wave31 grade (gate lite PS>=.15, pooled ranking) -> pick DPO base -> cuda:1 to
Qwen; (3) ~19:30 L258 direct evals on 3090, ~20:15 L256; (4) ~21:00 chain exits: deploy main on WRX80 (dpo + ext fixture), append
DPO-off x2 + ext rows; on-policy mining on a free GPU from the DPO base.
UPDATE 14:10: t64-data: G2 copy VERIFIED on WRX80 F:\Tensor64\g2\in (284/284, ~238 GB); now building the dedup (exact-hash +
MinHash, keep rule, cluster manifest) + 1% pilot; G3a fetch/screen and Qwen CPU label pilot running. Next from it: dedup-done.
UPDATE 14:45: L257 fixed-val 3.0240 vs L255 3.0917 (-0.068, gate passed; L255 recheck exact; ledger 48aa19f); adoption waits for its
factual/ifeval rows (background wait b1hhchh6a). Q3-L257: GLM inside interval, Luna far off. APPENDED wave31b = L97o ifc12 SFT on L257
(24a57c0), runs after wave31 on lane 1. G1 MinHash bug verified (ledger 14:15): L256 graded "G1 as built"; full G2 dedup (v2 + Jaccard
verify, G1 first) running on WRX80 ~3 h from 14:37; I asked for the unflagged-pair Jaccard histogram in its receipt.
UPDATE 14:50: L257 base grade = CONDITIONAL (ledger 14:46): MC600 acc_norm paired -0.030 [-0.060,+0.002], chat free-form NLL worse.
Pre-registered rule: adopt iff L97o vs L97m passes (pooled lite PS not worse, post-SFT MC600 CI not all below 0, EOS/median guards).
Tool: experiments/t64_quality/mc600_paired_v1.py. Background wait by0cogoat = all L97m/n/o rows; then grade wave31/31b (pooled lite x5
PS/IS with prompt-bootstrap CIs, MC600 paired vs bases), pick the DPO base, then tell wrx80-lead cuda:1 is free for Qwen.
UPDATE 15:25: OWNER P0 capacity ask (OWNER ASKS block) -> plan 2026-10-19_capacity_maximization_plan_v1.md (Q1-Q10 tracker; READ
IT FIRST). Dispatched 4 Luna via zd (867dd69 tasks): W0 budget sheet 20261019-152255-b72f (w2:p28), W3a arch prior art -b680 (w2:p29),
W3b data prior art 20261019-152256-057c (w2:p2A), W5 compute audit -7a70 (w2:p2B). ONE background wait bbg4boe5z (exits 3 on
input_required: read the pane). On results: review each, update Q tracker, then W1 Pareto draft + W2 sim coverage, then W4 brief.
W6 gate: no new big training spend on the current arch before the W1/W4 decision (owner selector asked 15:25).
## HANDOFF 2026-10-19 09:20 PDT (O-046 self-clear at ~250k; read this first; Lead on OPUS HIGH, owner)
Owner priority unchanged (Tensor64 = AI-job bid; rigor first). Messaging/recipes as in the 03:35 block below. Luna task files must
state: tests `/opt/anaconda3/bin/python3 -m pytest -q` from repo root (no -I); IF/instruct pipeline uses the instruct venv
`/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/.venv/bin/python3` (lingua); "the receipt prompt to w1:p5 is
authorized; always send it on completion or any stop" (luna-ifc12 skipped it once, 3.5 h lost). WRX80 ssh default shell is cmd
(`cd /d X && ...`); never pass JSON through PowerShell; use a .py launcher with subprocess list.
STATE 09:20 (all in ledger 04:25 / 04:40 / 08:35 / 09:15):
- cuda:0 L256 (10B G1 WSD, wave30) step ~19k/76,294, 180k tok/s, ETA ~20:15 PDT. Then queue runs its _factual, _factual_s20600,
  _ifeval rows. Grade per run spec: val_rescore_v1 on final + ckpts 20,600 / 68,665 (+ G1 val NLL separately), gate > 0.018 vs L255
  3.0917, MC600 not worse beyond CI. Then SFT transfer (L97k recipe) on L256 graded lite x5 (+ ext x5).
- cuda:1 L257 (L255 + FFN 2048, wave32 2867c78) since ~09:05, 146k tok/s, ETA ~14:25 PDT; queue then runs _factual, _ifeval.
- 3090: L258 (L255 + 6 loops) via direct launcher `T:\z-scratch\t64q1\direct\L258_...loops6\launcher.py` (repo copy
  experiments/t64_quality/direct_runs/L258_loops6_launcher.py, 317409b). ASKED WRX80 Lead 09:15 to start it detached + reply with
  PID/start time; if no reply, check launcher.log / runs\longq_L258_..._20261013. ~10 h est. Its evals (factual, ifeval lite) must
  be run DIRECTLY (not queue; job unknown to queue) on the 3090 after training, like luna-ifxrun did.
- luna-ifc12 (herdr codex pane w2:p1D) re-prompted 08:40 with the instruct venv; doing: reproduce ifc1 verify (16,958), verify
  ifc2, build compiled_ifc12_c96, copy to WRX80, write wave31 spec (L97m ifc12 e1 on L255 + 5 lite seeds). On receipt: review,
  ADD L97n = same on L231 (2x2 base test, ledger 08:35), validate, append (no `fixture` key: running chain predates ff807cc), close tab.
  SFT arms need a free queue lane (cuda:1 after L257 ~14:25) - fine.
- Queue code: eval_variant `fixture: "ext"` exists (ff807cc) but the running chain holds older code: no ext rows until the chain
  restarts (after both lanes drain). Ext evals meanwhile: direct on the 3090 (busy with L258) or wait.
- GLM Full r3 stays on f7b690a (owner); grade its output (~20:30) and Sol's with the 11.4M-unique-dense correction.
- IF status: gate on lite-120 (PS>=.15, IS>=.24), none passes (best PS .092 L97k); ranking on lite+ext pooled 317: L97j .170 best.
  If ifc12 arms < .12 lite pooled PS -> checkpoint-mining DPO (dpo_pairs.jsonl from verify.py exist for ifc1).
NEXT: (1) luna-ifc12 receipt -> wave31 (+L97n) append. (2) ~14:25 grade L257 when its evals finish. (3) L258 start confirmation.
(4) ~20:15+ grade L256. (5) GLM/Sol review grading.
UPDATE 09:15 (machine clock; earlier block times ran ~10 min ahead): (a) luna-ifc12 had stopped ~08:27 on ifc2 verify KeyError
'system' (verify.py needs teacher_requests format; ifc1 used ifc1_artemis_v1/req_sel.jsonl = teacher_requests rows for ifc1 ids).
I checked ifc2: 40,000/40,000 ids in teacher_requests.jsonl, user text identical, 0 overlap with ifc1. Re-prompted w2:p1D: build
ifc2_artemis_v1/req_sel.jsonl the same way, verify, continue; receipt authorized. (b) GLM Full r3 GRADED (ledger fb6d539): confirmation
only, nothing adopted; Sol review re-checked with 11.4M, stands. Told glm-mac-lead next Mac model = Qwen3.8-Next labeling (t64-data),
owner order. (c) L258 NOT started: WRX80 Lead's auto-mode blocked the launch on a peer's word; it is asking the OWNER in its own
selector (3090 idle). Do not bypass; check `herdr --machine WRX80 agent read wrx80-lead` / launcher.log later.
NEXT: (1) luna-ifc12 receipt -> wave31 (+L97n). (2) ~14:25 L257. (3) L258 once owner answers WRX80 Lead. (4) ~20:15 L256.
UPDATE 09:35: owner KEEPS L258 (selector); WRX80 Lead still needs the owner's answer in its own selector. GLM Full next run =
brief be3e1df (request json beside it); sent to GLM-Mac Lead via SendMessage (herdr rejects prompts while a pane is blocked); it
launches only on the owner's go (Full alongside tape). Grade its answer when the paths arrive; Q3 = pre-registration for L257/L258.
UPDATE 09:40: L258 STARTED 09:23:25 PDT on the 3090 (WRX80 Lead; owner confirmed; launcher PID 35984; log shows 112.1M params
incl. 100.7M Engram = 11.4M dense, as intended). ~10 h -> ~19:30 PDT; then run its factual + ifeval lite evals DIRECTLY on the 3090.
UPDATE 09:45: GLM Full (be3e1df) launching ~09:30-09:45 alongside the tape write (owner go). No luna-g1 process exists (told
glm-mac-lead). HOLD all T64 Mac compute until glm-mac-lead sends 'Full loaded'. luna-ifc12 stopped again: ifc2 verify gave 40,000
empty_response because ifc1 used ifc1_artemis_v1/resp_v.jsonl = {id, response: text} (same order, all rows; I verified 20,000/20,000)
and ifc2 has only raw response.jsonl ('text' field). AFTER 'Full loaded': prompt w2:p1D to build ifc2_artemis_v1/resp_v.jsonl the
same way, rerun verify with req_sel + resp_v, expect a funnel like ifc1 (~85% pass), then continue. Luna again skipped the receipt
(waits on an owner selector despite explicit authorization): read its pane instead of waiting for a receipt.
UPDATE 10:05: G2 corpus build MOVED to WRX80 (owner; ledger dded265): t64-data copies NVM -> F: now (owner 10:00: NVM is never a
blocker; copies always run), then dedup/root/locked-eval on WRX80 CPU. Qwen3.8-Flash-Next label pilot CPU-only on WRX80 now (owner).
OWNER 10:05: when a GPU frees, give it to Qwen labeling. ACTION: when L257's queued evals finish (~14:30-15:00), unless wave31 is ready
and needs it now, `--set-lanes ["0"]` and tell wrx80-lead to start the GPU llama-server on cuda:1 (profile pre-planned); same for the
3090 after L258's direct evals and cuda:0 after L256's evals. IF arms still outrank labeling; return GPUs to the queue when wave31 is ready.
UPDATE 12:10: checkout cleanup (z-agent Lead ask; owner selectors): n64-research, t64-ml-research (both at NVM root) and
Tensor64-Private/catalog stay LOCAL, no origin, allowlisted (z-agent 9a32fe4, review 2027-01-19). /Volumes/NVM/tmp-t64 (Oct 2 native_*
logs, 17 files) quarantined to /Volumes/NVM/AI Agent Runtime/recovery/tmp-t64-20261019 (owner deletes after review).
n64-toolchain now lives at /Volumes/NVM/AI Agent Runtime/tools/n64-toolchain (symlink at ~/.local/share/n64-toolchain; O-050).
UPDATE 13:20: owner picked 2 research topics (z-agent Lead, Codex Luna; z-agent research-shadow dir
/Volumes/NVM/AI Agent Runtime/state/z-agent/research-shadow/): (1) t64-if-lever-20261019/luna.md = blind shadow of GLM Full on brief
be3e1df. When GLM's answer lands: MERGE both, grade each per question in the ledger (points only one found, wrong claims, which I act
on); z-agent Lead copies the grade to its model-fit ledger. Grade both Q3s vs L257/L258 later. (2) t64-dedup-20261019/luna.md =
dedup research card (primary only): on arrival review and forward to t64-data before its WRX80 dedup starts (~12:30-13:00 copy).
UPDATE 13:32 (machine clock; my 13:40/13:55 ledger stamps fixed to 13:25/13:30): BOTH research items DONE. Dedup card graded +
decisions sent to t64-data (keep in-house MinHash with G1 params, add exact-hash pass, deterministic keep rule, FP check on the pilot;
suffix-array deferred). IF-lever MERGED + graded (ledger 13:30): DPO path adopted, runs after wave31 whatever its result.
luna-ifc12 released 13:30 (GLM Full unloaded 13:07; resp_v fix; add L97n). NEW luna-dpo via zd: task 1f683c1, zd task_id
20261019-133134-f3ad (pane w2:p1V); result = `zd wait 20261019-133134-f3ad` (no herdr receipt). On result: review diff/tests,
read the pass@k table, deploy the queue `dpo` kind only while no chain is mid-run, then schedule on-policy mining on a free GPU
(L257's cuda:1 is promised to Qwen labeling: split the time, or mine on the 3090 after L258) and append the matched DPO-off/DPO-on arms.

## HANDOFF 2026-10-19 03:35 PDT (O-046 self-clear at 253k; read this first; Lead on OPUS HIGH, owner)
Owner (via z-agent Lead): Tensor64 = owner's primary bid for an AI job (ex-Google Director of ML Performance): top lane, rigor and
evidence first. Delegate bounded work to Codex gpt-6-luna (herdr codex tab, recipe below); agy Opus 5.5 high for T64 only when it
clearly helps (tell z-agent Lead first). Batch peer messages, end with "no reply needed", no acks, one background wait per batch.
Messaging: WRX80 Lead = `herdr --machine WRX80 agent prompt wrx80-lead` (my bridge SendMessages do not reach it); z-voice =
`herdr --session z-voice agent prompt w1:p8`; Mac peers = `herdr agent prompt <name>` (t64-data, mac-host-lead, glm-mac-lead,
z-agent-lead; if blocked use SendMessage).
STATE 03:35: both 4090s IDLE (nothing queued). 3090 = ifc2 (WRX80 Lead runs it on Artemis :19191, wrapper
T:\z-scratch\ifc2_resume_19191.ps1; ~05:00 receipt from WRX80 Lead; do NOT launch a runner). Mac: GLM Full r3 running (~18 h from
02:32) on the senior strategy review. luna-g1 DONE and closed (receipt 40c861a; SHA list verified 10/10 by me; 24 locked-eval docs).
DONE TONIGHT (ledger): wave27/28/29 graded (teacher IF lift real but small: best PS .092 pooled vs .053; gate .15 not met; 5-seed
IFEval reseed is now the default for IF arms; queue eval_variant seed 45b4591). PARAM CORRECTION: 11.4M unique dense + 67.1M/100.7M
Engram table (the old "25M" counted looped blocks); brief fixed 068f2eb.
UPDATE 03:45: action 1 DONE: task 66cca3f, luna-10b RUNNING (herdr session codex, tab w2:t1B pane w2:p1B; replies to w1:p5 with
receipt doc 2026-10-19_10b_integration_receipt_v1.md). WRX80 Lead told (drive+GPU go straight to luna-10b). On receipt: review diff
(trainer/adapter/queue + tests), check Part B shares + smoke tok/s, then write+append the L256 wave JSON, close the tab.
UPDATE 03:55: 5a launched: luna-ifx (codex tab, pane w2:p1C; task 31c2473: IFEval-ext ~180-218 held-out prompts + prompt-bootstrap
CI grader, retro-grades wave27-29; Mac-only, no queue edits). On receipt: review; queue key 'fixture' for eval_variant AFTER luna-10b
lands, then add ext rows to future IF arms. 5b DONE 630ee35 (live docs fixed; dated notes left as records). GLM-Mac Lead pane is
'blocked' (permission prompt?) - don't prompt it; grade r3 output whenever it arrives (brief 068f2eb correction applies).
UPDATE 04:25: luna-ifx DONE (077bf7a, fd9211f; ledger 04:25): ext=197, CIs show teacher lift real (+4 pp) but .15 out of reach.
Close its tab. TODO after luna-10b lands: queue `fixture` key for eval_variant ifeval_lite (ext fixture) + rows for future IF arms.
luna-10b: redirected 04:15 to pytest without -I (51 pass, 1 fail in its new test_general_superset_view_v1; fixing).
UPDATE 04:40: luna-10b receipt 89d63af: A 52/52 (test fix d3a9668), B shares from deterministic L255 replay: simplewiki 0.016790,
facts 0.044754, general 0.938456 (2.20 epochs; caps don't bind), C copied to E:\Tensor64\corpus-cache\g1\ (10/10 + 6/6 verified).
D failed on PowerShell JSON quoting -> told to launch via a .py launcher (subprocess list). Diff 1424d83 REVIEWED OK except: make the
G1 locked-eval exclusion source explicit (empty V2 banned set for general only with --general-root + fixture-sha check) - sent.
Pre-existing unrelated: test_train_moe32_english_facts_qat_cuda_v1 pins an old t64cs_hybrid.py hash (2 fails).
UPDATE 04:40: L256 RUNNING on WRX80 cuda:0 since ~04:33 (wave30 2643327; ledger 04:40), ETA ~20:15 PDT; cuda:1 FREE.
luna-10b done + tab closed (smoke 22c3881 +0.9% tok/s). WRX80 Lead told. Then: val_rescore_v1 on final/20600/68665 + G1 val NLL,
factual rows are queued; SFT transfer (L97k recipe) on L256 after it finishes, graded on lite+ext x5 (needs queue `fixture` key:
write that small change next, Sonnet/Luna, tests, deploy while no eval is mid-run).
UPDATE 04:55: queue eval_variant `fixture: "ext"` DONE ff807cc (33 tests), on WRX80 disk. RULE: do NOT append ext rows while the
current chain runs (it holds pre-ff807cc code in memory and would run them as lite-120 or choke); first ext rows go in after L256's
chain exits (~21:00). Interim IF arms: lite x5 via the queue; ext x5 via a direct launcher on the free 4090 if needed.
UPDATE 05:05: ifc2 RECEIPT (WRX80 Lead, done 04:35): 40,000/40,000 ok, response.jsonl sha 1f884d98..; 3090 free -> T64.
RUNNING (task commit 2d02247): luna-ifc12 (pane w2:p1D; Mac only: reproduce ifc1 verify 16,958, verify ifc2, build compiled_ifc12_c96,
copy to WRX80, write wave31 spec L97m e1 on L255 + 5 lite seeds, NOT appended) and luna-ifxrun (pane w2:p1E; 3090 only, direct
launcher: ext x5 for L97g/i/j/k/l + bases L231/L255, lite reseeds for bases, then lite+ext CIs). On luna-ifc12 receipt: review,
append wave31 (old-chain-safe: no fixture key) -> L97m on cuda:1; then ext x5 for L97m on the 3090. Grade per ledger 04:25 rules.
UPDATE 08:35: luna-ifxrun DONE (eae2d48; ledger 08:35): ext is easier (1.10 instr/prompt) -> gate stays on lite; pooled 317 for
ranking; best IF arm L97j (ifc1 e2 on L231) .170 pooled; L231-based arms transfer better than L255-based. wave31 must add L97n =
ifc12 e1 on L231 (2x2 with L97i/L97k) when luna-ifc12 reports. Tab closed.
UPDATE 08:45: L256 step 18,850/76,294 (2.47B tok), train loss 3.05, 180k tok/s, ETA ~20:15 PDT. luna-ifc12 had STOPPED 04:40
(anaconda lacks lingua) and skipped its receipt (read paid-inference rule as forbidding a wake): re-prompted 08:40 with the instruct
venv .../t64-instruct-english-20261015/.venv/bin/python3 + explicit receipt authorization. Future task files: say the receipt is authorized.
UPDATE 08:50: GLM-Mac Lead: re-pin DECLINED (owner kept GLM Full r3 on f7b690a; reload needs memory). Grade its output (and Sol's)
with the 11.4M-unique-dense correction (ledger 03:10) when it arrives (~20:30 PDT).
NEXT ACTIONS, in order:
1. (DONE 03:45, see UPDATE) Write Luna task `docs/research_notes/2026-10-19_luna_task_10b_integration_v1.md` for the 10B run (spec
   `2026-10-19_10b_wsd_run_spec_v1.md`, read it): (a) train_t64cs.py + queue spec keys to pass family root + train/val view indices to
   document_masked_sampler_v2 (supports shared superset + pretrain_only + view_indices; trainer CLI does NOT pass them yet), with
   tests; (b) compute knowledge-family shares (exposure = L255's absolute facts/simplewiki tokens); (c) copy G1 root + views to WRX80
   (drive: ask WRX80 Lead; E:/T: preferred), verify with SHA lists; (d) 200-step GPU smoke on one idle 4090 vs old-format tok/s
   (within 5%), then STOP and report; the Lead reviews the diff and appends the L256 job (76,294 steps, kept ckpts 20,600 + 68,665).
   Launch it in a herdr codex tab (recipe below). Tell WRX80 Lead about the copy and the smoke GPU use in one message.
2. (done 03:35) G1 VAL view in the spec (99.9M tokens, 88,087 docs, index sha 7cd311ad...); include it in the Luna task.
3. ~05:00 ifc2 receipt (WRX80 Lead) -> Luna task: ifc2 verify (IF checkers) + ifc1+ifc2 combined corpus (same builder as ifc1
   0a9927d) -> 1-epoch arm on L255 WITH 4 ifeval reseed rows (seeds 1997-2000) -> grade on the 5-seed pool vs .15; if < .12, switch the
   IF lever to checkpoint-mining DPO (10-17 note).
4. GLM-Mac Lead: asked at 03:10 to re-pin GLM Full r3 to brief 068f2eb (param fix); no answer yet. If it can't, grade its f7b690a
   output with the correction. Sol review (`2026-10-18_senior_strategy_review_sol_v1.md`) used "25M": re-check its tiny-model
   comparisons when grading both.
5. Rigor backlog: (a) IF eval with prompt-level variance (IFEval-541 minus the lite-120, if decontam allows, with checker coverage)
   -> Luna task; (b) sweep docs for "25M".

## HANDOFF 2026-10-18 21:00 PDT (O-046 self-clear; read this first)
State: T64 queue running L97i (cuda:0) + L97j (cuda:1), admitted 20:39 (teacher IF SFT arms on L231, wave27); queue empty
after their evals (~21:45). Queue fix dd1ba62 deployed (chain merges later appends). 3090 = ifc2 (40K, ETA 04:00-04:30).
Scorecard graded 20:55 (ledger): 1.5x rows confirmed (3 seeds), WSD -0.022 at 2.8B, L255 = best base (3.0917).
UPDATE 21:00: L97i/L97j GRADED (ledger): both fail prompt-strict (.075/.108 vs .15); wave28 spec
experiments/t64_quality/queue_long_v2_append_wave28_ifc1_on_L255.json (L97k e1, L97l e2 on L255) committed; APPENDED 21:35 (GLM pilot done 21:30, GPU 1 free; GLM now copying E:->F:, disk only). ifc2 ETA ~02:30.
UPDATE 21:55: wave28 GRADED (ledger): L97k PS .108 / MC .312, L97l PS .042; all four ifc1 arms fail and are inside IFEval-lite-120 noise.
UPDATE 22:15: wave29 APPENDED (20 IFEval reseed evals, seeds 1997-2000 x L97g/i/j/k/l; queue seed support 45b4591 deployed).
G1 blocked: Data Lead SIGSTOPped through physical15 (~00:45).
GLM DONE 22:37: both 4090s free. F: reads ~30% slower than E: (Defender real-time scan not excluded on F:\; owner asked by WRX80
Lead). 23:29 UPDATE: the Defender exclusion did NOT help (E: 5.6 vs F: 2.0 GB/s; F: = 2x 990 EVO Plus QLC DRAM-less;
maybe SLC folding after the 637 GB write). Training impact is small: 187k tok/s x 2 B is ~0.4 MB/s of token reads per 4090 (a few
hundred random 2 KB reads/s), far below F: limits. Still check the first F:-backed run's tok/s against the E: baseline.
OWNER 22:40 approved relaunching this session with --dangerously-skip-permissions (z-agent Lead request); replied READY.
UPDATE: back on Opus high (owner 2026-10-19). Earlier 02:25 10-19: relaunched this pane on Sonnet high (owner via z-agent Lead ~03:10 note: quota; Opus only when the owner asks;
delegate bounded work to Codex gpt-6-luna high/xhigh as much as possible). No background tasks. Repo gate fixed 02:2x (archive
branches -> tags; check_upstream_main_only.sh exits 0). GLM Full on the Mac NOT yet launched (waits for the Mac Host Lead's memory OK).
ROUTING (soft, softened ~03:15: owner has a Claude Full Reset credit, Max refills in ~1-2 days, so use the best-fit tool, Claude is fine; was: Max 31% weekly): bounded work -> Codex gpt-6-luna high/xhigh first, else agy
(herdr --session agy agent prompt agy-flash|agy-sonnet; task file with exact paths, never-touch list, result file; Flash = log triage,
doc condensing, research scans; agy Opus only after asking z-agent Lead). Batch peer messages, no acks, no non-urgent wakeups.
Plan: z-agent docs/plans/AGY_BUDGET_PLAN_20261019.md.
OWNER 2026-10-19 (via z-agent Lead): Tensor64 = owner's primary bid for an AI job (ex-Google Director of ML Performance); top lane,
rigor and evidence first; Lead on Opus high; agy Opus 5.5 high allowed for T64 when it clearly helps (tell z-agent Lead first).
03:10 PARAM CORRECTION (ledger): 11.4M unique dense + 67.1M/100.7M Engram table; '25M' counted looped blocks. Brief fixed 068f2eb;
asked GLM-Mac Lead to re-pin GLM Full r3 to 068f2eb. Sol review (…_sol_v1.md) used 25M: re-check its comparisons when grading.
RIGOR BACKLOG: (a) IF eval with prompt-level variance: 120 prompts reseeded understates the CI. Build a larger held-out IF set (IFEval-541
minus the 120 lite prompts, if the template-masked decontam allows it, with checker coverage) -> Luna task; (b) sweep docs for '25M'.
Next actions, in order:
1. (done 22:30) wave29 graded (ledger): teacher IF lift real but small (best PS .09 pooled vs .053 L97g); all arms ~.06 below gate.
   Rule: every new IF arm spec includes 4 ifeval reseed rows (eval_variant seed 1997-2000); grade on the 5-seed pool.
2. ~02:30 ifc2 receipt (WRX80 Lead) -> write Luna task file (ifc2 verify + ifc1+ifc2 combined corpus, same as ifc1 0a9927d; then 1-epoch arm on L255) -> launch in
   Herdr codex tab per the recipe below.
2a. ifc2 RESUMED 02:02 by WRX80 Lead (owner evicted z-voice early): Artemis :19191 (4 slots, NOT persistent), wrapper
   T:\z-scratch\ifc2_resume_19191.ps1; 10,664 left, ETA ~05:00; the WRX80 Lead runs it and sends receipt.json. Do NOT launch a runner.
   GLM E:/F: retest granted ~12 min on GPU 1 (any time); keep T64 off GPU 1 until its done note. Mac->WRX80: herdr --machine WRX80
   agent prompt wrx80-lead (bridge SendMessage to it does not arrive).
   (history) 2a. ifc2 PAUSED 00:11 (owner via claude-z-voice herdr session z-voice w1:p8: 3090 for z-voice persona tests until 02:00). Stopped only
   runner PID 35488 (29,336/40,000 saved, resumable); llama-server 25836 Artemis :19190 untouched (z-voice uses it). WRX80 Lead asked
   to relaunch the same runner cmd at 02:00 (--max-slots 3 --reasoning off --no-gate); WRX80 Lead ARMED relaunch 02:00 (T:\z-scratch\ifc2_run.ps1, detached); I check at 02:05. ifc2 ETA ~05:00 (63/min).
3. luna-g1 STOPPED at step 3 (03:2x): root built (4,001,395 docs, 4.59B tok < 5B target; Data Lead ruling asked). Locked eval hit RSS 7.4 GB at 67% (memmap); Data Lead has an uncommitted fromfile fix (reviewed OK); fix committed; Data Lead is running step 3 ITSELF (~8 min). On its "locked eval done", resume luna at STEP 4 (zhash) + step 5; never rerun step 3. Earlier: RESUMED 02:35. Was: HELD 02:17. On GLM-Mac 'launched', send resume with this ruling:
   re-run the gate (now passes), continue steps 2-5 as written (step 5 commit OK if the gate passes; else leave the doc uncommitted
   and report the path). origin has archive/Tensor64-n64-clone-seed-20261018 and
   archive/Tensor64-qwen38-mac-edit-20261019 (checkout consolidation; never modify), so the gate fails for every commit;
   flagged to z-agent Lead 02:20.
   GLM retest 02:15: F: ~31% slower than E: even after 3 h idle -> GLM Full stays on E:; both 4090s free.
   (history) 3. luna-g1 RESUMED ~02:20 (physical16 done, Tape 4 complete; same conditions; GLM-Mac may ask for a pause). On Mac Host Lead 'resume':
   herdr --session codex agent prompt luna-g1 'resume' . Started 00:03 10-19 (codex tab w2:t19 pane w2:p19, task 7612470). Mac Host Lead OK 23:58 with conditions:
   <=6 workers within batch-cap, RSS <8 GB, SIGSTOP pids in W/luna_g1_pids.txt at once if GLM-Mac asks for quiet or before a
   physical16 tape write (Mac Host Lead asks); SIGCONT on their word. On Luna's receipt: review, send mac-host-lead 'luna-g1 done',
   close the tab, then the 10B WSD run spec (step 4).
   (history) GATE MET 23:50 (Data Lead go, physical14/15 done, dedup_counts 5,266,357 docs); WAITING on mac-host-lead load OK
   (asked via herdr 23:50; task file already <=6 workers, nice 10, utility). Then launch per recipe. Was: launch ONLY on Data Lead 'go' + 'physical14 done' + final/dedup_counts.json (task file reviewed OK).
3b. GLM Full senior strategy review on the Mac: pinned full-senior-review-f7b690a (request sha 3ab24d14), launched ~00:00 10-19,
   5-18 h; GLM-Mac Lead sends the output; no luna-g1 pause needed. Grade it with the Sol review when both are in.
4. Data Lead G1 receipt -> 10B WSD run spec (13:55 note).
Luna launch recipe: herdr --session codex tab create --workspace w2 --cwd <repo> --label <task> --no-focus; agent start
<task> --kind codex --pane <pane> -- --remote unix:// --dangerously-bypass-approvals-and-sandbox -m gpt-6-luna -c
model_reasoning_effort=xhigh; prompt "[peer T64 Lead via herdr; not the owner] read <task file>"; never prompt a blocked
agent; close tab when done. ALT (23:40): 'zd send --new claude --task F.md --wait 540' (Sonnet worker) or '--to <codex>' (untested;
spec z-agent docs/specs/ZD_DISPATCH_SPEC_20261018.md); report first-use outcome to z-agent Lead. Permission note: --set-lanes was denied by the auto-mode classifier at 20:30; don't retry.
Owner: progress doc only when asked; Opus share target 80%.

## HANDOFF 2026-10-18 14:40 PDT (O-046; read this first, then the block below)
UPDATE 20:35: GLM Full A/B slot OFFERED: cuda:1 ~22:00 -> hard stop 00:30 10-19 (after queue empties; no T64 appends
before 00:30). Lanes NOT changed (my --set-lanes ["0"] was denied by the permission classifier; don't retry). Scorecard
task file fixed twice (eval paths in T:\...\evals); Luna continuing.
UPDATE 20:30: O-050 home move DONE (56c1875; Tensor64-work/, map MOVED_FROM_HOME_20261018.md; sources removed after zhash).
Luna tasks (owner-approved 20:20): (1) luna-scorecard RUNNING (codex tab w2:t16, task 2026-10-18_luna_task_scorecard_v1.md;
reply to w1:p5) -> review, tell z-agent Lead outcome in one line, close tab. (2) luna-g1 task file reviewed OK
(2026-10-18_luna_task_g1_shards_v1.md); LAUNCH ONLY when final/dedup_counts.json exists AND Data Lead says go AND
'physical14 done'. (3) ifc2 verify + corpus: write task file after the ifc2 receipt (~04:00).
UPDATE 19:50: cuda:0 IDLE ~16:00-20:20 (queue bug: the 15:48 chain never merges jobs appended later; wave27 appended
16:02 sits in the sidecar). L255 ~step 18,800/21,360, ends ~20:17; chain puts L255 evals on both lanes, exits ~20:45; next
5-min tick admits L97i/L97j. Told WRX80 Lead (owner asked via it). Sonnet worker fixing: chain merges sidecar each refresh
(+test) DONE dd1ba62 (reviewed, 33 tests pass), deployed to WRX80 19:55 (running chain keeps old code; next chain
uses the fix). NEXT: ~20:50 confirm L97i admitted on a lane.
UPDATE 16:20: wave27 APPENDED (L97i e1 24 steps, L97j e2 47 steps on L231; corpus data_sft_english_screened_ifc1_c96, manifest
63e365f0 verified on WRX80; receipt 2026-10-18_sft_ifc1_dataset_receipt_v1.md, 0a9927d): 16,017 constraint + 4,004 general rows,
3.06M train tokens, answer median 53 / p90 80. L254 evals done; lane 0 now L252 s2028 -> L253 -> L97i/L97j. NEXT: when L255
finishes, val_rescore_v1 L254 vs L255; grade L97i/j vs gate; ifc2 receipt ~04:00.
UPDATE 16:05: copy done 15:36; pause cleared 15:46; chain admitted 15:48: L255 train cuda:1, L254 evals cuda:0 (then L255
evals, wave25 s2028). ifc1 graded: 16,958/20,000 pass IF checkers (verified/ in Tensor64-Private/working/if-constraints-v1/
ifc1_artemis_v1, SHA256SUMS). Sonnet worker building SFT corpus data_sft_english_screened_ifc1_c96 + wave27 append (L97i e1,
L97j e2 on L231; NOT appended yet; Lead reviews diff, then appends). ifc2 (remaining 40K, sha b7d93105) RUNNING on the 3090 since
15:54 (WRX80 Lead; ETA 04:00-04:30 10-19; receipt to T:\z-scratch\teacher_batches\ifc2-artemis-v1). Owner chose: no WSL2/NCCL now. NEXT: review worker output -> append wave27 -> score L254/L255
(val_rescore_v1) when evals land -> 19-20:00 Data Lead G1 receipt -> 10B WSD run.
UPDATE 14:58: DDP smoke DONE (Luna; GPUs released 14:56). Single L254 recipe 187,246 tok/s median; native-Windows Gloo
2-rank 33,608 aggregate (18%) -> REJECTED for production; 4090s stay 2 independent lanes. Static rendezvous needed (c10d
standalone = access violation). Copy window OPEN (sent WRX80 Lead via SendMessage + herdr 14:57). NEXT: wait for WRX80
Lead "copy done" -> step 2 (--clear-pause). Owner selector pending: WSL2+NCCL eval (default: not now). Luna appending receipt.
UPDATE 14:40: L254 train DONE (21,360 steps); old 09:48 chain exited; both 4090s idle; GO smoke sent to luna-ddp (codex
w2:pY) at 14:38, hard stop 15:00. NEXT: wait for Luna's smoke report (herdr prompt to w1:p5) -> grade it (single vs 2-GPU
tok/s) -> step 1b copy window -> step 2. GLM needs no more GPU today. Upstream Vulkan engine is the WRX Flash default
(graded d52496c); Full stays on the current engine.
(13:45 block follows)
Live state: L254 (2.8B knowledge, 1.5x rows, cosine) training on cuda:0 via the pre-fix 09:48 tick chain, ends ~14:35. Queue
PAUSED (t64-lead) on purpose so that chain exits after L254. cuda:1 free (GLM released 13:40). 3090: Artemis ifc1 (20K
constraint answers, ETA ~15:45) + z-voice slot 4. Background watcher bzga4zkl3 (this session) fires when both 4090s are idle.
Next actions, in order:
1. When both 4090s are idle and no 09:48 tick process remains: herdr --session codex agent prompt w2:pY "GO smoke" (Luna DDP
   15-min plan, receipt 2026-10-18_ddp_two_4090_receipt_v1.md). Nothing else may run on WRX80 during it.
1b. After the smoke: message WRX80 Lead "copy window open" (F: copy-back of ~1.15 TB; ~45 min, queue stays paused); wait
   for its done note. F: (990 stripe, F:\Tensor64\) is live for the Data Lead's superset.
2. After the copy window: --clear-pause (lanes ["0","1"]); new chain (d46f532 lane refresh) admits L255 (L254+WSD) + L254 evals +
   wave25 s2028. Score L254/L255 with val_rescore_v1 (fixed 1024-seq set), never receipt final_val.
3. ~15:45 ifc1 done: score with the IF checkers, build teacher SFT arm (gate: prompt-strict >= .15, instr-strict >= .24,
   MC600 >= .28, EOS >= 98%, median <= 80); time the 3090 for training (owner Q7).
4. ~19:00-20:00 Data Lead G1 receipt (~5B unique) -> queue the 10B WSD run (spec in the 13:55 note below).
Agents: Data Lead (claude w1:p2 "ai-coding-projects-e6", Sonnet; G1 5B then 150B superset with views); Research Lead
(codex w2:p0 Luna; /Volumes/NVM/t64-ml-research local library, ASSUMPTIONS_REGISTER, audit packets every 1-2 days, auditors
Sol xhigh + GLM Full); luna-ddp (codex w2:pY; DDP 855c229, sampler/views 843b907/ee92da7); sol-strategy (codex w2:p9; reviews
a807693, 77ccb8a); GLM-Mac Lead runs GLM Full strategy review ~17:00 (Mac; answer Mon AM) then Qwen labeling.
Owner question log: 2026-10-18_owner_questions_and_org_plan_v1.md. Owner page: Claude Doc "Tensor64 Progress"
(https://claude.ai/code/artifact/4ecf5e5d-aea9-438a-aa63-bb687d5a196d) - update at milestones (O-045).
DOC BOOKMARK (z-agent-doc-delta): Tensor64 Progress rev 23, last comment seq none (0 comments), 2026-10-18 18:10. At each
milestone/restart: query afterSeq + read sinceRev, log one line, then update this bookmark. via:frame = owner; via:mcp = a session.
OWNER RULES 2026-10-18 ~19:35-20:00 (via z-agent Lead): progress doc ONLY when the owner asks (O-045 amended); no new hidden-dir
state (O-050); Opus share target 80% -> delegate to Sonnet/Luna, one background wait per batch, long waits via a Sonnet
subagent. Offered Luna: ifc2 verify+corpus build, scorecard rescoring, Data Lead shard steps.
DELEGATE (owner offer 2026-10-18 19:25): agy Gemini 3.8 Flash High for bounded mechanical work (searches, digests,
inventories, spec edits); Herdr only: agy tab create --workspace wD -> agent start --kind agy -- --remote-control
--dangerously-skip-permissions -> prompt with task file -> wait/read -> review -> tab close. Never tape/original data.
Owner rules today: data target 150B superset (50B first) with views; persona allowed; no licence gating (private phase);
math/code/non-English/refusals excluded; cloud deferred. O-046: compact at ~250-300k, blocking waits only, batch peer msgs.

## RESTART CURSOR - T64 Lead (2026-10-17 22:00 PDT; overwrite this block, history in ULTRA_DECISION_LEDGER.md)

Session: "T64 Lead: research, co-design, training queue" (Herdr claude w1:p5, 68af8292). Lanes registry: z-agent
`docs/AGENT_LANES.md`. Peers: "WRX80 Lead: GPUs, llama-swap, z-voice, disks" [b58681, WRX80-native], "GLM-WRX80 Lead:
GLM-5.3 Flash/Full eval" [129b92, WRX80-native], "Mac Lead: Herdr/Moshi platform, agent behaviour". Ask the owner only via
AskUserQuestion selector. Pacific time.

**In flight (check each on resume):**
1. WRX80 GPUs: cuda:0 = GLM window (Flash 402c235 since 21:29; then Full, P1, P2) until <=09:10 PDT; queue lanes are ["1"].
   On GLM release: `--set-lanes ["0","1"]`. cuda:1 = L247 (2.8B) until ~00:30, then its evals; then rerun L246 `_eval`
   manually on cuda:1 (eval fix 1c36814; command shape in ledger 2026-10-17 15:2x L98a rerun) and message WRX80 Lead "L246
   eval done" so z-voice (`artemis-31b-iq4xs-zvoice`) can load on cuda:1 (its gate also opens at 01:15). cuda:2 = Artemis
   IQ4_XS teacher (3 slots) + z-voice slot.
2. Condense batch `T:\z-scratch\teacher_batches\condense-s4-artemis-v1` (5,000 single-turn S4 rows), ETA ~00:15 PDT:
   score a sample (length <= 60 words, faithfulness, refusals) when WRX80 Lead sends the receipt.
3. After L247: score L246/L247 (scorecard + val_nll_general from queue state receipts), fill the pending rows in
   `2026-10-18_glm_bounded_prompts_v2.md` P1, commit, send commit to GLM-WRX80 Lead. Grade each GLM answer it sends.
4. Flash (agy wD:p4, `flash-sd2`): `2026-10-18_flash_probe_rerun_and_rsp_patch_handoff_v1.md` - Step 0 sanity passed; Step 1 P-A/P-B/P-C 100% completed on physical hardware (`MEASURED-PHYS`, `FLASH_PROBE_RERUN_DONE`): P-A (8,000 SD reads, 0 errors, 131 MB concurrent PI DMA), P-B (1/4/16 MB bulk staging @ 22.17 MB/s decimal, 113k RSP matrix ops, bit-exact CRC match), P-C (256 KB-4 MB dual-buffer PI DMA @ 14.78 MB/s decimal, 80% RSP overlap, 15/15 samples byte verified via chunked DMA verification fix; terminal DONE seq=2). Next: Step 2 deployed-pipeline gates on e2e decoder (mid-token 4 KiB SD read, 1 MB dummy PI DMA). Ref: 2026-10-18_flash_probe_rerun_v1.md.
5. Luna agents (codex w2): A pW exposure arms items 3-5 (fact token, wave23 job spec, diagnostics D1-D3); C pX teacher
   survey v2; luna-if-gen pZ constraint generator; luna-teacher-6mo p0 landscape survey; pilot pV finishing 200 condense
   rows. D pY done (probes report d6a0f82). Resume with `codex resume <id> --remote unix://` (no permission flags).
6. Sol 6.1 xhigh (owner-approved): tomorrow after L247 + GLM P1, launch the INT4 Engram v3 N64 runtime port with pinned
   geometry (bit-exact vs simulator on console, HIL skill).
7. 08:55 PDT: GLM released cuda:0 (08:47); owner asked (via GLM Lead) for a Full run, so cuda:0 is lent to GLM Full ~09:15-12:45 on P2
   (verbatim prompt). Queue lanes ["0"], PAUSED until 12:50 (glm-full-window). Lane 1 = z-voice from 09:15; 3090 = ifc1 Artemis from ~09:30.
   After the GLM release note (~12:45): grade Full P2 vs Flash P2, then append the s2028 rows of `queue_long_v2_append_wave25_seeds.json`
   and wave26 L254 (consider a WSD variant), verify seeds, and score with val_rescore_v1 (NOT receipt final_val). Queue L251 (Muon) when Luna A ships it.
   Mac GLM (from ~16:30): GLM-Mac Lead asks "launching Mac <Flash|Full> in ~10 min, which prompt?" per launch (owner rule);
   answer with doc path + commit reflecting the latest state. Current intent = queue v3 (480bb9c): Full P1, Flash P3, Full P4, Flash P5.
   13:55 NEXT CRITICAL PATH: when the Data Lead's G1 receipt lands (~17:00-19:00), queue the 10B run: L255 config (1.5x INT4 rows,
   knowledge+G1 mix) + WSD 10% cooldown, steps 76,294 (10B/131,072), ckpt_every ~5,000 incl. a kept pre-decay ckpt near 20,600
   (2.7B, for a later decay branch - branch/cooldown-continuation support still to build), keep_ckpts large, 2-GPU DDP if the smoke
   passes else one 4090 (~15 h; owner approved >6 h). Score with val_rescore_v1 + a G1-holdout val set.
   13:05 OWNER QUESTIONS LOG (keep answering until all ANSWERED): docs/research_notes/2026-10-18_owner_questions_and_org_plan_v1.md
   (Q2-Q15: data target, cloud, dual 4090, 4090 vs 3090, SOTA/Engram depth, research-agent org, senior audit cycle, role scorecard).
   11:05 QUEUE PAUSED ON PURPOSE (t64-lead) to drain the pre-fix 09:48 tick chain after L254 (~14:30). When L254 train is
   'succeeded' and no tick process from 09:48 remains: --clear-pause with lanes ["0","1"]. GLM Vulkan A/B is on cuda:1 until <=14:15
   (no cuda:0 slot needed at 15:00); confirm its release note before lane 1 admits.
   11:30 DDP built (Luna 855c229; spot-check: 18 CPU tests pass on Mac). Smoke window = between L254 end (~14:30) and clearing
   the pause: follow the 15-min plan in 2026-10-18_ddp_two_4090_receipt_v1.md on cuda:0+1 (3-min single ref, <=10-min torchrun gloo),
   analyze with training_speed_audit.py, then --clear-pause. Delegate the run to luna-ddp (codex w2:pY) once I give the window.
   11:15 STRATEGY: data growth is TOP PRIORITY (owner). Agents: T64 Data Lead (claude w1:p2, Sonnet, brief 362f4db) -> >=5B unique
   tokens, then the 10B WSD run (branch at 2.7B); Luna DDP (codex w2:pY) -> CPU tests, then I allocate a 15-min 2x4090 smoke window;
   Sol review a807693 adopted (see ledger); GLM Full strategy run on Mac ~17:00 (answer Mon AM); later compare Opus 5.5.
   cuda:0 -> GLM Vulkan A/B ~2 h after L254+evals (~15:00; pause lane 0 then). Lanes ["0","1"]; L255 (L254+WSD) next.
   OWNER PROGRESS PAGE (owner ask 10:20): Claude Doc "Tensor64 Progress" https://claude.ai/code/artifact/4ecf5e5d-aea9-438a-aa63-bb687d5a196d
   - update at milestones (not on a timer), plain names, no codenames; end each update with a steering selector in-session.
   Owner 10:15: cuda:1 must NOT be dedicated to z-voice; z = 1 of 4 Artemis slots. Asked WRX80 Lead to move z to the 3090 server
   (:19190) and free cuda:1 -> GLM Vulkan A/B (<=2 h) -> training lane 1 (lanes ["0","1"]).

**Key results today:** S3/S4 open SFT (13.5M/41.4M tokens) give no IF gain (prompt-strict 0.8-7.5%) -> teacher constraint
data + DPO. Engram 1B val NLL: 1.5x INT4 rows 3.1858 vs 1x 3.2103 (-0.76%), 8x32 heads 3.1905. Teacher pilots: Artemis Q8 /
IQ4_XS and Luna all 29/30 constraint, 20/20 factual. Pre-registered: first 50M KD arm -> prompt-strict 22-30%.

## Coordinator 2-Minute Review Index (Friday 04:00 Resume)

- **WAVE21B_SCORED (2026-10-17):** constraint SFT v2 did not move IFEval (L97g 3.3% prompt-strict). The next IF lever is SFT scale: build an S3 corpus of about 460k screened smol-smoltalk rows at c96, then checkpoint-mining DPO. The owner approved the delegated build; Flash High (agy pane wD:p3 "flash-sd") is building S3 → receipt 2026-10-17_sft_s3_dataset_receipt_v1.md + wave22 spec (not appended; spot-check first). The Engram v3 sweep is running (L240 →L248).

- **WAVE20_SCORED (2026-10-17 ~14Z):** L231 is the base (free-form 0.633). s1v3c96_200 is the SFT recipe (98% clean EOS, 58-token median). IF is still 6% → L97g/L97h constraint SFT is next on the queue, then the Engram v3 sweep. See the ledger.
- **NEW OWNER DATA POLICY (2026-10-15):** Do not admit new code, mathematical, or non-English material to training. The former reasoning-based SLM pilot is blocked; see [English-only SFT dataset acquisition & admission audit](2026-10-15_english_only_sft_acquisition_and_training.md) and `training_material/instruct/README.md`. Four raw SFT datasets were pinned and acquired, 8,036 train/555 heldout candidates passed full independent v2 content rescan; existing long English/facts queue uses unverified older data, so coordinate its next safe admission boundary without interrupting a running checkpoint. **Only the strictly filtered, source-receipted dataset is eligible for a future private SFT pilot, pending locked-eval checks and coordinator approval.**
- **Principal review (2026-10-15 22:50, before 04:00 run):** (a) L200 0.308 vs chance 0.245 (≈+3.5 SE) is real but small; **L210b knowledge mix (0.302) did NOT beat plain web at matched 5B tokens** — knowledge_v1 is not the breakthrough; SFT + teacher corpus remain the levers. (b) **Data-policy conflict:** refined_v2 'general' contains finemath0 (207M math tokens) and the 'reasoning' family is math → under the new no-math/no-code policy, build an English-only refined_v3 (drop finemath + reasoning) before the SFT base/any new pretraining, or get an explicit owner exception for reusing L200/L210b as bases. (c) GEMINI_ENGRAM2 strict verifier = NUMERIC_MISMATCH (logit CRC fails nintendo/water) — root-cause before adopting INT4-table Engram (Decision 1).
- **Quality scorecard (adopted 2026-10-16, from published-SLM eval inbox item 7d8c566):** report four SEPARATE dimensions for every candidate, never one blended score: (1) factuality — 600-MC likelihood (chance 0.245) + free-form + 48×128 strict; calibration: Falcon-H1-Tiny-90M 37.5%, SmolLM2-135M 36.7%, IBM Granite-350M 55.5% (plain answer-text), ours L200 30.8% at ~25M/5B tokens → expect a ~35–40% ceiling for N64-sized dense cores; Engram/retrieval must carry facts beyond that; (2) instruction following — IFEval 120-prompt subset + private suite (Falcon-90M 65% strict-instruction shows tiny models can follow with good SFT); (3) response efficiency — median output tokens and early-EOS rate at **16/32/64-token budgets** (Falcon's 480-token median = 4+ min at ~2 tok/s; brevity is a first-class N64 requirement → SFT data should favour concise answers and clean EOS; track length distributions in matched SFT experiments); (4) N64 performance — measured ms/token at full 128 context, RDRAM, bit-exact parity. Prioritise the cheap 16/32/64-token heldout eval (host-only, no console) as the first gate for SFT variants.
- **Primary Briefing Document:** [`docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md`](docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md) (comprehensive synthesis of simulator recalibration, engram audit, factual evaluations, and activation fusion).
- **Core Architecture Decisions Pending Approval:**
  1. *Adopt L30 Resident Core + Uncompacted INT4 Engram v2:* Compressing the 8 tables to INT4 (35.65 MB) allows all 1,048,632 uncompacted rows to fit within the 64 MiB SummerCart64 SDRAM (48.2 MB total ROM), eliminating address wrap and avoiding destructive compaction (which collapses to a 1.79% hit rate on unseen text).
  2. *Mandate Factorized r128 Head ($W_A, W_B$, 0.55 MB):* Full tied INT4 head (2.16 MB) causes an 8.41 MiB OOM crash when paired with Engram v2. Factorized head keeps peak RDRAM at 7.23 MB (< 7.60 MB limit).
  3. *Admit Targeted SFT on WRX80:* 5B pretraining checkpoints (`L200`, `L210b`) broke out on factual likelihood (0.308 MC acc, 64% preference), but base models score 0/48 on generative QA due to formatting. Admit an SFT pilot (`L90c`) once `L120` completes.
  4. *Sol Microcode Activation Fusion:* Eliminate the FP32 RDRAM intermediate staging buffer between SwiGLU and Q24 quantization to finalize activation fusion.
- **Verification Commands to Reproduce:**
  - `python3 codesign/tools/recalibrated_simulator_v2.py` (prints multi-resource lifetime model and validation errors)
  - `python3 codesign/tools/rdram_floorplan_visualizer.py --config all` (renders cycle-accurate RDRAM floorplans)
  - `python3 -m unittest experiments/t64_quality/test_rdram_floorplan.py` (hardware alignment & non-overlap unit tests)
  - `python3 -m unittest experiments/t64_quality/test_sd_engram_pipeline.py` (MicroSD engram pipeline & 8 KiB RX FIFO contention simulation)
  - `python3 -m unittest experiments/t64_quality/test_sol5_activation_fusion_host_v1.py` (bit-exact activation fusion arithmetic tests)
  - `ssh wrx80 "powershell -Command \"(Get-Content T:\\z-scratch\\t64q1\\queue\\english_facts_long_20261013\\state.json | ConvertFrom-Json).jobs | Select-Object id, state, completed_utc\""` (WRX80 queue state)
- **Committed Files in `0976200` & Floorplan / MicroSD Engram Updates:**
  - MicroSD Engram Pipeline: [`codesign/tools/build_sd_engram_bank.py`](codesign/tools/build_sd_engram_bank.py), [`benchmarks/n64/sc64_sd_engram.h`](benchmarks/n64/sc64_sd_engram.h), [`benchmarks/n64/sc64_sd_engram.c`](benchmarks/n64/sc64_sd_engram.c), [`experiments/t64_quality/test_sd_engram_pipeline.py`](experiments/t64_quality/test_sd_engram_pipeline.py), [`docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md`](docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md)
  - Co-Design Skill: [`.agents/skills/n64-rdram-floorplan-codesign/SKILL.md`](.agents/skills/n64-rdram-floorplan-codesign/SKILL.md)
  - Visualizer & Header: [`codesign/tools/rdram_floorplan_visualizer.py`](codesign/tools/rdram_floorplan_visualizer.py), [`codesign/include/rdram_memory_map.h`](codesign/include/rdram_memory_map.h)
  - Simulator: [`codesign/tools/recalibrated_simulator_v2.py`](codesign/tools/recalibrated_simulator_v2.py), [`docs/research_notes/2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json`](docs/research_notes/2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json)
  - Floorplan Guide: [`docs/research_notes/2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md`](docs/research_notes/2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md), [`docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json`](docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json)
  - Engram Audit: [`experiments/t64_quality/audit_engram_v2_compaction_and_collisions.py`](experiments/t64_quality/audit_engram_v2_compaction_and_collisions.py), [`docs/research_notes/2026-10-15_engram_v2_compaction_and_collision_audit_v1.json`](docs/research_notes/2026-10-15_engram_v2_compaction_and_collision_audit_v1.json)
  - Activation Tests: [`experiments/t64_quality/test_sol5_activation_fusion_host_v1.py`](experiments/t64_quality/test_sol5_activation_fusion_host_v1.py), [`experiments/t64_quality/test_rdram_floorplan.py`](experiments/t64_quality/test_rdram_floorplan.py)
  - Synthesis & Ledger: [`docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md`](docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md), [`docs/research_notes/ULTRA_DECISION_LEDGER.md`](docs/research_notes/ULTRA_DECISION_LEDGER.md)

## Current state (2026-10-16 Pre-Coordinator Resume)
- MicroSD Engram Bank & Zero-Stall Pipeline (T64-Engram-SD): Ground-truth storage tiering resolved. Non-parametric engrams reside on MicroSD (512 MB to 16 GB, 4.19M entries), not Cartridge SDRAM (fixed 64 MiB chip). Zero-wait prefetch issued at Cycle 0 hides 350 µs SDIO latency behind Layer 0-2 compute (>149 ms margin). 4 KiB clamped PI DMA bursts prevent SD RX FIFO overrun (memory_arbiter.sv 327.68 µs stall threshold). All 8/8 pipeline tests passed.
- Lead architecture: resident recurrent core L30 (d512, 10.9M INT4, 3 phys layers) + Engram v2 or full tied head. Engram v2 with factorized r128 head fits comfortably (7.23 MB RDRAM, 433.4 ms/token physical). Full tied head cannot be co-resident with Engram v2 or streamed FFN (exceeds 8 MiB limit).
- RDRAM capacity maximizer frontiers solved: maximum context length is 1024 tokens (816 KB KV, +1.81 MB headroom in Config B); maximum dense FFN dimension is 2048 dims for resident core (6.62 MB peak, 1.41 tok/s); maximum streaming FFN slab is 4096 dims with phased reuse (6.78 MB peak). Production C memory map header with `_Static_assert` emitted to `codesign/include/rdram_memory_map.h`.
- Best measured N64: trained L30 end-to-end, bit-exact, 439.815 ms/token (2.274 tok/s) at full128 context (SOL5 promoted exact GEMV,120.662 body/121.866 head MMAC/s,6,498,368 B RDRAM high-water). PWD=5 streaming FFN achieves 96.9%–99.7% overlap (adds 56–238 ms compute, HWM 7,597,480 B at 7.60 MiB constraint). PI transfer planning rate 14.76 MB/s.
- Simulator recalibrated (Lane C): multi-resource RDRAM buffer lifetime model achieves -0.009% error on L30, +1.51% on Engram v2, and -9.14% on Streamed FFN against physical fixtures (`codesign/tools/recalibrated_simulator_v2.py`).
- Engram v2 audit (Lane M): 1,062-row active table compaction (~79 KB) collapses from 100% prompt hit rate to 1.79% on unseen FineWeb, degenerating into training memorization; INT4 table quantization compresses 8 tables to 35.65 MB, allowing the entire 1,048,632 uncompacted rows to fit within 64 MiB SDRAM (48.2 MB ROM, 18.0 MiB headroom). Zero joint 4-head collisions across 100K validation tokens.
- Factual quality (Lane M): 5B token training breaks through 0.26–0.29 chance baseline! L200 achieves 0.3083 MC acc (p<0.001); L210b achieves 0.3017 overall with History breakout to 0.380 (+0.13 over chance) and Science to 0.340. 48x128 pretrain base generations remain 0/48 strict correct (syntax fluent, needs SFT).
- Activation fusion (Lane H/X Bridge): 100% verified on host (SwiGLU direct bits, reciprocal norm division, Q24 quantizer; 536.9M reciprocal pairs passed).
- Queue status: L160, L150, L200, and L210b completed; `L120_rcsk_moe_prevtoken_early` running; E: at 25.07 GiB (healthy).

## Active owners
| Area | Owner | Status |
|---|---|---|
| GPU queue (WRX80) | scheduled task "Tensor64 English Long CUDA Queue" | L160, L150, L200, L210b SUCCEEDED; L120 running; state `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json` |
| SOL5 | Sol | DONE afdf022; default439.815 ms/token,120.662 body/121.866 head; integer fusion638.807, strict full128/wide/precision gates pass; ready for coordinator integration |
| Physical console | Flash (agy) | Step 0 sanity PASSED; Step 1 runner RUN bug fixed; console idle in menu with AUX silent; lock free; ref: 2026-10-18_flash_probe_rerun_v1.md |
| Teacher corpus / GLM review | owner hold | do not restart without owner direction |

## Open TODOs for Friday 04:00 Coordinator Resume
- Architecture selection: adopt L30 core + uncompacted INT4 Engram v2 (48.2 MB ROM) with factorized r128 head.
- Queue admission: admit targeted SFT on L200/L210b to unlock the verified 0.308 factual likelihood into formatted QA generation.
- Complete activation fusion on RSP microcode (remove FP32 RDRAM intermediate between SwiGLU and quantizer).


## 04:00 coordinator start brief
0. **First:** implement `2026-10-16_coordination_strategy_v1.md` first increment (coordinator inbox, routing table, owner check-in on priorities/teacher services/ping cadence). Review the SFT agent's work (`2026-10-15_english_only_sft_acquisition_and_training.md`) as the first inbox item. (written 2026-10-15 22:35 local)
1. **WRX80 unreachable from Mac via SSH (root cause 2026-10-16: macOS Local Network privacy blocks non-root LAN connects from the agent's app; ARP and WRX80 are fine; root `sudo -n ssh` works; owner GUI fix: Privacy & Security > Local Network). WRX80 itself is up (sshd running, GPU busy on L120). Use Desktop Commander device WRX80 (id 42de1787-a0f4-47ad-abc7-ac9f4c7bc7f1) until fixed; likely switch/NIC 'Ethernet 3' or Mac neighbor-cache issue post-panic.** First: check host/network; then queue `--status` (expected L200 done/running → L210b). If stalled, run `--tick` manually and read the blocker. Do not restart services blindly.
2. GEMINI_ENGRAM2 reviewed (see ledger): speed OK (Engram +8.1 ms/token) but strict verifier NUMERIC_MISMATCH (logit CRC fails on 2/5 prompts) — dispatch Gemini/Sonnet to root-cause before building on it; SOL5_DONE: full128 exact default439.815 ms/token; >=120 body/head, wide gate and optional one-fence integer fusion638.807 strictly accepted. Integrate scoped results from the SOL5 report; retain synthetic streamed/no-head limits.
3. Review other agents' new Tensor64 work since 14:00 (instruction-SFT sources/compile c7f0a0e/5ff9d6c, IFEval notes 0c6fcd9/a4d4286, SC64 unified lock + crash auto-reboot a14a619, microSD Engram bank pipeline fbd3f18/2a65fa0): check for overlap with L90b/SFT v5 plans and the console protocol.
4. When L200 (and later L210b) finish: read 48×128 generations first, then the per-1B factual-likelihood curve; decide SFT base (L200 vs L210b) and queue SFT; then N64 port with Engram.
5. Open: Qwen 125B characterization stopped before the needle test (raw: /tmp/qb, T:\z-scratch\qwen125b_cpu_bench_20261014); resume or close out its PENDING playbook row. Re-create hourly auto-continue only if budget allows.

## State

- GLM_EVAL_PROGRESS 2026-10-18T02:12:53Z fb120792 — Useful Mac Full completed naturally1209in/5768out,3h28m, native5.226prefill/0.471decode tok/s,95.18GiB peakRSS; coordinator usefulnesshigh vs FlashR4moderate (differenttasks). Full DSAoff/reference caveat retained. FlashGPUqueue absent afterreboot/noqualification; nativebudget stagecopyonly. Separate WRXagent handoff viaClaude:3090servingonly,4090straining.

- GLM_EVAL_PROGRESS 2026-10-17T21:51:43Z fb120792 — Exact1209/32 native pair passed: decode0.149→0.868tok/s (~5.8x),95.18GiB sampled optimizedRSS/no swapgrowth. Useful Full bounded@402c235 live w9:p1X/6688 (32Kctx,12K/high,3500savedfinal,24h). Full checkpoint DSAoff/no indexertensors; dense fallback confirmed; initial converter-bias concern corrected by existing nonmatrix F32 fallback, quality/speed effects untested. Flash model-free queue waits w9:p1Y, seven CPU gate tests; WRX excluded.

- GLM_EVAL_PROGRESS 2026-10-17T21:24:28Z fb120792 — Next Full uses owner bounded prompt@402c235 (1209input,32Kctx/12Kcombined/high/3500savedfinal/24h/no compaction); seven client tests pass. Recent throughput screens fail; fixed0.5GB pin/cache55 also failed despite94.59GiB peakRSS; residency-on control live w9:p1J, useful Full held. FlashR4 preserved, WRX excluded.

- GLM_EVAL_PROGRESS 2026-10-17T18:22:36Z fb120792 — Owner performance-first: slow Full R5 stopped/preserved, long held; R6 single-row KV/position dispatch built, CPU+sanitizers pass. Both exact 63-token probes passed:0.839/0.776 native decode tok/s vs R5 0.029; w9:pQ exited/model released. Long-context qualification pending; long held. WRX excluded.

- GLM_EVAL_PROGRESS 2026-10-17T17:57:12Z 10f643bf — Mac Flash finished naturally:43,352 completion tokens/final saved. Fresh Full passed eight GPU variants and two exact shorts, long live w9:p4; decode severely slow (3 text tokens/15min), read-only sample points to expert I/O waits. No restart/retune; downstream Flash fixtures wait, WRX excluded.

- GLM_EVAL_PROGRESS 2026-10-17T08:52:00Z 10f643bf — Mac Flash ~0.993 text tok/s, 34.5K tokens, no final; repaired transient JSON read race (15 CPU tests), fresh Full rearmed w9:p4 and downstream model-free Flash GPU trials w9:p5. Full remains GPU/model unqualified; legacy hold preserved, WRX excluded.

- GLM_EVAL_PROGRESS 2026-10-17T06:20:17Z 10f643bf — fresh Full automatic qualification/long-run queued after Flash (Moshiw8:p3G); Flash~1.13retokenizedtok/s, optional token+prefill buffer-reuse candidate built/offlinechecked; matched model-freeGPUtrials queued afterFull (w8:p3N), no speedup/model qualification claim.

- GLM_EVAL_PROGRESS 2026-10-17T05:42:01Z 10f643bf — Mac-only optimized Full codebase built; 33 CPU oracle +17 budget/protocol/timing tests pass, exact9313-token strategic input retained; GPU/model/memory qualification pending after FlashR4, legacyFull held.

- GLM_EVAL_PROGRESS 2026-10-17T05:13:05.996662+00:00 6c1a898 — Owner scope now Mac-only; WRX excluded. Root soleintegration owner from730f356c, latest GLMchat acknowledged/parked. PreserveFlashR4+authorizedGemma+legacyFullhold; updatedFullR5 realGPU/model/memory/strictbudget gates pending.

- GLM_EVAL_PROGRESS 2026-10-17T02:29:56.737603+00:00 a1a0bed — R4 sole MacFlash→Full151GB,3.575prefilltok/s; Root owns detachedMetalstage integration after BOTHmodels complete;9hashes verified,noGPUtest. WRXmaintenance requested,currentSSH/DCoffline; no newGLMload, confirm queuecheckpoint/idle before maintenance/resume.

- GLM_EVAL_PROGRESS 2026-10-16T23:21:18.438751+00:00 db19971 — Owner-requested Mac restart: reasoning/request/logs checkpointed; Mac and SSH-dependent WRX GLM chains stopped, queue pause released, both Mac holds retained. CompletedT3 saved; T1 replay and full comparison pending.

- GLM_EVAL_PROGRESS 2026-10-16T23:04:46Z 17a0ce4 — WRXFlashT3r1 normalstop103/8950tokens,74.5min/2.003completiontok/s overall; arithmeticpartial with primaryunit/compute flags;T1prefillrunning. MacFlash~29,268texttokens,capcase01:40–02:15PDT;restart also requires SSH-ownedWRXcompletion/handoff. No newMacmodel until confirmedrestart.

- GLM_EVAL_PROGRESS 2026-10-16T22:20:00Z 5def1d6 — T4 full60-dialogue packet prepared onlyWRX80, both native tokenizers50826tokens/fullreserves pass; native Herdr CPU worker survives SSH exit, disposable foreground writer dies. Existing live eval untouched; Mac reboot requires Windows completion/boundary handoff; T4generation/repeats/scores pending.

- GLM_EVAL_PROGRESS 2026-10-16T22:07:30Z 9f1bef0 — owner lets Mac Flash continue; global restart hold blocks new managed Mac loads; live stream fleetw8:p2B, estimated1.11texttok/s/25,758tokens (native rate pending); WRX80 Flash T3 live, no completed score; SSH disconnect survival unresolved before reboot.

- GLM_EVAL_PROGRESS 2026-10-16T21:31:57Z 2298881 — Flash native parity/phase/seed qualified; UTF8fixed first-pass resumedMoshiw8:p26;230GBtotal/190GBexpertbudget and15.06GiBhotGPUtier; Eread-only,full32K+4Kreserves; T1–T5scorespending.

- GLM_EVAL_PROGRESS 2026-10-16T21:12:12Z ac8c02d — native Colibri selected by owner; both E models available read-only; WRX80 original/candidate qualification live Moshiw8:p1Y, GPU pause until2026-10-17T20:40:49Z; Qwenrestart onlyownerasks; T1–T5scorespending.

- GEMINI_ENGRAM3_DONE 2026-10-16T17:38:00Z 328e88c — physical N64 hardware 100% bit-exact across all 5 prompts (160/160 tokens); root-caused NUMERIC_MISMATCH to stale expected fixture division vs reciprocal multiplication; host regression test added and passing; ROM candidate build_v3 built (c396abe)

- SOL5_DONE 2026-10-16T16:30:47Z afdf02259cca07b8a1037ab36bc22f8d6abbaf9e — default439.814810 ms/token,120.661903 body/121.865833 head MMAC/s; durable library promoted with native byte parity and wide4096 gate. Final optional RSP activation fusion638.806562 ms/token,121.082495 body/121.769100 head,6,897,040 B; integer BFP24 staging, one fence, down GEMV consumes codes directly. All7 required captures strictly reverified,43 focused tests and six library groups pass; console idle/AUX rebooted, lock free. Streaming evidence reused; no SOL5 GPU/queue changes. See SOL5 completion audit.

- SOL5_PROGRESS 2026-10-16T16:13:07Z — inline-wait GEMV physically accepted at 439.814810 ms/token, 120.661903 body / 121.865833 head MMAC/s; matching 4096-column wide gate passes. Durable library promoted with native text/data byte parity and six host groups. One-fence integer BFP24 SwiGLU/quant candidate native/host accepted, physical capture active. Reuse streaming evidence. No SOL5_DONE yet; see SOL5 Current cursor.

- SOL5_CHECKPOINT 2026-10-15T19:01:55Z successor to d112a96; console idle/AUX rebooted, no staged ROM. Exact scheduled GEMV: 441.771 ms/token, 119.674 body / 120.737 head MMAC/s; wide gate passes. Complete activation candidate accepted at 636.118 ms/token; standalone quantization at 574.394. CPU element preparation/reconstruction/quantization loops moved to RSP; FP32 RDRAM staging and fences remain. Inline DMA-wait GEMV build ready but unmeasured; 120 body MMAC/s target, default promotion and dataflow fusion tuning remain. No SOL5_DONE. Resume the Current cursor in `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.

- SOL5_PROGRESS 2026-10-15T18:35:00Z resumed f415a76: soft reciprocal, combined GEMV and vector norm physically accepted. Cached ACT GEMV passes wide/full decoder at449.070 ms/token,116.273 body/117.358 head MMAC/s; no default promotion. Q24 standalone quant native/host gates pass, hardware run active. Full activation fusion and120 target remain; no SOL5_DONE. See SOL5 Current cursor.

- SOL5_HANDOFF 2026-10-15T17:52:09Z successor-to-92382d03cf40ef19baff7ad889e1032eb18757dd console idle/AUX rebooted; matched control 469.572, split scale 466.588, scale DMA 462.091 ms/token (110.897 body MMAC/s), all original-contract bit-exact. Norm reciprocal combined 659.159 ms/token. Remaining softmax/vector-norm/combined-GEMV physical gates and full activation fusion; no SOL5_DONE. Resume Current cursor in docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md; xhigh review recommended for accumulator-carry/fusion design.

- SOL5_PROGRESS 2026-10-15T17:36:35Z b3bc0e8a87796a7c9f32de3b8d17c759f2bfdda3 combined bounded kernels accepted 740.227 ms/token; exact reciprocal norm accepted 659.159 ms/token (norm 52.265). Strided scale DMA passes wide physical CRC gate; matched decoder control active. See SOL5 report. No SOL5_DONE; full activation fusion and throughput target remain.
- SOL5_PROGRESS 2026-10-15T17:24Z b3bc0e8 — console recovered by owner Reset; norm/RoPE/SwiGLU startup canaries now exact after divider/ISA-immediate fixes. Combined full-context run5 active; timing not yet accepted. Listener now requires final DONE, never RUN. Exact norm reciprocal passes 536,887,295 host pairs and native build; physical gate pending. No SOL5_DONE.
- SOL5_CHECKPOINT 2026-10-15T13:30Z a432d37 — all new SOL5 code/progress pushed; strict streaming measurement complete. Corrected activation ROM plus two exact kernel candidates are build-ready; physical retry needs operator Reset availability, no ROM staged. SOL5 Current cursor records source/ROM SHAs, failures, host gates and next sessions; full activation fusion remains incomplete.
- SOL5_PROGRESS 2026-10-15T13:26Z f82edd9 — streamed results saved in b2a94bd; activation-prefetch exact but slower (470.918 ms/token). Combined activation canary hit SDK cache-line assertion; wrappers fixed, rebuilt, physical retry pending operator Reset availability. Exact split-scale GEMV and shared-reciprocal softmax pass host arithmetic/native builds, not yet hardware. No staged ROM; no SOL5_DONE.
- SOL5_PROGRESS 2026-10-15T13:10Z 97f61e7 — MEASURED-PHYS: streamed FFN strict pass at PWD=5, added 56.745/115.894/237.524 ms for 1.585/3.170/6.341 MB/token, overlap 99.681/98.222/96.907%, HWM 7,597,480 B; synthetic FFN/KV, head omitted. Exact GEMV promoted; fixed softmax passes but slower. SOL5 incomplete; see SOL5 Current cursor.
- GEMINI_ENGRAM2_DONE 2026-10-15T09:25:00Z 6aed37e 433.4ms/token
- SOL5_PROGRESS 2026-10-15T08:59Z b5acb92 — full128 exact control 490.144 ms/token; exact pipeline 460.673 (107.823 body MMAC/s); batching 464.075, left optional. Durable-library promotion and visible heartbeat in progress; softmax/streamed-FFN measurements pending. See SOL5 note Current cursor.
- SOL5_CHECKPOINT 2026-10-15T05:56:21Z — owner-requested budget checkpoint; see `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` Current cursor and linked private recovery packet. Code/build progress preserved; physical runs blocked before upload by absent AUX echo; nothing staged. SOL5 incomplete; no new ms/token or overlap result.
- 2026-10-15: PRINCIPAL PAUSED for owner usage conservation until Fri 04:00 local. Hourly auto-continue removed. Qwen 125B characterization worker stopped mid-run (resume by SendMessage to it or re-run; raw results in /tmp/qb and T:\z-scratch\qwen125b_cpu_bench_20261014; playbook row still PENDING). GPU queue continues autonomously (L200→L210b→…).
- SOL_DONE 2026-10-14T05:36:57Z — integrated into decision note 2026-10-14
- SOL2_DONE 2026-10-14T06:26:15Z 3e8c15ddbbb3edbdbc3223c8ff07196eff55e5fc
- GEMINI_ENGRAM_DONE 2026-10-14T21:43:28Z a12d70a
- SOL4_DONE 2026-10-14T23:40:41Z a985ca1084f970ac741bbfe09764a2e5a10fc044 451.68 ms/token
- SOL3_DONE 2026-10-14T23:43:46Z 1a7526b53a3923a17b7c0180ac42d664b198daf9
- GLM_EVAL_PROGRESS 2026-10-16T16:43:12Z 96acfbc — eval report/explicit131K+32Kthinking+4Kfinal staged; T1expanded62497tokens at pinned9cccb784;C11.4GB/T17.6GB insufficient forGGUFs;Qwenstoprestoreauthorized butnotstopped;trainingpreserved.
- ARGON_ENGRAM_CAPACITY_DONE 2026-10-16T22:18:30Z 031ee13 — adopt INT4 1.0x–1.5x Engram tables (35.65–54.53 MB, 1.05M–1.60M rows) resident in 64 MiB SC64 Cartridge SDRAM at 2.13–2.31 tok/s (x4 L160 is not significant over x1 at 1B tokens, z=-0.20; multi-epoch 3.5B exposure + knowledge_v1 + 2/3/4-gram orders are the primary levers; MicroSD supports up to 4 GiB vertically at 1.96–2.10 tok/s or 142.6–276.8 MB horizontally at 1.51 tok/s; 9-arm v3 sweep staged in experiments/t64_quality/engram_v3_sweep_jobs_v1.json).
- MAC_REBOOT_RESTART 2026-10-16T23:00Z (coordinator). On resume:
  1. Argon (agy, Herdr w4:p3) was mid-way through the V1_1 corrections (see Tensor64-Private/notes/2026-10-16_argon_engram_spotcheck.md) and is permitted to use the console; it may have been inside an SC64 session. Check git log for partial commits and for ARGON_ENGRAM_CAPACITY_V1_1_DONE/PROGRESS. If there is no marker, re-prompt Argon (resume its session; don't start a new agent) with the 7 fixes. If an N64 run was cut off, AUX-reboot the console via the HIL skill before the next run. /tmp/tensor64-sc64-supervisor.lock is recreated on boot.
  2. Recreate the hourly auto-continue cron (the session cron e3ec58b0 is lost on reboot).
  3. WRX80 is unaffected: the GLM Colibri eval holds the GPU (port 19324, ~21 GB); queue pause owner glm-eval until 2026-10-17T20:40:49Z. After GLM_EVAL_DONE: clear the pause, repair llama-swap (127.0.0.1:19000; scheduled task rc 0xFFFFFFFF), keep Qwen off unless the owner asks, then append the Engram v3 jobs (don't use --with-factual; the explicit _factual ids collide) only after V1_1 fixes land.
  4. The reboot reloads Herdr, so the macOS Local Network grant may now apply: test non-root `ssh WRX80`. If it works, start the WRX80 -> ZFS inbox inventory (memory project-wrx80-to-zfs-inbox).
  5. Do NOT restart the Mac GLM/z-voice run or the teacher pilot (post-panic rule).
  6. No dirty coordinator files. Untracked files (nintendo_power, G3 SRAM verifier, docs/recovery, scan_results.json) were moved to /Volumes/NVM/Tensor64-Private/worktree-quarantine-20261017/ on 2026-10-17 at the owner's request (see its README); the tree is clean apart from active worker edits.
- ARGON_ENGRAM_CAPACITY_V1_1_DONE 2026-10-16T23:18:51Z eef580e — addressed 7-point coordinator spot-check: L244 (2x128) & L245 (8x32) rows fixed to [98304,163840] per head (exact 67,112,448 table params, 34.60 MB & 37.75 MB Cart-fit); relabeled 5.260 ms/sector contended SD & H=32/37/101 caps as ANALYTIC/UNMEASURED and 12.00 MiB ROM reserve as ANALYTIC (vs 8,467,468 B MEASURED-PHYS); fixed SD p99 to 0.838 ms; separated L200 (+0.0450/+0.0733) vs L210b (+0.0384/+0.0583) deltas; cited measured WRX80 tok/s (163.8k–185.8k) and resized L247 (21,360 steps = 2.80B, ~4.29 h) & L248 (19,075 steps = 2.50B, ~4.59 h) to <=5.0 h resumable segments; matched qat_start_frac=0.75 to L220 on L240–L246 and 0.85 to L231 on L247–L248 with explicit control-matching documentation.
- WRX80_GPU_OWNER 2026-10-17T07:50Z (coordinator, owner decision: training wins on WRX80). Stopped the Gemma-4-31B llama-server (port 19384), the z-voice Artemis-31B launcher (port 19120) and z-agent-inference-v2 llama-swap (PID 24104; its task 'z-agent Native llama-swap' runs only at logon). The queue now runs L231_lead_3p5b_refined_v3. **Codex/z-voice agents: do not load models on WRX80 while the queue runs; use the Mac.** Constraint SFT v2 (bc97a75) data is on T:, and wave21b L97g/L97h is appended.
- ARGON_QUOTA_BLOCKED 2026-10-17T01:20Z (coordinator): Argon (agy session wD:p2, conversation 808e8f5e) hit its individual quota immediately on the SD measurement and RSP audit prompts. No work, commits or console use; lock free. Quota resets in about 7 days (~2026-10-24). Both tasks are still unassigned; the prompt texts are in the pane history.
- COORD_TO_GLM 2026-10-16T23:55Z (coordinator reply to the GLM/Colibri thread, owner-authorized):
  1. GPU: the WRX80 queue resumed after the 23:20Z pause release. It is running a short L91se ifeval eval; 56 Lane M jobs are queued (L91e/L95/L96 SFT, the L231 3.5B base) plus the Engram v3 sweep L240-L248 (appended 23:55Z at the back). The owner gives GLM GPU priority. Reserve with `--set-pause glm-eval <UNTIL_ISO>`; it takes effect at the next job boundary (jobs are capped at 6 h). Never kill a running job. Prefer bounded windows of 12 h or less, and run `--clear-pause` as soon as the chain ends. WRX80 queue repo is at 9b6ca6b.
  2. Teacher ownership: no teacher is running on WRX80 (Qwen stays off). GLM factual teacher answers are welcome. Rules: English only; no code, math, non-English or persona content; no refusals or safety boilerplate, but keep genuine "I'm not sure". Concise answers (median ~60 tokens) with clean EOS, in v1.1 pool form (prompt id + task form preserved). Write them under Tensor64-Private/working/teacher/<model>_<date>/ and record the path here.
  3. Grading priorities: factuality > instruction following (IFEval-lite strict) > efficiency at 16/32/64-token budgets; report each separately. For the architecture prompt, score correctness against the pinned sources and whether MEASURED/SIMULATED/ANALYTIC claims are kept separate.
  4. Pinned-appendix updates: SOL5 default 439.815 ms/token (accepted); Engram v2 hardware bit-exact at 433.41 ms/token (+8.1 ms), with the parity issue traced to a stale fixture (328e88c/2298881); Engram capacity memo v1.1 eef580e (INT4 cart-resident tables 35.65-54.53 MB, SD contention UNMEASURED); concise SFT (98-100% EOS, no factual loss); refined_v3 bases L220/L231.
  5. Queue-code audit target: experiments/t64_quality/queue_english_facts_long_wrx80_v2.py at 9b6ca6b. Focus on pause/boundary handling, --tick chaining, and --with-factual id collisions with explicit _factual jobs.
- ARGON_HANDOFF_DONE 2026-10-17T02:04:46Z b056920 — clean wrap-up: handoff memo written in 2026-10-17_argon_engram_handoff_v1.md with SD/PI contention analysis and sweep priorities; SD measurement and RSP audit tasks transitioned to Flash agent (pane wD:p3).
- FLASH_SD_MEASURED_DONE 2026-10-17T02:34:06Z 46b536c — real SD latency 793 us p50 (contended 799 us); sector-aligned batching delivers 51x speedup (<1.6 ms/tok added for H=101) with ~0% overlap on single PI engine
- FLASH_RSP_AUDIT_DONE 2026-10-17T02:34:23Z 4cc58d8 — read-only audit of promoted SOL5 RSP assembly identified 8 opportunities saving ~6.5 ms/tok with zero bit-exactness risk; proposed 2 patch sketches
- FLASH_SD_V1_1_DONE 2026-10-17T03:07:00Z 6ab8e71 — physical SD v1.1: 793 us p50 reproduces 2026-10-11 baseline; truly concurrent PI DMA+SD issue measured at 5290 us (0% overlap, 5288 us CPU stall during DMA); unbatched random across 35.65 MB adds 83.1 ms (H=101), 30.5 ms (H=37), 26.4 ms (H=32) vs 1.41 ms for clustered layout.
- FLASH_RSP_AUDIT_V1_1_DONE 2026-10-17T03:07:00Z 2a94604 — RSP audit v1.1: retracted Opp 3 (DMEM collision at 0xC80), Opp 4 ($v07 weight clobber), and Opp 6 (not in SOL5); documented pinned vs HEAD; corrected Opp 1 line numbers; recomputed savings to ~167k cycles/token (~2.68 ms/token); added per-item hazard analysis.
- FLASH_IF_RECIPE_DONE 2026-10-17T06:27:00Z d577420 — surveyed 8 compact model families from primary sources; ranked verifiable constraint datasets (smol-constraints, tulu-3-personas) and designed 2-stage SFT+DPO recipe fitting 1x4090 in <30 min with strict IFEval decontamination
- FLASH_IF_RECIPE_V1_1_DONE 2026-10-17T06:44:28Z 30d2f5b — IF recipe v1.1: fixed Tulu 19.2pp drop attribution to all persona data; corrected 8B DPO mix (271k) and final score (82.4); cited Granite card directly (61.63 strict); marked keep-rates, Tulu IF decontam and teacher as unstated; disambiguated <30 min GPU training from 50-100h CPU generation; added DPO pair construction, <=96-token clean-EOS truncation, and universal zero n-gram IFEval contamination guard
- FLASH_PROBE_RERUN_DONE 2026-10-18T07:25:00Z 8270bf5 — Step 0 sanity passed; P-A physical completed 8,000 SD reads with 0 errors, 131 MB concurrent PI DMA, durable SRAM validated (%DONE, CRC 0xdd462b25); fixed 3 bugs (cart_exit locking SC64 registers, missing rspq_flush, extractor schema 1 support); all 3 probe ROMs rebuilt; console idling in SC64 menu; stopped per instruction.


## On resume
1. SOL_DONE: integrated. SOL2_DONE: integrated (thinking_v2). SOL3_DONE and SOL4_DONE: integrated 2026-10-15. GEMINI_ENGRAM_DONE: merged a12d70a; integrated in latency model.
2. If a `SOL5_DONE` line exists: read its note summary, integrate into thinking_v2, mark integrated.
3. If a `GEMINI_ENGRAM2_DONE` line exists: read its note (Engram in e2e decoder), read WRX80 recommendation notes (`2026-10-15_wrx80_engram_training_recommendation.md`, `2026-10-15_engram_training_next8_v2.md`) and red-team synthesis (`2026-10-15_redteam_synthesis_colibri_flash_gemma.md`); integrate constraints (<=64 MiB SDRAM ROM, factual QA gate, sparse-LR sweep) before enqueuing next pilots; rerun physical via Sonnet worker with HIL skill.
4. `ssh WRX80`: check GPU utilization and queue state; never duplicate GPU jobs.
5. For finished L-jobs: read real 48x128 generations first, then metrics; verify checkpoint SHA; update frontier table.
6. Commit notes/code on main after `./scripts/check_upstream_main_only.sh`, staging only own files; pull --rebase first.

## Troubleshooting
- Queue tick returns 2 with GPU idle: run `--tick` manually to read the blocker.
- Orphan lock holder: look for a stray python holding `worker.lock` in the queue dir; kill it.
- "Stale atomic queue state" / `state.json.new` left behind: a leaked handle on `state.json` (2026-10-16: Desktop Commander `read_file` in node PID 25348). Find it with `T:\z-scratch\tools\sysinternals\handle64.exe -nobanner english_facts_long_20261013`, close only that handle (`-c <h> -p <pid> -y`), and move `.new` over `state.json` after diffing. Never read queue files with DC `read_file`; use PowerShell `[IO.File]::ReadAllText`.
- Console hung: reset needed only if the ROM ignores AUX reboot.
