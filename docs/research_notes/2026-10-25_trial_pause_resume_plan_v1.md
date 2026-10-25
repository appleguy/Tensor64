# Distillation trials: resume plan and pause/resume requirements v1 (t64-codesign, 2026-10-25 09:4x PDT)

STATUS: PROPOSED by t64-codesign. t64-training owns the trainer pin, the manifest freeze and the statistics; wrx-lead owns GPU admission, the WRX launcher/queue and host restarts. Nothing here starts a GPU run, spends money or edits a frozen file. Labels: MEASURED-CPU (run today on the Mac, command and log named), CODE-READ (read in the file, not run), EXTERNAL-PEER (a fact a peer owns, to be confirmed by them), HYPOTHESIS.

## 1. The owner's words and my reading

Owner, 2026-10-25 about 09:2x AM (verbatim, three inputs, also in the cursor owner-asks table):
1. "Please resume The distillation trials, based on your best judgment of the very latest research collected by any of our agents on distillation model candidates. Let me know if you have questions or if there is a final report on the research that I can review."
2. "I want to make sure that the eval strategy is as principled as possible. What we were doing earlier on was really kind of nonsensical and overly simplified. We also weren't making use of public benchmarks."
3. "Make sure that the trials have a mechanism to pause to allow the PC to restart when it needs to without losing work."

Reading (default, stated so it can be corrected): input 1 lifts the earlier pause on KD stage 2, the KD caches and the Nemotron smoke. It does not remove the pre-registration freeze: nothing is launched before the freeze items below, because the owner's input 2 asks for the metric to be fixed first. Input 2 is answered by `2026-10-25_eval_strategy_v1.md` (commit 54c053c7). Input 3 is sections 3 to 5 of this note. Cloud spend stays at zero without a new owner word (Runpod $40 row: not used for this plan).

## 2. What resumes, in what order, and who acts

| Step | What | Gate | Owner of the action |
|---|---|---|---|
| 1 | Teacher scoring on the staged panel (Qwen3.5-35B-A3B-Base, Gemma 4 26B-A4B; GPU1, started 09:30 by wrx-lead) | running; scoring only | wrx-lead |
| 2 | Calibration ladder for the public benchmarks (eval note section 5) and CE-only control seeds, to MEASURE the seed spread (the power study assumed 0.008 BPB; one measured full-recipe pair differs by 0.00036) | GPU admission by wrx-lead; CE-only stages were already authorised by the owner's 10-24 selector | t64-training prepares, wrx-lead admits |
| 3 | Choose one or two teachers from the layers in eval note section 3 (runtime validity, fit, tokenizer, likelihood screen, distillation fitness; public-suite numbers are description only) | step 1 receipts, provenance checks | t64-training with me |
| 4 | Freeze: shortlist, manifest sha, student-corpus shard list, shared-byte budget below 1,017 bytes for the 8K arm, one mass floor for both cache writers, full-position coverage for the primary contrast, 131 B/position payload, primary-metric amendment (paired shared-byte BPB), new trainer pin (section 3, finding F1) | steps 1 to 3 | t64-training, me for the metric text |
| 5 | Cache build, chunk by chunk (resumable, section 3 R9), then the KD run and its identical no-teacher control, three seeds then five then eight | step 4, GPU admission | t64-training, wrx-lead |
| 6 | Pause/resume GPU drill (section 5) before step 5 starts any multi-hour run | a free GPU | wrx-lead admits |

## 3. Pause/resume requirements: status against the code (train_t64cs.py unless noted)

| # | Requirement (owner input 3 and the 10-25 list) | Status | Evidence |
|---|---|---|---|
| R1 | Atomic checkpoint writes | MET | `atomic_save`: temp file, fsync, rename, directory fsync; torn or corrupt `latest.pt` falls back to its `.tmp` or the previous generation; both unreadable refuses to restart from step 0 (CODE-READ lines ~595-630, 1228; tests in `test_train_t64cs_crash_safety_v1.py`) |
| R2 | Cadence by wall minutes as well as steps | MET | `--ckpt-every-minutes N` (checked every step), `--ckpt-every` steps, `--latest-generations 2` |
| R3 | Full state saved | MET for flat-depth arms; MET for elastic-depth arms since 03bab926 (F2 closed) | Saved: model, optimizer, sampler position (or replay index), CPU torch RNG, step, tokens seen, non-finite count, accum-ramp and schedule contract. The learning rate is a pure function of the step, so there is no scheduler state. No dropout or random op in the training path, so the CUDA RNG need not be saved. F2 (closed 03bab926): elastic-depth arms (`train_loops_min` or `loops_train_range`) draw loop counts from Python `random`, which is re-seeded at start; the checkpoint now carries its state for those arms |
| R4 | Resume from latest at start, no flag | MET | `load_resume_checkpoint` runs unless `--no-resume`; relaunching the same command resumes (never pass `--no-resume` in a trial) |
| R5 | Continuation test: same loss curve after a kill | MET on CPU, NOT YET on GPU | Section 4 results; GPU tolerance declared in section 5 |
| R6 | A pause mechanism that finishes the step, saves and exits | MET | `--pause-file P` (present at a step boundary: save, write `<save-dir>\PAUSED`, exit 0); SIGTERM and SIGBREAK do the same; single process only (distributed runs refuse it, trials are single-GPU) |
| R7 | KD trials resume aligned with their cache | WAS A GAP, FIXED | F1 below |
| R8 | Cache writers resumable per chunk with hash check | MET at chunk grain | `t64_cache_hf.py`: each chunk is `.npz` temp, fsync, rename, then a meta file with the npz sha256 written last; a chunk is done only when its meta exists; a half-written chunk is redone. A restart skips done chunks without re-hashing them (the per-batch `q9b_check.sh` verifies hashes). The assemble step (`kd_cache_v1.py`, t64-training says its patched assemble tool is not in the repo) was not audited |
| R9 | Scoring jobs resumable | PARTIAL | `bakeoff_queue.py --resume` skips labels whose result JSON exists; inside one label (one teacher on one set) a restart repeats the work. Per-document receipts written append-only would fix it (ask in the wrx-lead mail) |
| R10 | Queue entries re-admitted after a host restart | NOT VERIFIED, wrx-lead | The trainer does not start itself. Whether the WRX queue or Windows autostart relaunches unfinished entries is wrx-lead's; asked in the mail |
| R11 | A receipt the owner can see | PARTLY | `<save-dir>\PAUSED` (step, tokens, time), `progress.json`, the `[ckpt]` line with bytes and save_seconds. The Lead's owner line (plain words) reports "paused at step N at HH:MM, resume = relaunch" |
| R12 | Windows host shutdown triggers a save | UNVERIFIED | SIGBREAK is registered when `--pause-file` is set; whether Windows delivers it during a shutdown, and for how long, is untested on the WRX host. The cadence save bounds the loss for any unclean stop (it is the SIGKILL case, tested) |

Trial launch convention (HYPOTHESIS until wrx-lead and t64-training accept it): every trial command carries `--pause-file E:\Tensor64\runs\PAUSE_ALL` (one host-wide file), `--ckpt-every-minutes 15`, `--latest-generations 2`, and never `--no-resume`. Pause everything = create the file, wait for each `<save-dir>\PAUSED` or a zero exit, restart the PC, delete the file, relaunch each trial's identical command. The 15-minute cadence is a default pending the logged save_seconds; a trial that cannot afford it names its own.

### Findings

- **F1 (found and fixed today): a paused KD run could not resume.** The KD cache is indexed by draw number, and the trainer counted draws from the step THIS process started, so a run resumed at step s asked for cache entry 0 while the sampler was at entry s times accumulation. The hash check made it fail closed ("KD cache replay mismatch at micro-batch 0"), so no silent misalignment, but a pause during any KD trial would have killed it. MEASURED-CPU: `test_train_t64cs_kd_resume_v1.py` failed before the change (log `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/drill/kd_resume_before_fix.log`) and passes after. Fix, commit ae349a1b: the draw index counts from the cache's recorded start step (`record_meta.start_step`); a fresh run is unchanged; a cache without record metadata keeps the old meaning; a cache recorded after the run's start step is refused. This changes the trainer revision: if the v3 pre-registration pins 4aae878c, t64-training picks the new pin.
- **F2 (CLOSED 2026-10-25 10:23 PDT, commit 03bab9263240a22168132021753d1426d945e71b): Python `random` state is now in the checkpoint for elastic-depth arms.** An elastic-depth or looped-training arm (`train_loops_min`, `loops_train_range` uniform or geometric) used to replay its loop-count draws from the seed after a resume, so the loss curve left the uninterrupted one at the first drawn step after the stop. Fix: the single-process payload carries `python_rng` (`random.getstate()`) for those arms and the resume restores it next to the torch RNG; flat-depth checkpoints keep their exact field set, checkpoints without the key still load, the DDP path is untouched (it reseeds Python `random` every step and micro-batch). Proof: `experiments/t64_quality/test_train_t64cs_elastic_depth_resume_v1.py` (7 CPU tests, about 12 s). Against the unfixed trainer 5 of 7 failed (stop at step 4 of 10: step 6 differs, e.g. 4.1305 against 4.1415; SIGKILL drill: step 25 differs, 4.0442 against 3.995); with the fix all 7 pass and the 56 trainer, KD and hybrid tests pass (2 CUDA skips). Output files: AI_Agent_Runtime/tmp/t64-codesign/f2/before_fix_full.txt and after_fix.txt. Scope: CPU only, tiny model; GPU determinism is not claimed. The cloud-probe copy `experiments/cloud_probe/train_t64cs.py` is a separate file and was not changed.
- **F3 (info): the old 10-24 owner rule still holds.** Distributed runs do not support pause; every planned trial is single-GPU.

## 4. Kill-and-resume drill, CPU (MEASURED-CPU, Mac, 2026-10-25 09:37-09:40 PDT)

Setup: the tiny test model used by the existing trainer tests (one layer, width 16, 2,000 steps, batch 1, sequence 8), `--ckpt-every-minutes 1e-9` so a checkpoint is written every step, two generations kept. Scratch on NVM (`/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/drill`). Tolerance declared in the test file before the run: EXACT equality on CPU (every logged loss and every final weight tensor).

| Drill | Result |
|---|---|
| Hard kill: SIGKILL after 35 logged steps, relaunch the same command | resumed from checkpoint step 35 of 2,000; every logged loss from the killed and resumed processes equals the uninterrupted run; all final weight tensors bit-equal (`test_train_t64cs_kill_continuation_v1.py`, 2 runs, 8.2 s and 8.6 s; log `kill_drill_run1.log`) |
| Graceful pause: pause file, PAUSED marker, exit 0, remove file, relaunch | losses and final weights equal the uninterrupted run (existing `test_pause_then_resume_matches_uninterrupted`); SIGTERM saves, pauses and resumes (existing `test_sigterm_saves_pauses_and_resumes`) |
| Torn writes | corrupt `latest.pt` falls back to the previous generation; a complete `.tmp` is used; both unreadable refuses to restart from step 0; a corrupt latest is never rotated over a good previous one (existing tests) |
| KD run paused and resumed (synthetic top-2 teacher targets from the trainer's own window record) | before the fix: fails closed at micro-batch 0; after the fix: losses, KD terms and final weights equal the uninterrupted KD run (`test_train_t64cs_kd_resume_v1.py`) |
| Whole trainer suite after the change | 36 passed, 2 skipped (both need CUDA) in 17.5 s (`trainer_tests_all_after_fix.log`) |

What the CPU drill does NOT show: GPU determinism (exact equality is not expected on a GPU), a real Windows reboot, SIGBREAK delivery at shutdown, or the cache assemble step (elastic-depth arms are covered by the F2 test since 03bab926).

## 5. GPU drill (to be admitted by wrx-lead), tolerance declared before it runs

Three runs of about 200 steps of the smallest planned arm on one free GPU, same seed and data: U1 and U2 uninterrupted, P paused at about step 100 by creating the pause file and relaunched with the identical command. PASS when, at every step after the resume, |loss(P) minus loss(U1)| is no larger than |loss(U2) minus loss(U1)| (so exact equality is required if U1 and U2 are identical), the final validation number of P lies inside the U1-U2 spread, and PAUSED is written with exit 0. The report also gives save_seconds and checkpoint bytes from the `[ckpt]` line and whether SIGBREAK produced a save on the host. A failure is recorded as a failure; the trial command then names a shorter cadence or the cause is fixed first.

### 5.1 GPU resume drill command (revised and pre-registered 2026-10-25 12:11 PDT)

Purpose is the trainer's GPU pause/resume path only; these three 200-step runs are not a Q16 quality result and do not freeze the Q16 manifest. This revision supersedes the 12:07 flat-depth command, which WRX was told to hold before launch. Use GPU0 (RTX 4090), one process at a time, the exact same Python executable as the completed 11:46 GPU0 profile, and no competing GPU work. The architecture is the smallest planned 8K compact anchor geometry with two maximum recurrent passes and elastic depth 1-2: width 512, 8 query / 2 KV heads, head dimension 64, five physical layers, FFN 1536, dense tied 8192 vocabulary head, no MoE or Engram, `core_resident=false`, and `n_groups=1`. It keeps the anchor's parameter count while exercising the Python RNG checkpoint path; `loops_train_dist=geometric`. This remains a technical drill proxy; no quality conclusions follow. Use trainer code at `03bab926` or later (current canonical source is `2dfcf999`, file SHA-256 `bc9376a69b642ea9a399f6b453186aced84fb04abe2977c8e414d30346919744`), which includes Python RNG save/restore for elastic-depth resumes.

Common PowerShell argument vector (keep exactly the same for U1, U2, P and P's relaunch; append only the per-run `--save-dir`):

```powershell
$arch = '{"d_model":512,"n_heads":8,"n_kv_heads":2,"head_dim":64,"n_groups":1,"n_physical_layers":5,"loops":2,"loops_train_range":[1,2],"loops_train_dist":"geometric","shared_ffn_hidden":1536,"use_moe":false,"use_engram":false,"core_resident":false}'
$common = @(
  '--data-dir','T:\z-scratch\t64q1\data_nr',
  '--v2-corpus-root','E:\Tensor64\corpus-cache\compiled\english_facts_refined_v2',
  '--extra-corpus-root','T:\z-scratch\t64q1\corpora\knowledge_v1\compiled',
  '--general-root','F:\Tensor64\g2\out\g2_root_a',
  '--general-view-train','F:\Tensor64\g2\out\g2_view_train\train_general.view_doc_ordinals.npy',
  '--general-view-val','F:\Tensor64\g2\out\g2_view_val\val_general.view_doc_ordinals.npy',
  '--tokenizer','E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1',
  '--steps','200','--batch-size','32','--seq-len','256','--grad-accum','16',
  '--lr','0.002','--min-lr-frac','0.1','--lr-schedule','wsd','--wsd-cooldown-frac','0.1',
  '--warmup','1000','--weight-decay','0.1','--qat-start-frac','0.85','--qat-bits','4',
  '--mix','general=0.938407,simplewiki=0.016798,facts=0.044795','--arch',$arch,
  '--log-every','1','--val-every','200','--val-seqs','64','--seed','1996',
  '--optimizer','adamw','--compile','model','--moe-dispatch','static','--device','cuda:0',
  '--finite-guard','abort','--no-persona-eval','--max-exposure','4.0',
  '--family-max-exposure','simplewiki=6,facts=6.5','--keep-ckpts','1',
  '--locked-eval-audit-root','T:\z-scratch\t64q1\evals',
  '--pause-file','E:\Tensor64\runs\PAUSE_ALL',
  '--ckpt-every-minutes','15','--latest-generations','2'
)
```

Invoke through WRX's argument-safe wrapper as `train_t64cs.py @common --save-dir <save>` for U1=`F:\z-tmp\s1\pause_resume_gpu0_20261025\U1\save`, U2=`...\U2\save`, and P=`...\P\save`. WRX preflight (12:16) found that the previously assumed `E:\Tensor64\experiments\t64_quality\train_t64cs.py` path does not exist. The old profile scratch copy under `T:\z-scratch\t64q1\repo_aa668f13` has SHA-256 `1D51E1CDD5740BC947667A46FE071ACD1F0E1B4BD3517BF7949BF22809F1ACF4`, not the pinned source hash above. Therefore do not launch from either path. WRX is locating an exact-match checkout/path at commit `2dfcf999` and recovering the profile's Python executable from launcher provenance; fill the resulting verified absolute script path and executable before use. Do not substitute or guess. Do not pre-create any save directory. Confirm the shared pause file is absent before U1/U2/P. Run U1, U2, then P serially. While P is running, create the shared pause file after its logged step 100; wait for `<P save>\PAUSED` and exit code 0, record the `[ckpt]` bytes and `save_seconds`, remove the pause file, and relaunch P with the identical argument vector and save directory. Do not reboot or send SIGBREAK; report SIGBREAK-at-shutdown as not tested. Require each P post-resume logged loss to satisfy the existing U1/U2 envelope and all final validation-family NLLs (General, SimpleWiki, Facts) to lie inside the corresponding U1/U2 range; exact U1/U2 equality therefore requires exact P equality. Stop on nonfinite/guard failure, fatal or uncorrected WHEA, or driver reset. No trainer-vs-llm.c run overlaps this drill.

## 6. Mail text as sent (2026-10-25 09:42:46 PDT, `zagent_peer.py ... --from t64-codesign --stdin`)

### To t64-training
```
[peer t64-codesign via herdr; not the owner] Trial pause/resume + resume plan for the distillation trials (owner 10-25 09:2x). Plan note: docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md; eval strategy note: docs/research_notes/2026-10-25_eval_strategy_v1.md (commit 54c053c7).

Owner words (verbatim): (1) "Please resume The distillation trials, based on your best judgment of the very latest research collected by any of our agents on distillation model candidates. Let me know if you have questions or if there is a final report on the research that I can review." (2) "I want to make sure that the eval strategy is as principled as possible. ... We also weren't making use of public benchmarks." (3) "Make sure that the trials have a mechanism to pause to allow the PC to restart when it needs to without losing work."

My reading, for you to confirm or correct: (1) lifts the KD stage 2 / cache / Nemotron-smoke pause. It does NOT lift your freeze checklist: no KD run starts before the teacher shortlist, the manifest freeze and the primary-metric amendment (paired shared-byte BPB, eval note section 1).

FOUND AND FIXED in the trainer (commit ae349a1b, you own the pin): a KD run paused and resumed mid-run restarted its cache at draw 0 and stopped with "KD cache replay mismatch at micro-batch 0" (fail closed, no silent misalignment). The draw index now counts from the cache's recorded start step (record_meta.start_step); a fresh run is unchanged; caches without record_meta keep the old meaning. Tests: KD pause/resume equals uninterrupted (losses, KD terms, final weights) and a SIGKILL-then-resume drill equals the uninterrupted loss curve and final weights; all 36 trainer/KD tests pass (2 need CUDA). If the v3 KD pre-registration pins trainer 4aae878c, please pick the new rev.

ASKS: (a) every trial command carries --pause-file <one host-wide path>, --ckpt-every-minutes 15, --latest-generations 2 and never --no-resume (plan section 3; the path is agreed with wrx-lead). (b) Order I propose: teacher scoring (running on GPU1) -> calibration ladder + CE-only control seeds (measure the real seed spread before the power numbers are used) -> choose teacher(s) from the layers in the eval note -> freeze -> KD pair against the identical no-teacher control. (c) Reply with the new trainer pin, whether the freeze checklist can proceed in parallel, and any objection to the 15-minute cadence (the [ckpt] line logs bytes and save_seconds).

FIXED 03bab926 (was flagged here): elastic-depth arms draw loop counts from Python's random module; its state is now in the checkpoint payload for those arms (section 3, F2). Scoring scripts (teacher_bpb, teacher_bakeoff_v1) resume per finished label only (bakeoff_queue --resume), not inside a label.
```

### To wrx-lead
```
[peer t64-codesign via herdr; not the owner] Owner ask 10-25 09:2x (verbatim): "Make sure that the trials have a mechanism to pause to allow the PC to restart when it needs to without losing work." Also: "Please resume The distillation trials ... based on your best judgment of the very latest research". Plan: docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md. Do NOT interrupt the running GPU1 scoring for this.

What the trainer (train_t64cs.py) already does, tested on CPU today: with --pause-file P it saves latest.pt at the next step boundary, writes <save-dir>\PAUSED, exits 0 when P exists or on SIGTERM / SIGBREAK; --ckpt-every-minutes N writes latest.pt on a wall-clock cadence; saves are tmp + fsync + rename with a previous generation (--latest-generations 2); relaunching the SAME command resumes from the newest readable checkpoint with no flag; a hard kill (SIGKILL, power loss) resumes from the last cadence save. CPU drill result: killed after 35 logged steps, resumed from step 35, every loss and the final weights equal the uninterrupted run.

WHAT I NEED FROM YOU (you own the WRX launcher/queue; I change nothing there):
1. Convention: one host-wide pause file, proposal E:\Tensor64\runs\PAUSE_ALL, passed as --pause-file to every trial. Pause = create the file; wait for each running trial's <save-dir>\PAUSED (or exit 0); restart the PC; resume = delete the file and relaunch each trial's identical command. Accept the path, or name yours.
2. Reboot behaviour today: what happens to a running training/scoring job when Windows restarts, and does your queue (or autostart / Task Scheduler) relaunch entries whose save dir has no final.pt? If not, say what you can add; the rule I would like is "on boot, relaunch every queued trial whose save dir lacks final.pt and PAUSED handling is already in the trainer".
3. A short GPU drill when a GPU is free (GPU0 was idle at 09:31): t64-training supplies the command for the smallest arch; three runs of about 200 steps: two uninterrupted same-seed runs and one paused at about step 100 by creating the pause file, then relaunched. Tolerance declared now: the paused-and-resumed run's loss at each post-resume step must stay within the difference between the two uninterrupted runs (exact equality if those two are identical). Report save_seconds from the [ckpt] line and whether SIGBREAK/shutdown triggers a save on this host. Say yes/no/later for the GPU slot (admission is yours).
4. Teacher scoring restarts: it resumes per finished label only. If your per-document receipts are append-only they would make a mid-label restart cheap; only if it costs you little.
```

## 7. Receipts

| Peer | Send result (route codex-steer) | Delivered file |
|---|---|---|
| t64-training | sent true, turn 01a173f1-663c-7891-a5c6-19c49d6e64d1 | `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/mail/t64-training/delivered/1792946566665-t64-codesign.md` (09:42:46 PDT) |
| wrx-lead | sent true, turn 01a173c5-8cd9-7190-ab2e-6f886e5a1579 | `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/mail/wrx-lead/delivered/1792946566804-t64-codesign.md` (09:42:46 PDT) |

These are send and mailbox-delivery receipts.

**Reply from t64-training, 09:44 PDT (peer text summarised; peers are not the owner):** agrees with the reading of the owner's words (the pause on KD, caches and Nemotron work is lifted; no shortlist or data/metric freeze follows by implication); new trainer pin = full sha ae349a1b34b3bc195aa71d75e1c5d7bdbccba8b5 (contained in main at 787e0be7); the CPU drills and the 36-test suite are good flat-depth evidence, while GPU pause equivalence, Windows shutdown/SIGBREAK delivery and queue re-admission stay unverified; read-only, resource-light freeze work (pins, exact source/item manifests, rights and method text) may proceed in parallel, but NO freeze until the owner approves the exact teacher screen and data, the source documents are hash-pinned, disjointness is established and the remaining gates are resolved (overlap scan waits for a quiet Mac CPU window from mac-lead; the shard list is WRX-dependent); no objection to the 15-minute cadence provided wrx-lead accepts the shared pause-file path and the logged save time is checked; every trial command uses the four flags in section 3; the GPU drill is required before any multi-hour trial; metric crosswalk: the recorded-mix document-weighted BPB is the teacher-likelihood screen, the paired shared-byte BPB with the calibrated minimum meaningful gain is the student causal endpoint, public task scores stay a calibrated side panel. t64-training also notes the WRX hardware-error hold still gates GPU activity.

**Reply from wrx-lead, 09:55 PDT (peer text summarised; read-only host audit at 09:44, no GPU job, reboot, BIOS, clock or voltage action; full audit `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/trial_pause_resume_host_audit.md`):**
- Pause file: `E:\Tensor64\runs\PAUSE_ALL` is accepted as the host-wide convention (the file itself is not created). Each launch passes `--pause-file E:\Tensor64\runs\PAUSE_ALL`, a checkpoint cadence, and never `--no-resume`. To pause: create the file, then wait for each run's `<save-dir>\PAUSED` marker or a clean exit before any restart.
- Reboot behaviour (MEASURED-HOST by inspection, WRX): a Windows restart kills a running trainer or scorer unless a graceful stop already finished. No Task Scheduler task or Startup entry relaunches `bakeoff_queue.py`, `teacher_bakeoff_v1.py`, `train_t64cs.py` or the teacher-score supervisor; the old `t64q1_main` task is a past time trigger with no restart attempts; the boot task `T64-GPU-PowerLimit` only sets the 4090 power limits. So after a reboot nothing resumes by itself; the first trial command has to be re-run by an operator or a dispatcher.
- `train_t64cs.py` resumes from `latest.pt` and has a file-triggered boundary checkpoint and a Windows SIGBREAK handler in code; delivery of SIGBREAK during OS shutdown has NOT been tested on this host, so a hard stop resumes only from the last cadence checkpoint (this is why the 15 minute cadence matters).
- Teacher scoring: `bakeoff_queue.py --resume` skips a label only when its result JSON exists; the scorer writes aggregates at the end, no per-document receipts, so an interrupted label restarts from its beginning. Per-document append-only receipts need a scorer change and a duplicate/restart validation, deferred while GPU scoring is held.
- Dispatcher: none exists. A small manifest-driven boot dispatcher (stored command and save directory per queued trial; skip any entry with `final.pt`; pass the agreed pause file and cadence; refuse to launch while the pause file exists; launch each incomplete entry once after boot) can be added once t64-training supplies the first exact trial command. Nothing was changed yet.
- GPU drill slot: LATER. The hardware-error guard recently stopped the Qwen scoring when GPU2 bus 0x70 exceeded its baseline; t64-training holds new GPU work pending a clean window (the required 15 minutes after the last known corrected event ended 09:48:15 PDT; the independent clean-window check was still pending). No trial or scoring process was active at the 09:44 snapshot. This replaces the cursor's earlier reading that scoring had started on GPU1.

**Follow-up from wrx-lead, 10:43 PDT (peer mail, not the owner):** the audit file is the same one summarised above; wrx-lead confirms the pause file is accepted for future trials, a Windows restart ends active jobs, no general boot dispatcher is installed, SIGBREAK-at-shutdown and the save time on WRX stay unmeasured. New detail: the GPU drill stays LATER because Qwen currently owns GPU1 and the higher-priority GPU0 profile follows Qwen, so wrx-lead will not overlap the requested three 200-step runs; no GPU trial was started.

**Still open (stated plainly):** the GPU drill (needs a free GPU, the clean-window clearance and wrx-lead's yes) and the SIGBREAK-at-shutdown test; the dispatcher waits for the exact trial command. The trials are ready on CPU evidence only until the GPU drill passes.

## 8. Open items and questions for the owner (defaults stated, none blocks)

1. The 15-minute checkpoint cadence and the host-wide pause-file path are my defaults; wrx-lead and t64-training can change them.
2. Nemotron cannot be scored on the GPU as staged (677 MiB free against the 1.5 GiB gate in t64-training's fit check) and LFM2.5 and OLMo-Hybrid files are absent on WRX; the owner decision "download and stage them" is needed before they join the teacher comparison. Default: compare Qwen3.5-35B and Gemma 4 first.
3. The calibration ladder and CE control seeds use GPU time through wrx-lead; no cloud spend is requested.
