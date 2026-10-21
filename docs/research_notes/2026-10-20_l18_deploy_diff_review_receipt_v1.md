# L18 deploy diff review receipt: b2a6af9 (NorMuon flag), 2026-10-20

Task: `docs/research_notes/2026-10-20_task_l18_deploy_diff_review_v1.md` (zd 20261020-223612-33a4). Reviewer: Claude Opus 5.5 (zd worker). Evidence class: **MEASURED-HOST-CPU** (Mac Pro, `/opt/anaconda3/bin/python3`, torch 2.3.1). No GPU, no WRX80, no trainer/queue/model edits.

**Verdict: do not deploy NorMuon rows that can resume until finding 1 is fixed.** AdamW default and the queue argv are clean (bit-identical). The fix is one line, and it is proven sufficient on CPU.

Evidence (scripts and raw outputs): `docs/research_notes/data/2026-10-20_l18_deploy_diff_review_v1/`. The old trainer and queue were taken from `git show b2a6af9~1:...` and run in-process with `run_trainer.py`; `drive.sh` holds the exact CLI runs.
New test: `experiments/t64_quality/test_l18_resume_lr_review_v1.py` (2 pass, 2 `expectedFailure` that document finding 1; an unexpected pass is reported as a failure, so drop the markers with the fix).

## Findings (ranked)

1. **HIGH: a resumed `--optimizer normuon` run freezes the LR at its checkpoint value for the rest of training.** `train_t64cs.py:405` caches `self.param_groups = matrix.param_groups + adamw.param_groups` once. `torch.optim.Optimizer.load_state_dict` (trainer `:881`) replaces each inner optimizer's group dicts with new ones. From then on the schedule loop at `:925-926` writes `lr` into dead dicts. Both inner optimizers keep the LR from the step they were saved at: no further warmup and no cosine/WSD decay. The logged `lr` still shows the schedule, which hides the problem.
   - Failing input (CLI, `drive.sh` `q2_*`): a tiny dense + Engram v2 config, `--steps 6 --warmup 2 --ckpt-every 3`, resumed from the step-3 `latest.pt`.
     - AdamW resume is bit-identical: 0/33 tensors differ, losses at steps 4-6 match.
     - NorMuon resume: 29/33 tensors differ. Losses at steps 4-6 are 9.0/8.9667/8.9592 uninterrupted vs 9.0/8.9649/8.9408 resumed, with identical logged LR.
   - Root cause (`compare_out.json` `root_cause`): before the load, `bundle.param_groups[0] is matrix.param_groups[0]` is True; after it, False. Setting LR 1e-5 through the bundle leaves the inner LR at the saved 7e-4 for the matrix group and for all 3 AdamW groups.
   - On WRX80 this applies to every preempted or restarted normuon queue row with `ckpt_every` 1000: the rest of the run trains at a constant LR.
   - Fix: `param_groups = property(lambda s: s.matrix.param_groups + s.adamw.param_groups)` in `_OptimizerBundle`. With that patch applied in-process (`fix_and_vacuous.py`), the NorMuon resume is bit-identical (0 tensors differ) and all 4 review tests pass.
2. **MEDIUM (test gap): the existing "state round-trips" checks are vacuous.** These are `test_optimizer_normuon_v1.py:48-52` and `test_optimizer_normuon_archs_v1.py:49-63`. They compare the loss computed *before* the post-load step, and that loss depends only on the weights. In `fix_and_vacuous_out.json`, the check passes with no `load_state_dict` at all (`existing_check_passes_with_state_discarded: true`). They also never change the LR after loading, so they could not catch finding 1. The new `_resume_matches` test compares parameters after a mid-schedule resume through the trainer's own LR loop.
3. **LOW: resume hyperparameters and cross-kind errors.**
   - After the fix, `load_state_dict` restores the saved group dicts, including `lr_mult`. A resume that changes `--muon-lr-mult` is therefore silently ignored. The same already holds for `--engram-lr-mult` under AdamW, so this is pre-existing behavior. This is inferred from torch `load_state_dict` semantics, which the root-cause run showed restoring saved group values.
   - Neither the optimizer kind nor `muon_lr_mult` is in the checkpoint payload or the DDP/v2 contract (`run_meta.json` `args` does record them).
   - Cross-kind resume does fail loudly, but with a bare `KeyError: 'adamw'` (AdamW ckpt into normuon) or `KeyError: 'param_groups'` (normuon ckpt into AdamW), raised after the model loads and before step 0. A muon ckpt loaded into NorMuon would load and then `KeyError` at the first step (`second_momentum_buffer`); this was not run because Muon is absent on torch 2.3.1.
   - Suggestion: save `optimizer_kind` in the payload and compare it on resume.

## Answers to the task questions

1. **AdamW bit-identity vs b2a6af9~1: yes.** CPU, `--compile off`, 5 steps through the full trainer CLI, QAT on from step 3. On both the dense + Engram v2 config (33 tensors) and the MoE config (4 experts, top-1, `prev_token_early`, `moe_telemetry`; 41 tensors), every one of these is equal: all `model_state_dict` tensors (`torch.equal`), the `latest.pt` optimizer state, sampler and torch RNG state, and every `progress.jsonl` record. The records include all `last_stats`/`stats_for_log` fields (router, MoE telemetry, Engram v2) and val NLL, excluding only `tok_s` and `time`. Source: `compare_out.json` `q1_*`.
2. **Resume:**
   - An AdamW checkpoint resumes bit-identically.
   - A NorMuon checkpoint loads, and the next-step loss matches. After that it diverges because of finding 1, so it is **not** a correct continuation.
   - Cross-kind loads fail loudly in both directions (finding 3).
3. **`_NorMuon` and bundle:**
   - LR and `lr_mult`: the per-group LR comes from the trainer loop, and it is broken after resume (finding 1); fresh runs are correct (logged LR matches; group printout `decay_2d/decay_other/no_decay/engram` lines up with bundle order).
   - Weight decay: `p.mul_(1 - lr*wd)` uses the group LR, so the decay scales with `muon_lr_mult`. The matrix group's `weight_decay` comes from `param_groups` (the CLI value).
   - Gradient clipping: `clip_grad_norm_(model.parameters())` runs before `opt.step()`, so it covers both inner optimizers.
   - QAT: fake-quant acts only in the forward pass, so NorMuon updates the fp32 master weights. Runs with QAT on from step 3 trained with finite loss.
   - Fused AdamW: on CUDA, `fused=True` goes only to the inner AdamW. This was not exercised, because torch 2.3.1 has no fused AdamW on CPU.
   - `foreach`/`capturable`/compile: neither optimizer is compiled; only the model is. `foreach` and `capturable` are left at their defaults. `StepProfiler` monkeypatches `opt.step` on the bundle instance, which works on a plain object.
   - torch 2.3.1: `--optimizer muon` reaches `torch.optim.Muon` and fails with `AttributeError: module 'torch.optim' has no attribute 'Muon'` at `build_optimizer` (`q3_muon_231`). The queue rejects `optimizer: muon` at append time and never imports torch (`queue_argv_out.json`), so muon cannot be reached through the queue. torch 2.14.1 / `torch.optim.Muon` behavior was **not verified** (not on this host).
   - Upstream fidelity: the NS coefficients (3.4445, -4.775, 2.0315), the per-row second moment shaped `[rows, 1]`, and the norm-restore step match my reading of NorMuon. A line-by-line comparison against `zichongli5/NorMuon` was **not done**: WebFetch was denied in this session, and there is no local copy. The L18c pilot remains the empirical check.
4. **Queue:**
   - `optimizer: normuon` is accepted only with `compile` set to something other than off.
   - `muon_lr_mult` requires normuon and must be > 0. `muon`, an empty string, and `compile: off` are all rejected.
   - Rows without the keys produce byte-identical argv to b2a6af9~1 across 6 representative train dicts (plain, `steps`, compile model, compile block plus mode, WSD/engram/seed/telemetry, extra roots plus ckpt steps).
   - An explicit `optimizer: adamw` is accepted without `compile` and emits the same argv as the old default. That is harmless, but it is a small exception to "only accepted with compile".

## Checks run

- `pytest experiments/t64_quality/test_l18_resume_lr_review_v1.py test_optimizer_normuon_v1.py test_optimizer_normuon_archs_v1.py`: 10 passed, 2 xfailed (3.97 s).
- `scripts/check_upstream_main_only.sh`: ok.
