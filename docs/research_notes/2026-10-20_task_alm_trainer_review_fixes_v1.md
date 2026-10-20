# Task: ALM trainer review fixes (from t64-codesign, 2026-10-20)

Repo `/Volumes/NVM/AI Coding Projects/Tensor64`, branch `main`. Mac CPU only: no GPU, no WRX80, no Qwen weights, no model
downloads. Files you may change: `experiments/teacher_transfer_v1/alm_self_distill.py`,
`experiments/teacher_transfer_v1/tests/test_alm_self_distill.py`, `experiments/teacher_transfer_v1/tests/test_alm_loss.py`,
`docs/research_notes/2026-10-19_teacher_transfer_gpu_run_sheet_v1.md`, `docs/research_notes/2026-10-19_teacher_transfer_alm_trainer_receipt_v1.md`.
Do not touch anything else (other agents share this checkout; commit with `git commit -- <paths>` only, never `git add -A`).

Context: review of `7ec6b4e` (receipt `2026-10-19_teacher_transfer_alm_trainer_receipt_v1.md`) found no loss/alignment bug but
these defects that could silently waste a 20-40 GPU-hour run. Fix each, smallest change:

1. **bf16 merge rounding (MAJOR).** `LoRALinear.forward` adds the LoRA delta unrounded; `export_merged` merges into the base
   weight dtype and the run sheet scores the export with `teacher_bpb.py --dtype bf16` (run sheet line ~87), so small learned
   deltas can round away. Fix: `export_merged` always merges and saves in fp32 (cast the student to fp32 before
   `save_pretrained`, whatever `--student-dtype` was), and records in the receipt JSON the fraction of LoRA-delta elements
   whose magnitude is below half a bf16 ulp of the corresponding base weight (`merge_bf16_lost_frac`). Run sheet: score the export with `--dtype fp32` as the
   primary number and `--dtype bf16` as a secondary row; if the two BPBs differ by more than 0.005, the teacher must be used in
   fp32 downstream (write that rule in the run sheet).
2. **Non-finite step guard (MAJOR).** `alm_self_distill.py` ~374: `clip_grad_norm_` then `opt.step()` with no finiteness check.
   Fix: if `gn` or the step loss is not finite, skip `opt.step()` (grads already zeroed next step), count it in
   `self.ctr.skipped_nonfinite`, log it, and raise after 3 consecutive skipped steps (no checkpoint written after a skip that
   leads to the raise). Include the counter in the receipt JSON.
3. **`use_cache=False`** on both the teacher and student forward calls (~343, 347), so HF does not build a KV/DeltaNet cache.
   Keep the call working for the test `TinyHF` model (accept and ignore the kwarg there if needed).
4. **Accumulation divisibility.** ~358: `accum = batch_windows // micro_batch` silently drops windows. Raise a clear
   `ValueError` at config time if `batch_windows % micro_batch != 0`.
5. **Resume ignores a changed LR.** ~402-404: after `load_state_dict`, set each param group's `base_lr` from the CURRENT cfg
   (`--lr` / `--embed-lr`) and log a line when it differs from the saved value; compare the rest of the saved cfg with the current
   one and log differing keys (do not fail).

Tests (CPU, `python3 -m pytest experiments/teacher_transfer_v1/tests -q`; all existing tests must still pass):
- non-finite: a step with an injected NaN loss/grad leaves every trainable parameter and the AdamW state unchanged and bumps
  the counter; 3 consecutive raise.
- divisibility: `batch_windows=64, micro_batch=12` raises.
- resume LR: train 2 steps at lr A, resume with lr B, the param group `base_lr` equals B.
- export: with a tiny model and a LoRA delta of known size, `merge_bf16_lost_frac` matches a hand count, and the saved weights
  are fp32. (`transformers` may not import on this Mac: test the merge/cast/stat function directly, not `save_pretrained`.)
- one loss test at realistic settings the suite lacks: `tau=100, gamma=0.1, debias=True` on the hand-built 2-tokenizer example
  with non-identical teacher/student logits, checked against the formula computed by hand in the test (this exercises the
  merged-group debias path that is currently untested).

Deliver: commits on `main` (pushed), a short "Addendum 2026-10-20: review fixes" section in the ALM receipt listing each fix,
the test result line, and anything you could not do. Stop and report instead of guessing if a fix needs the real Qwen3.5 stack.
