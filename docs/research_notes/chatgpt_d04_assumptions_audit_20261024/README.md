# ChatGPT assumptions-audit thread (queue B, d04), kept for the record

Source: zd task 20261024-144248-ea9e (6 turns, ended at the driver's cap, STATUS: CONTINUE), results in `state/zd/20261024-144248-ea9e/`. Proposal until each fact is re-read; dispositions are in `../2026-10-24_chatgpt_queue_b_disposition_v1.md` (section d04).

- `assumptions_audit_v1.md`: 25 assumptions, ranking, proposed pre-registration edits (read-only audit of the repo).
- `turn6_gradient_integrity_addendum.md`: the KD loss clamp finding (the one code defect). Turns 2-5 addenda (cross-tokenizer P1 witnesses, bounded event oracle) stay in the zd dir.
- `kd_loss_stable_tail_bucket_review.patch`: ChatGPT's review-only fix for `experiments/t64_quality/kd_loss_v1.py` (NOT applied; trainer owner is t64-training).
- `kd_loss_saturation_autograd_check.py`: my torch autograd check (usage: put the repo `kd_loss_v1.py` as `kd_loss_old.py` and the patched copy as `kd_loss_new.py` in one directory, run `python3 kd_loss_saturation_autograd_check.py <dir>`). Result 10-24: saturated student (logits 16,0; teacher top 0.8 / tail 0.2): old top-logit gradient 0.0, patched +0.2; unsaturated random case max gradient difference 9e-10; tail=0 case identical, no NaN.
- `test_drafts/`: the eight pytest drafts (42 passed, 2 expected failures when I ran them 10-24 with plain python3; they read repo code, write nothing).
