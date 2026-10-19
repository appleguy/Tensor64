# Luna task: DPO path for IF (pass@k diagnostic, on-policy pair miner, DPO trainer, queue job kind) (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Lead (Herdr pane `w1:p5`, name t64-lead). Why: the merged IF-lever
review (ledger 2026-10-19 13:55, ULTRA_DECISION_LEDGER.md) adopts DPO as the next IF lever, and the repo has no DPO code.
Build and test it now so the arms can run as soon as wave31 is graded. Mac only for builds/tests; WRX80 read-only (copying files).
No GPU use: the Lead schedules the GPU mining and DPO runs.

## Inputs
- Repo `/Volumes/NVM/AI Coding Projects/Tensor64` (main). SFT trainer `experiments/t64_quality/train_sft_v5_from_base_v1.py` (follow its
  checkpoint/receipt/QAT/data-verification conventions), queue `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`
  (`sft_command`, `SFT_JOBS`, `run_dir`), IF eval `eval_ifeval_lite_v1.py` + `ifeval_lite_v1.py`, grader `ifeval_bootstrap_ci_v1.py`,
  constraint tooling `experiments/t64_quality/if_constraints_v1/` (`build.py` generator, `verify.py` incl. `score_constraints`,
  `Decontaminator`, `_is_exact_one_failure`, `student_tokens.py`).
- Existing receipts + generations (5 seeds) for L97g/i/j/k/l and the L231/L255 bases: `/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_ci_20261019/`
  (lite) and the ext copies from `2026-10-19_ifeval_ext_runs_receipt_v1.md` (paths in that receipt).
- Teacher pairs: `/Volumes/NVM/Tensor64-Private/working/if-constraints-v1/ifc1_artemis_v1/verified/dpo_pairs.jsonl` (15,190).
- SFT corpora: how `data_sft_english_screened_ifc1_c96` was built (`0a9927d`; chat format, system prompt dropped, 96-token cap by
  dropping not truncating). The DPO data format must use the SAME chat template and tokenization as that SFT corpus.
- Instruct venv for lingua: `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/.venv/bin/python3`; tests with
  `/opt/anaconda3/bin/python3 -m pytest -q` from the repo root (no -I).

## Steps
1. pass@k diagnostic (no new runs): `experiments/t64_quality/ifeval_passk_v1.py`. For each arm and fixture (lite, ext, pooled): mean
   prompt-strict pass@1 over seeds, pass@5 (a prompt counts if any of its 5 seeds passes prompt-strict), the ratio, and the same for
   instruction-strict; prompt-bootstrap 95% CIs (reuse the grader's bootstrap; 10,000 resamples, seed 20261019). Re-scoring must
   reproduce each receipt exactly (abort on mismatch). Write `docs/research_notes/2026-10-19_ifeval_passk_v1.md` (tables only).
2. On-policy pair miner `experiments/t64_quality/dpo_onpolicy_mine_v1.py`:
   - Prompts: a fresh generator seed (not 1996, not the ifc1/ifc2 seeds), N (default 10,000) prompts, mix of 1/2/3-constraint like
     ifc2 (16:16:8), ids prefixed `DPO1-`, disjoint from ifc1+ifc2 ids AND user texts, decontaminated with `Decontaminator` against all
     541 official IFEval prompts. Record the generator seed, counts and SHA256s.
   - Sampling from a student checkpoint (CLI path + sha256 check against its receipt), same chat template as the SFT corpus, k
     (default 8) samples per prompt, temperature 0.9, top-p 0.95, max 96 new tokens, batch generation, `--device cuda|mps|cpu`.
   - Score each sample with the verifier (`score_constraints`) and the same policy filters as `verify.py` (`response_policy_reason`).
   - Pairs: per prompt with >= 1 pass and >= 1 exactly-one-constraint fail (`_is_exact_one_failure`), chosen = a pass and rejected = a
     fail with the closest student-token length (within 15%; skip the prompt if none), ties broken by the highest mean log-prob among
     the fails; at most 2 pairs per prompt (distinct samples). Samples without clean EOS before the cap are never chosen.
   - Outputs: pairs jsonl (prompt, chosen, rejected, ids, lengths, constraint results, sampling seed), all-samples jsonl, stats JSON
     (pass@1 and pass@k per constraint count, pair yield, length stats).
3. DPO trainer `experiments/t64_quality/train_dpo_v1_from_sft_v1.py`: policy = SFT checkpoint (sha256 verified against its receipt),
   reference = a frozen copy of the same weights; loss = standard DPO on summed response-token log-probs (prompt tokens masked), with
   the same QAT/fake-quant path and bits as the SFT trainer. CLI: `--pairs` (jsonl + pinned sha256), `--beta` (default 0.1), `--lr`
   (default 5e-6), `--epochs` (<= 1.0 default 1.0), `--batch-size`, `--warmup`, `--ckpt-every-frac 0.25`, `--seed 1996`, `--max-new 96`.
   Log every N steps: loss, reward margin, reward accuracy, chosen/rejected log-prob, policy-vs-reference KL estimate on the chosen
   responses. Save `final.pt` + quarter-epoch checkpoints + `receipt.json` in the SFT trainer's schema (checkpoint_sha256 etc.) so the
   queue's eval rows work on it unchanged.
   - Converter `dpo_pairs_from_teacher_v1.py`: the 15,190 teacher pairs -> the same pairs format (student tokenizer, 96-token cap by
     dropping, same chat template), with counts of dropped rows by reason.
4. Queue job kind `dpo` (like `sft`): `{"dpo": {"base": <SFT job id>, "pairs": <path>, "pairs_sha256": ..., "beta": ..., "lr": ...,
   "epochs": ...}}` -> `dpo_command` mirroring `sft_command` (base checkpoint sha check), registered so `eval_variant`/`factual_eval`
   rows can depend on a dpo job. Tests in the queue's test file style. Do NOT deploy to WRX80 and do not touch running queue state:
   the Lead deploys while no chain is mid-run.
5. CPU smokes on the Mac: copy (read-only scp from WRX80) the L97k final.pt + receipt to
   `/Volumes/NVM/Tensor64-Private/working/t64q1/dpo_smoke_20261019/`; run the miner with N=50, k=4 on CPU or MPS (report samples/s);
   run the trainer for 20 steps on the smoke pairs and on 200 converted teacher pairs; show the loss falling and the reward accuracy
   above 0.5 on the training pairs; checkpoint/receipt sha round-trip.
6. Tests: unit tests for pair selection (synthetic samples with known pass/fail and lengths), the DPO loss (known values on a tiny
   model, reference = policy gives loss log 2), prompt masking, the converter's drop rules, and the queue job kind. Commit only your
   files (`git pull --rebase --autostash`, commit, push). Never commit anything under Tensor64-Private.

## Never touch
- Running WRX80 jobs, GPUs, the queue state files, or any wave JSON; the IF checkers' semantics and fixtures; other agents'
  uncommitted files (e.g. `docs/research_notes/2026-10-18_data_lead_cursor.md`); nothing under `~`; no new hidden dirs. `nice -n 10`.

## Result and stop
Write `docs/research_notes/2026-10-19_dpo_path_receipt_v1.md`: commits, test counts, the pass@k table, miner smoke stats + samples/s,
trainer smoke curves (numbers), converter drop counts, and the exact queue JSON for one off-policy and one on-policy DPO arm
(placeholders for the base id). Commit + push. Finish by writing the zd result file this tab was given (that is your receipt; no
herdr message and no selector needed). On any failed check: stop and write the result file with state failed and the reason.
