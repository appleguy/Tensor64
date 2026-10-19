# Luna task: speculative-draft acceptance replay on host (2026-10-19 16:15 PDT)

Delegate task (Codex gpt-6-luna high) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Why: the RSP INT4 kernel is unpack-bound, so verifying k tokens
per weight unpack (batch-k) is predicted to raise MMAC/s 1.3-2x (`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`).
That only helps single-stream decode if a cheap draft is accepted often. Measure acceptance before anyone builds it.

## Method (host CPU only, MEASURED-HOST label; greedy decoding, exact-match acceptance)
Model: L255 final checkpoint (find it via the ledger / queue specs; WRX80 `T:\z-scratch\t64q1\...`, read-only copy to
`/Volumes/NVM/Tensor64-Private/working/t64q1/specdec_20261019/`; verify SHA). Load with `experiments/t64_quality/t64cs_hybrid.py` at
its trained config incl. Engram v2. Prompts: 200 held-out prompts from the locked chat/factual eval sets used for MC600/free-form
(read-only) plus 100 held-out general-text continuations; 64 generated tokens each; record per-position target tokens.
Drafts (each proposes up to k = 1..8 tokens; acceptance = longest prefix matching the target model's greedy tokens):
1. prompt-lookup (n-gram match in prompt + generated text, n = 1..3);
2. Engram-only / n-gram draft: the model's own Engram table output through the head with the dense body skipped, if the module allows;
   otherwise a bigram/trigram count table built from the training sample the ledger names (state which);
3. early-loop self-draft: the same model run with loops = 1 and 2 (instead of 4) at draft time;
4. if any elastic-depth checkpoint exists (trained with train_loops_min / loops_train_range), repeat 3 on it and name it.
Report per draft: mean accepted tokens per verify step for k = 2, 4, 8; acceptance by position; split chat vs general text; draft
compute as a fraction of a full token (MAC ratio). Then plug into: ms/accepted token = (draft_ms + verify_ms(k)) / (1 + accepted),
using the batch-k cost model in the Pareto doc if it exists by then (`docs/research_notes/2026-10-19_capacity_candidates_pareto_v1.md`),
else state the formula with the SOL5 stage numbers and the frozen batch-k MMAC/s; mark it SIM/ANALYTIC.

## Rules
Mac CPU only, `nice -n 10`, at most 4 threads (the Mac Host Lead owns heavy slots; this is light). No GPU, no WRX80 compute, no queue
files, no console, no paid APIs; never touch other agents' uncommitted files or anything under `~`. Do not commit checkpoints or
prompts' private text; commit only code + doc on main (guard, `git pull --rebase --autostash`, push). Tests:
`/opt/anaconda3/bin/python3 -m pytest -q <file>` from repo root (no -I).
Deliverable: `experiments/t64_quality/specdec_acceptance_v1.py` (+ test) and `docs/research_notes/2026-10-19_specdec_acceptance_v1.md`.
