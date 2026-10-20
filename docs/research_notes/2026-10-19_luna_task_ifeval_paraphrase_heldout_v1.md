# Luna task: paraphrased held-out IF fixture (IFP) for the DPO s50 confirmation (2026-10-19)

From the T64 Lead (SendMessage name "T64 Lead: research, co-design, training queue"; Herdr pane of `t64-lead`). Why: DPO s50
passed the pre-registered IF rule on IFEval lite+ext (ledger 20:35), but those 317 prompts are ALL gate-passing official IFEval
prompts, and the ifc12 SFT/DPO data were generated from the same instruction types and phrasing (GLM Full Q4, ledger 13:30). We
need an IF set that our checkers can score but whose wording the model never saw, to tell skill from template matching.
Mac only, CPU only.

## Inputs
- Repo `/Volumes/NVM/AI Coding Projects/Tensor64` (main): `experiments/t64_quality/ifeval_lite_v1.py` (checkers, `SUPPORTED`,
  `feasible`, `score`, `build`, `--build-ext`), fixtures `ifeval_en_lite_120_v1.jsonl`, `ifeval_en_ext_v1.jsonl` (row schema),
  runner `eval_ifeval_lite_v1.py --fixture`, grader `ifeval_bootstrap_ci_v1.py`.
- Training prompts to decontaminate against (read-only, on WRX80 via `ssh wrx80`, copy to
  `/Volumes/NVM/Tensor64-Private/working/t64q1/ifp_20261019/`, create-only): `T:\z-scratch\t64q1\dpo_ifc12_20261019\teacher_pairs_ifc12_train.jsonl`
  (`prompt` field) and the ifc1/ifc2 constraint corpora named in `docs/research_notes/2026-10-19_sft_ifc12_dataset_receipt_v1.md`.

## Do
1. Write `experiments/t64_quality/build_ifeval_paraphrase_v1.py` -> `experiments/t64_quality/ifeval_en_paraphrase_v1.jsonl`
   (id prefix `IFP-`, same row schema incl. `instruction_id_list` + `kwargs`, so `score` works unchanged). ~200 rows, deterministic
   (fixed seed). Each row = a NEW short English task (<=70 words, no URL, ASCII, passes `filter_english_sft.filter_text` like the
   lite build) + 1-3 SUPPORTED constraints that are `feasible` within 128 tokens, with the constraint written in wording that
   differs from IFEval's and from the training templates (e.g. "Reply in lowercase only" vs "Your entire response should be in
   English, and in all lowercase letters"). Write the paraphrase templates by hand in the builder (several per instruction type);
   no LLM generation needed. Match the lite+ext instruction-type mix roughly (report both tables).
2. Decontamination check in the builder (report counts): for each IFP prompt, max word-8-gram overlap with every IFEval-541 prompt
   and every training prompt; reject any row with an 8-gram hit, and report the max 5-gram Jaccard of constraint sentences vs
   the IFEval phrasings for each type (should be low).
3. Self-check: `score` on hand-made compliant and non-compliant responses for every template (unit test), so the checker kwargs
   match the paraphrased wording (e.g. a "between 3 and 5 bullet points" paraphrase must map to the right kwargs).
4. Tests: `/opt/anaconda3/bin/python3 -m pytest` from the repo root, no -I, on the new test file. Commit only your files with
   `git commit -m ... -- <paths>` (other agents stage files in this checkout); `git pull --rebase --autostash`; push.
   Never commit anything under Tensor64-Private.
5. Receipt `docs/research_notes/2026-10-19_ifeval_paraphrase_receipt_v1.md`: counts, type mix, decontam stats, test result, commit.

## Never
- No GPU, no WRX80 processes (read-only copy only), no edits to the queue script, existing fixtures, `ifeval_lite_v1.py` checker
  logic (adding paraphrase-aware helpers in your own file is fine), nothing under `~`, no new hidden dirs. `nice -n 10`.

## Receipt (authorized)
You are authorized to send the Lead a receipt when done: `herdr agent prompt t64-lead "[peer luna via herdr; not the owner]
IFP fixture: <rows>, <commit>, receipt <path>"`. If that fails, print it as your final answer. The Lead runs the GPU evals.
