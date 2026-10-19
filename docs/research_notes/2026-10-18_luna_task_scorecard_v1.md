# Luna task: fixed-set rescore + scorecard for wave25/26 (2026-10-18)

Owner-approved delegate task (Codex gpt-6-luna xhigh). Assigned by the T64 Lead (Herdr claude w1:p5). Mechanical only:
you measure and tabulate; the Lead grades and decides. Stop and report on anything unexpected.

## Inputs
- Repo: Mac `/Volumes/NVM/AI Coding Projects/Tensor64` (git main, shared). WRX80 deploy `T:\z-scratch\t64q1\repo`
  (update only with `git pull --ff-only`; never edit files there).
- WRX80 shell: `ssh wrx80` (Windows OpenSSH, cmd.exe). Python: `E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe`.
- Runs root: `T:\z-scratch\t64q1\runs\longq_<id>_20261013\` (run_meta.json, final.pt, receipt.json; eval outputs in the
  matching `longq_<id>_eval*`, `_factual*`, `_ifeval` dirs; find their result JSONs by listing them).
  Read ONLY the target run dirs and their eval dirs; never glob the whole runs root (old dirs lack run_meta.json by design).
- Eval results live under `T:\z-scratch\t64q1\evals\` (not runs\): `longq_<id>_factual_likelihood_v1_20261013\factual_likelihood_v1.json`
  (MC600 = `mc.chat.all.acc_norm`, chance = `mc.chat.all.chance`; free-form = `freeform.chat.ref_beats_borrowed_answer`),
  `longq_<id>_ifeval_lite_v1_20261013\receipt.json` (prompt_strict, instruction_strict, `efficiency` for EOS % / median tokens),
  `longq_<id>_48x128_20261013\receipt.json` (locked 48x128 generation eval). Same field logic as
  `experiments/t64_quality/scorecard_report_v1.py`. A column with no source for a run = blank cell plus a footnote, not a stop.
- Queue status: `<python> T:\z-scratch\t64q1\repo\experiments\t64_quality\queue_english_facts_long_wrx80_v2.py --status`.
- Tool: `experiments/t64_quality/val_rescore_v1.py --run-dir <run> --val-seed 1996 --val-seqs 1024 --out <json> --device cuda`
  (method and prior results: ULTRA_DECISION_LEDGER.md 2026-10-18 06:55 entry). ~15 s per run on a 4090.

## Targets (training jobs; all must be `succeeded` in the queue first)
| Run | Plain name |
| --- | --- |
| L252_ev3_1b_int4_1x_cartfit_s2028 | 1B, 4-bit table 1x rows, seed 2028 |
| L253_ev3_1b_int4_1p5x_cartmax_s2027 | 1B, 4-bit table 1.5x rows, seed 2027 |
| L253_ev3_1b_int4_1p5x_cartmax_s2028 | 1B, 4-bit table 1.5x rows, seed 2028 |
| L254_ev3_2p8b_knowledge_int4_1p5x | 2.8B knowledge mix, 1.5x rows, cosine LR |
| L255_ev3_2p8b_knowledge_int4_1p5x_wsd | L254 + WSD LR schedule |

L255 may still be running or evaluating. Do the others first, then wait for `L255..._ifeval` = succeeded in ONE blocking
loop (poll status every 5 min, give up at 23:30 PDT and report it as pending).

## Steps
1. For each target: rescore with the tool above, output to `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_<run>.json`
   (create-only; never overwrite an existing file). Run on the 4090 with the most free memory, `CUDA_VISIBLE_DEVICES`
   set to that one GPU, one rescore at a time. Before each, `nvidia-smi`: if neither 4090 has >= 6 GB free, wait.
2. Collect each run's fixed evals from its eval dirs: MC600 accuracy, free-form score, IFEval-lite prompt-strict and
   instruction-strict, factual likelihood (facts NLL / accuracy as recorded), EOS % and median answer tokens if present.
   Copy values exactly; cite the source file path for each.
3. Reference rows from the ledger 06:55 entry (do not recompute): L240 3.1766, L252 s2027 3.1709, L241 3.1575,
   L247 3.1275, L249c 3.1499 (val_nll_general, same fixed set).
4. Write `docs/research_notes/2026-10-18_scorecard_wave25_26_v1.md`: one table (Run | plain name | val_nll_general fixed
   | facts NLL | MC600 | free-form | IF prompt-strict | IF instr-strict | EOS % | median tokens), then these paired deltas
   (numbers only, no conclusions): 1.5x minus 1x rows per seed (1996: L241-L240; 2027: L253-L252; 2028: L253-L252)
   and their mean +/- spread; L254 - L247 (1.5x rows at 2.8B); L255 - L254 (WSD at 2.8B). State the noise reference
   (0.006 = |L240 - L252 s2027|). Add the raw JSON paths.
5. Commit only that doc (`git pull --rebase --autostash`, commit, push). Also save the rescore JSONs' SHA-256 list in it.

## Never touch
- Queue state, lanes, pause, skip, priority, or append files; any running job or its run dir (read-only access only).
- The 3090 (GPU index 2) and anything not listed above on WRX80; any file outside the rescore dir on T:.
- Other agents' uncommitted files in the Mac repo.

## Receipt and stop
Reply to the Lead with `herdr --session claude agent prompt w1:p5 "[peer luna-scorecard via herdr; not the owner] ..."`:
the commit hash, the table path, any target that could not be scored and why. Then stop. On any tool error,
inconsistent run_meta, or a value you cannot find: stop and report; do not guess or work around it.
