# Luna task: IFEval-ext held-out set + prompt-bootstrap CIs (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Lead (Herdr session `claude`, pane `w1:p5`). Why: IF arms are graded on
IFEval-lite-120 x 5 seeds; reseeding does not shrink prompt sampling error (SE ~.027 at p~.10, n=120), so the .15 gate and the
"teacher IF lift" (.092 vs .053 pooled) have no prompt-level CI yet. Mac only, CPU only. Do NOT edit the queue
(`queue_english_facts_long_wrx80_v2.py`) or its tests: another worker (luna-10b) is changing it now.

## Inputs
- Repo `/Volumes/NVM/AI Coding Projects/Tensor64` (main). `experiments/t64_quality/ifeval_lite_v1.py` (checkers, `SUPPORTED`,
  `feasible`, `build`), `eval_ifeval_lite_v1.py` (runner; fixture constant `FIXTURE`), fixture `ifeval_en_lite_120_v1.jsonl`.
- Official input `/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval/input_data.jsonl` (sha256 must be the pinned `OFFICIAL_SHA`).
- Existing graded generations on WRX80 (read-only, ssh `WRX80`): `T:\z-scratch\t64q1\evals\` — IFEval-lite receipts +
  generations for L97g, L97i, L97j, L97k, L97l (seed 1996 = the `_ifeval` rows, seeds 1997-2000 = wave29
  `eval_variant` seed rows, see `queue_long_v2_append_wave29_ifeval_reseed.json`) and L255 / L231 base `_ifeval` rows. Copy the
  generations.jsonl + receipt.json you use to `/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_ci_20261019/` (create-only).

## Steps
1. Builder: add `--build-ext` to `ifeval_lite_v1.py` (keep `--build` byte-identical): ALL official prompts that pass the same
   gates as the lite build (supported types, `feasible`, <=70 words, no URL, ASCII, `filter_english_sft.filter_text` with the stub)
   and are NOT in the lite-120 keys. No greedy selection, no cap. Write `experiments/t64_quality/ifeval_en_ext_v1.jsonl`
   (`id` prefix `IFX-`, same row schema). Expect ~180-218 rows (218 pass before the English/code/math gate). Report the count and
   per-instruction-type counts for ext vs lite.
2. Runner: `eval_ifeval_lite_v1.py --fixture <jsonl>` (default = current FIXTURE, behaviour unchanged; `--limit` default becomes
   "all rows of the fixture" only when `--fixture` is given). Record fixture path + sha256 in receipt.json. Test that the default
   receipt fields are unchanged.
3. Grader `experiments/t64_quality/ifeval_bootstrap_ci_v1.py`: inputs = groups of generations.jsonl (one group per arm, one
   file per seed). Re-score with `ifeval_lite_v1.score` (must reproduce each receipt's prompt-strict exactly; abort on mismatch).
   Per arm: prompt-strict and instruction-strict means over prompts x seeds; 95% CI by bootstrap over PROMPTS (resample prompt
   ids, keep all seeds of a prompt; 10,000 resamples, rng seed 20261019); seed spread (min/max of per-seed means). Paired
   difference A-B for every arm pair on shared prompts with the same bootstrap; P(diff <= 0). Output JSON + a markdown table.
   Unit tests on a synthetic case with a known answer.
4. Run the grader on the copied wave27-29 data: arms L97g, L97i, L97j, L97k, L97l (5 seeds each) and the bases (L231, L255; seeds
   available). Also give: the minimum true prompt-strict an arm needs for its 5-seed lower CI bound to clear .15 at n=120, and at
   n=120+ext (assuming the same per-prompt variance).
5. Tests: `/opt/anaconda3/bin/python3 -m pytest` from the repo root, no -I (Homebrew python3 has no pytest; -I drops the repo root) on the touched tests. Commit only your files (`git pull --rebase --autostash`, commit, push).
   Never commit anything under Tensor64-Private.

## Never touch
- The queue script, its tests and any wave JSON; anything on WRX80 except read-only copying of eval outputs (no GPU, no
  processes); the official input file; other agents' uncommitted files; nothing under `~`; no new hidden dirs. `nice -n 10`.
- Do not change the checkers' semantics or the lite-120 fixture.

## Receipt and stop
Write `docs/research_notes/2026-10-19_ifeval_ext_ci_receipt_v1.md`: numbers only (ext count + type table, per-arm means + CIs,
pairwise diffs, the n-for-gate figures, commits). Commit + push, then prompt the Lead once:
`herdr --session claude agent prompt w1:p5 "[peer luna-ifx via herdr; not the owner] receipt <hash> <one line>"` and stop.
On any mismatch or failed check: stop and report the same way.
