# Luna task: 10B L256 integration (G1 view in trainer + queue, data copy, GPU smoke) (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Lead (Herdr session `claude`, pane `w1:p5`). Run spec (read it
first, it is binding): `docs/research_notes/2026-10-19_10b_wsd_run_spec_v1.md`. You write code + tests, copy data, run one
200-step smoke, then STOP and report. The Lead reviews the diff and appends the L256 job; you do NOT append it or start the run.
Stop and report on anything unexpected; never guess or work around a failed check.

## Repo and files
- Repo (Mac): `/Volumes/NVM/AI Coding Projects/Tensor64`, branch `main`. WRX80 checkout: `T:\z-scratch\t64q1\repo` (ssh `WRX80`).
- Trainer `experiments/t64_quality/train_t64cs.py`; adapter `experiments/t64_quality/v2_training_adapter.py`; sampler
  `experiments/t64_quality/document_masked_sampler_v2.py` (already supports shared superset roots, `pretrain_only`, and
  `view_indices`); queue `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py` (+ `test_queue_long_v2_append.py`).
- L255 job (the recipe to copy): `experiments/t64_quality/queue_long_v2_append_wave27_l255_wsd.json`.
- G1 root (Mac): `/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018/` (schema
  `t64-document-superset-root-v1`, `SHA256SUMS.txt` inside). Views: `.../g1_view_capped_20261018/train/` and `.../val/`
  (`<split>_general.view_doc_ordinals.npy`, `_cumulative_starts.npy`, `_receipt.json`).

## Part A: code (Mac; tests must pass before any WRX80 step)
1. Trainer + adapter: let the `general` family come from a separate superset root through a per-split view index:
   new args `--general-root <dir>`, `--general-view-train <..._doc_ordinals.npy>`, `--general-view-val <...>` (names may differ;
   all three or none). Pass `family_roots={"general": root, ...knowledge roots}` and the split's `view_indices={"general": path}`
   to `DocumentMaskedSamplerV2` for train AND for `val_batches` (val must use the val view, never the train view).
   - Verification: `verify_compiled_v2` rejects this schema. Add a fail-closed verifier for `t64-document-superset-root-v1`
     (manifest present, not a symlink; every file in `files` matches bytes + sha256; tokenizer sha matches the training
     tokenizer; `pretrain_only` true). Record the root manifest sha and both view receipt index sha256s in run_meta.
   - Locked-eval: the view loader already rejects holdout bit 1 (locked eval) and enforces the split bit. The knowledge families
     (simplewiki, facts) must keep EXACTLY the L255 locked-eval exclusion path (`--locked-eval-audit-root`, arm `refined`).
     If `build_eval_disjoint_sampler` cannot combine a view-backed general with excluded knowledge families, make it do so
     (general takes the view, others unchanged) with a test; do not drop exclusions for any family.
   - Policy list: `--policy-exclusion-list` applies only to the refined_v3 general view; with `--general-root` it must be an
     error to pass it (G1 is policy-screened at build). L256 omits `policy_exclusion_sha256`.
   - Default (no new args) must be byte-for-byte the old behaviour: existing tests unchanged and passing.
2. Extra kept checkpoints: `--extra-ckpt-steps 20600,68665` saves `ckpt_step_<N>.pt` at those steps in addition to
   `--ckpt-every`, and `prune_checkpoints` never deletes them. Test it.
3. Queue: new optional `train` keys `general_root` (str), `general_view_train`, `general_view_val` (str; all three or none),
   `extra_ckpt_steps` (list of int, each in 1..steps-1). Map them to the new CLI args in `command()`. Allow `keep_ckpts` 0
   (= keep all) in addition to 1..4. If the queue has any step-count or duration cap that rejects 76,294 steps, add an explicit
   per-job key `long_run_exception: "owner-2026-10-19-10b"` that is the only way past it (owner-approved single exception).
   Tests in `test_queue_long_v2_append.py` for each new key, including rejects (partial view keys, extra step >= steps).
4. Run all `experiments/t64_quality/test_*.py` that touch these files with `/opt/anaconda3/bin/python3 -m pytest` from the repo root, no -I (Homebrew python3 has no pytest; -I drops the repo root) on the Mac. Commit
   (`git pull --rebase --autostash`, commit only your files, push). Do not commit anything under Tensor64-Private.

## Part B: knowledge-family shares (numbers only, into your report)
L255 used `mix general=0.78,simplewiki=0.06,facts=0.16`, 21,360 steps x 131,072 = 2,799,697,920 tokens, caps
`simplewiki=6,facts=6.5`. L256 = 76,294 steps x 131,072 = 9,999,925,248 tokens. Target: absolute simplewiki/facts tokens seen
= L255's. Steps: (a) read the knowledge_v1 family token counts (train split) from its manifest at
`T:\z-scratch\t64q1\corpora\knowledge_v1\compiled` (or a verified Mac copy); (b) from L255's run log / run_meta under
`T:\z-scratch\t64q1\runs\` find whether a family exposure cap bound (i.e. actual tokens seen < share x total); (c) shares =
L255 tokens actually seen per family / 9,999,925,248, general = the rest; keep the same caps (they must not bind earlier than in
L255: show the epochs). Expected without binding: simplewiki 0.016798, facts 0.044795, general 0.938407 (6 decimals; general epochs ~2.20). Also give
expected general epochs on the 4,261,668,118-token train view (must be < max_exposure 4.0).

## Part C: copy G1 to WRX80 (needs the WRX80 Lead's drive answer first)
The T64 Lead has asked the WRX80 Lead (wrx80-lead) to tell you the target drive/dir and the GPU for Part D, by herdr prompt to
your tab. Wait for that message (one blocking wait, no polling loops) while you do Parts A/B. Then copy the G1 root (10 GB) and
both view dirs (57 MB) to `<drive>:\Tensor64\corpus-cache\g1\` keeping the directory names (`g1_root_20261018`,
`g1_view_capped_20261018\train`, `\val`). Verify on WRX80 against the Mac `SHA256SUMS.txt` (and sha256 of every view file) with
a parallel hashing tool (no single-thread perl/shasum on the Mac side: use `zhash`); report the match counts. Check free space
first. Copy is create-only: abort if the target exists.

## Part D: 200-step GPU smoke on WRX80, then STOP
Preconditions: Parts A-C done and committed; the WRX80 checkout `T:\z-scratch\t64q1\repo` is clean and fast-forwards to your
commit (`git pull --ff-only`; if it is dirty or diverged, stop and report; never stash or reset there); the WRX80 Lead named an
idle 4090; `nvidia-smi` shows it idle. Run the trainer directly (NOT via the queue) with the exact command the queue would build
for L256 (use `command()` on a temporary job dict to print it) except `--steps 200 --val-every 100 --ckpt-every 100000` and a
scratch save dir `T:\z-scratch\t64q1\smoke\L256_smoke_<time>`; pin the GPU with `CUDA_VISIBLE_DEVICES`. Pass if: no error, loss
falls and is finite, val (G1 val view) is computed, steady-state tok/s (steps 50-200) within 5% of L255's logged tok/s for the
same steps (from its train log). Report both numbers. Then delete nothing, leave the smoke dir, release the GPU, STOP.

## Never touch
- The running queue chain, its state/sidecar files, any queued job, the 3090 (ifc2 runs on Artemis :19191), llama-server
  processes, GPU 1/0 other than the one the WRX80 Lead named; WRX80 drives other than the named target and the smoke dir.
- The G1 root and views on the Mac (read-only), `W/screened|raw|final`, the Data Lead cursor, other agents' uncommitted files.
- Nothing under `~` (O-050); no new hidden dirs. No Qwen gateway, no tape/ZFS tools. Mac load: `nice -n 10`, at most 6 workers.
- Do not append the L256 job, do not edit the wave JSONs of earlier runs, do not change the run spec.

## Receipt and stop
Write `docs/research_notes/2026-10-19_10b_integration_receipt_v1.md` (numbers only: commit hashes, test counts, Part B table,
copy path + SHA match counts, smoke tok/s vs L255 baseline, loss at steps 1/100/200, val NLL, anything odd). Commit + push it.
Then prompt the Lead once: `herdr --session claude agent prompt w1:p5 "[peer luna-10b via herdr; not the owner] receipt <hash>
<one line>"` and stop. On any failed check: stop and report the same way.
