# Luna task: ifc2 verify + ifc1+ifc2 combined SFT corpus + arm spec (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Lead (Herdr session `claude`, pane `w1:p5`). Mechanical: reuse the ifc1
pipeline unchanged; the Lead keeps every policy call. Stop and report on anything unexpected. Do NOT append to the queue.
Tests: `/opt/anaconda3/bin/python3 -m pytest -q <files>` from the repo root, no -I. Scripts that read teacher outputs: run them
with `/opt/anaconda3/bin/python3` (no -I needed for repo scripts; the data is our own teacher batch). `nice -n 10`, <= 6 workers.

## Inputs
- ifc2 teacher batch on WRX80: `T:\z-scratch\teacher_batches\ifc2-artemis-v1\` (`receipt.json`: 40,000/40,000 ok, model
  artemis-31b-iq4xs gguf sha256 ccbe3e3d...111f4; `response.jsonl` sha256
  `1f884d98ed12f545efc4878a9d3c55aaeafc658cb1916aa0747719d8c68d8115`). Copy `response.jsonl` + `receipt.json` to the Mac
  `/Volumes/NVM/Tensor64-Private/working/if-constraints-v1/ifc2_artemis_v1/` (create-only for new files) and check the sha.
- Mac ifc2 dir already has `request.jsonl` + `source.json` (40,000 rows, ifc1 ids excluded).
- ifc1 reference (follow its exact layout and steps): `.../if-constraints-v1/ifc1_artemis_v1/` (`req_sel.jsonl`, `resp_v.jsonl`,
  `verified/{sft.jsonl,dpo_pairs.jsonl,verification_report.json}`, `SHA256SUMS.txt`), verifier
  `experiments/t64_quality/if_constraints_v1/verify.py`, receipts `docs/research_notes/2026-10-17_if_constraint_generator_receipt_v1.md`
  and `docs/research_notes/2026-10-18_sft_ifc1_dataset_receipt_v1.md`, ledger entry 2026-10-18 16:05 PDT (ifc1 funnel).
- Corpus builder: `training_material/instruct/build_ifc1_candidate_v1.py` (`prep`, `finish` subcommands; commit 0a9927d).
  ifc1 output: `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/compiled_ifc1_c96` + `ifc1_logs/`.

## Steps
1. Reproduce first: re-run the ifc1 verification exactly as recorded and confirm 16,958 pass (else stop: the procedure is not
   understood). Then verify ifc2 the same way into `ifc2_artemis_v1/verified/`. Report the ifc2 funnel (pass, constraint fail,
   over-limit, language, contamination, DPO pairs). Write `ifc2_artemis_v1/SHA256SUMS.txt` with `zhash`.
2. Build `data_sft_english_screened_ifc12_c96` with the same builder and the same settings as ifc1 (system prompt dropped, IFEval
   v2 decontam, screen, refine v2/v3, 96-token cap by dropping, general rows = round(0.25 x constraint rows) from the same S1 v3
   c96 pool with `random.Random(1996)`, val_ppm 50000), on the UNION of ifc1 verified sft + ifc2 verified sft (ifc1 rows first,
   then ifc2). If the builder only takes one rows file, concatenate into a new file in the ifc2 dir; do not edit the builder
   unless it cannot take the union (then the smallest change + a test). If the general pool (20,207) is too small for 25%, stop
   and report the numbers (policy call). Output next to ifc1's: `.../t64-instruct-english-20261015/compiled_ifc12_c96`, logs in
   `ifc12_logs/`.
3. Report the funnel and token stats in the same shape as the ifc1 receipt (rows, train/val docs, train tokens, assistant
   median/p90/max, epoch = train tokens / 131,072 steps).
4. Copy the compiled dir to WRX80 `T:\z-scratch\t64q1\data_sft_english_screened_ifc12_c96` (create-only) and verify every file's
   sha256 both sides (Mac `zhash`, WRX80 `Get-FileHash`).
5. Write the queue spec (NOT appended) `experiments/t64_quality/queue_long_v2_append_wave31_ifc12_on_L255.json`, modeled on
   `queue_long_v2_append_wave28_ifc1_on_L255.json` + `queue_long_v2_append_wave29_ifeval_reseed.json`: one arm
   `L97m_ifc12_c96_e1_on_L255` (base L255_ev3_2p8b_knowledge_int4_1p5x_wsd, steps = round(1 epoch), data_manifest_sha256 = the
   new build_manifest.json sha) + `_eval_sampled`, `_factual`, `_ifeval` (seed 1996) and 4 rows `_ifeval_seed1997..2000`
   (`eval_variant` with `seed`). No `fixture` key (the running chain predates it). Validate every row with
   `validate_append_entry` and give the output.
6. Commit only the spec JSON + your receipt doc `docs/research_notes/2026-10-19_sft_ifc12_dataset_receipt_v1.md` (+ a builder
   change and test if step 2 needed one). `git pull --rebase --autostash`, commit, push. Nothing under Tensor64-Private in git.

## Never touch
- The queue and its state on WRX80 (no append, no lanes), any GPU, the running L256 job, other runs/evals on T:; the ifc1 data
  (read-only); the S1 pool (read-only); policy (thresholds, decontam rules, caps, mix ratio). Nothing under `~`.

## Receipt and stop
Prompt the Lead once: `herdr --session claude agent prompt w1:p5 "[peer luna-ifc12 via herdr; not the owner] receipt <hash>
<one line>"` and stop. On any failed check: stop and report the same way.
