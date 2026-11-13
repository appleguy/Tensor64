# Teacher-specific next comparison

Current full matched seeds 11–18 (all 16 outputs validated): fixed95 sqmix minus sqce loop difference −0.658pp (95% paired seed-cluster CI −3.553 to +1.974); EOS +0.395pp (CI −0.921 to +1.579). Both satisfy the unchanged strict ±5pp diagnostic equivalence rule. These are loop/EOS diagnostics for the exact observed outputs, not correctness/coherence, teacher identification or overall quality equivalence. All summaries report greedy and agree with counts/rates; recipe evidence supports the loop configuration, while historical invocation/checkpoint/chunk identity is not authenticated. Full aggregate and provenance: `seed18_closeout/{paired_11_18.json,readiness.json}`. The prior five-seed unresolved result remains historical in `paired_11_15.json`; four-seed sqmixall comparisons retain exposure and seed-uncertainty caveats. No teacher default follows from this comparison.

Proposed fresh matched seed 19: sqqwen19 versus sqnemo19, same base, replay, seed, optimizer and greedy loop evaluation as runsq.sh and quality-queue-15-18/runitem.sh; expected information is direct difference between teacher-written answers on the same training questions, not proof from one seed. Do not start before live admission, storage check, and completion of the active 15–18 queue; these are not currently queued. Existing baseline seed 19 is not implied.

Evidence from E:/Tensor64/b-vi34-sft/runsq.sh and code/experiments/g2b_sft_design/seqkd_{inputs,build}.py: files sq-qwen.jsonl and sq-nemo.jsonl contain 1,593 TRAIN records with exactly the same record IDs as sq-ce.jsonl; common-valid filter requires both teacher outputs to pass, so this is a selected convenience training set. Reviewed source excerpts and questions were supplied to teachers, not reviewed answers. Existing log identifies qwen38-awq-int4 (Qwen3_5 architecture) and Nemotron-3.5-Lightning-30B-A3B-IQ4_NL.gguf; no new inference required. Add identical s4_replay3k.jsonl (3,000 records) per existing recipe. Exact question overlap with these three files: evalq95 0/95; trainq305 305/305. This is question-level nonoverlap, not proof of semantic or pretraining independence. Source sqmixall has 1,676 records and may expose eval; exclude it as teacher evidence.

SHA256: sq-qwen 4c8ccd6f489f05945737861af3a8539f858678f7c5a180f6af7ae8fbe64cf798; sq-nemo 5bad14756bcac7729bf20e14b436f337e8e4af587122daa367300035cedbaed8; sq-ce a8a08319bc0d9daa1b9d3fd83764a482d5abf07ceeefac3afa28cc0eff8cd9be; replay 539fec9d1388dc571a841cb845a5b1d63b651516de9e73fcd1ed21d65ae4d5b9; loop questions 8679799943be14d1127b0a8d119332e68bf3d0c04fbfb040ac5adfa8eb533aa6; runsq.sh f21e5d15efaeca4b26ce28471644fbade2542e019640c2ddf0f4cb86496d61c4. Teacher outputs sha256: qwen 41f6305d3e327a60267f1ee7ae81f0d01ff5bca7a73be90885c0d1b19862f2e1; nemo f7921a15e0fd282272df9ec22c2fbc7002e8c27c58dbc39e839a866e5a8092b3.

Reproduce existing inference: `python3 experiments/teacher_transfer_v1/loop_quality_20261113/paired_seed.py /Volumes/NVM/AI_Agent_Runtime/tmp/t64-seeds --arms sqce sqmix --seeds 11 12 13 14 15`. Update only after both matching outputs exist. A single new teacher pair cannot support a seed-cluster CI; do not claim teacher resolution from it alone.

Exact-string exposure check on the actual extra replay and mixture files: s4_replay3k has 0/95 evalq and 0/305 trainq questions; sq-mix has 0/95 and 305/305; sq-mixall has 0/95 and 305/305. This narrows the earlier sqmixall exposure caveat to non-exact/semantic or prior exposure; it does not prove statistical independence or teacher provenance. The 1,676 sqmixall rows are marked TRAIN in their source. Checks compare `turns[0][1]` to the respective loop question sets.

## Ready-to-admit handoff (not yet queued)
Wait for both quality-queue-15-18 GPU statuses to end in COMPLETE, all eight 400-line loop outputs, and current lease admission recorded on `t-train.8`; operator must check competing leases, `nvidia-smi` compute UUIDs, GPU0/1 availability and T free >=40GB immediately before launch. `--lease-confirmed` is the operator's attestation, not an automated lease lookup. Script additionally checks paired outputs, space, source hashes, vacancy and atomic per-GPU/item claims; a killed process can leave a lock/claim for manual investigation, never blindly clear it. GPU2 is fenced. No auto-launch or waiter is installed.

On WRX80 Linux after checks (each command starts one detached tmux job; inspect before declaring admitted):
```
Q=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/seeds/quality-queue-19
sha256sum "$Q/teacher19.sh" "$Q/teacher19.manifest"
tmux new-session -d -s t64-teacher19-qwen "bash $Q/teacher19.sh 0 sqqwen --lease-confirmed > $Q/sqqwen19.launch.log 2>&1"
tmux new-session -d -s t64-teacher19-nemo "bash $Q/teacher19.sh 1 sqnemo --lease-confirmed > $Q/sqnemo19.launch.log 2>&1"
tmux ls; nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
find "$Q/attempts" -name status -o -name receipt.log; cat "$Q"/attempts/*/status; tail -20 "$Q"/*.launch.log
```
Review status and receipt per arm, verify eventual `.loopdone` and 400 lines; `RUNNING` after a dead process is an error requiring investigation, not success. Receipt captures hashes and shell-traced commands. Recorded script SHA256 `2aa9875a44f1a12520eadf1265280a4bfdc3edef0fd663eebf1292c47c016252`; manifest `71a7fdeec393ce982f2c1dcba2488f05b3884bc676774ee5071e1a119fee04e5`. Receipt's self digest check excludes its own `EXPECTED_SELF=` line to avoid circular hashing. Output weights are retained; monitor space. Existing per-GPU queue notifier is for 15–18, not the later teacher19 jobs: arrange per-arm completion/error alerts before launch and verify them.

## Opt-in SFT execution record (b-tox.3.1)

`sft_open.py --execution-record [--run-id ID]` records the actual run for future SFT; no deployment yet, and it does **not** authenticate historical hypothetical15-18 runs. `teacher19.sh` stays pinned to the old trainer; adopting this needs a separate deliberate T-staged update and manifest repin before admission.

- Add the flag to the normal command; `--out` must be a fresh dir (any existing `execution_*`, `final.pt`, `latest.pt`, `sft_log.jsonl` refuses). Without the flag nothing changes.
- Before loading: hash tokenizer, records, extra records, KD cache and base (one base verification hash). Before the first update, reject input metadata changes and write `execution_start.json` (argv, config, seed, run id, allowlisted env/runtime/device, input hashes and on-disk imported repo source hashes, including templates). These checks detect ordinary changes; inputs are not immutable snapshots and source hashes do not prove loaded bytecode identity.
- Per update: `execution_batches.jsonl` `attempt` (before step) then `complete` (after `opt.step`) with batch-id digest, main/extra rows, supervised labels, tokens, chained order digest. An attempt without `complete` is never counted.
- `final.pt` embeds `execution_run_id` + sha256(`execution_start.json`); only after it is saved and every nominal update completes is `execution_record.json` written (final.pt and batch-journal sha256, completed updates, per-epoch yielded/dropped rows from the real iterator, multiplicity histogram, main/extra totals). Exceptions write `execution_failed.json` after recording has started, including for direct `main()` callers; startup failures may leave no record. Absence of `execution_record.json` means not a success. Recorder state is cleared between invocations.
- Private output only (counts/digests/identities; no text, tokens or ids). Unbound: python/torch/tokenizers files, CUDA/driver, compile caches (versions only).
- Verify (CPU, no GPU): `python3.11 -m pytest experiments/g2b_sft_design/test_sft_open_execution.py` (toy tokenizer, `--smoke`).

## teacher19_v2: staged T source + execution record (b-tox.3.2)

`teacher19.sh` (v1, E/code) is retained unchanged. `teacher19_v2/` adds the deliberate versioned recipe: staged T-only source `code-t19v2-e3d0a609` (accepted `sft_open.py` + `sft_exec_record.py` overlay, `-P -s` python so cwd/user-site/site-packages cannot select another tree), `--execution-record --run-id t19v2.<arm>.seed19.<attempt>`, and `teacher19_verify_receipt.py` which refuses to continue to export/panels/loopdone unless the success receipt, start record, batch journal (chain recomputed), pinned sources/inputs/config, counters and the actual `final.pt` sha256 (hashed once; reused for export) all agree. Identities: `teacher19_v2/STAGING_RECEIPT.md`. Rebuild: `stage_src.py build` (new source change => new `code-t19v2-<id>` dir; never overwrite).

Added admission gates beyond v1: `--notify-verified` operator attestation that a separate per-arm end/error notification exists (no notifier is installed by this lane); the GPU lock dir is shared with v1 (`quality-queue-19/gpu*.lock`) and item claims/collisions are shared, so v1 and v2 cannot run together.

Launch (WRX80, after all v1 gates in the handoff above, same detached-tmux pattern; recipe lives in `quality-queue-19-v2`):
```
Q=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/seeds/quality-queue-19-v2
sha256sum "$Q/teacher19_v2.sh" "$Q/teacher19_v2.manifest"   # d1144a9f.. / 627c0553..
tmux new-session -d -s t64-teacher19-qwen "bash $Q/teacher19_v2.sh 0 sqqwen --lease-confirmed --notify-verified > $Q/sqqwen19.launch.log 2>&1"
tmux new-session -d -s t64-teacher19-nemo "bash $Q/teacher19_v2.sh 1 sqnemo --lease-confirmed --notify-verified > $Q/sqnemo19.launch.log 2>&1"
```
Tests: `python3.11 -m pytest experiments/teacher_transfer_v1/loop_quality_20261113/teacher19_v2/test_teacher19_v2.py` (needs torch/tokenizers/pytest and GNU `sha256sum`; macOS: shim added by the test).
