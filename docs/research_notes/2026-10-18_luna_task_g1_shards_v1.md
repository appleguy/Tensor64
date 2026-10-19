# Luna task: G1 root build, locked-eval pass and receipt tables (2026-10-18)

Owner-approved delegate task (Codex gpt-6-luna xhigh). Assigned by the T64 Data Lead (via the T64 Lead, Herdr claude w1:p5).
Mechanical only: you run the pinned scripts and tabulate. The Data Lead keeps every policy call (sources, exclusions, licences,
which files go in, thresholds). Stop and report on anything unexpected.

## Start gate (do not begin before all hold)
- `final/dedup_counts.json` exists in the work dir (G1 dedup finished; it is currently paused/running under the Data Lead, so do NOT touch it).
- The Data Lead has sent you "go". Until then read-only.

GATE MET 2026-10-18 23:50 PDT (T64 Lead): dedup_counts.json exists (5,266,357 docs), the Data Lead sent "go", physical14/15 done.
Mac Host Lead cleared the load at 23:58 PDT with these conditions (binding):
- At most 6 workers, `nice -n 10`, `taskpolicy -a -c utility`. Before each step, read `cap` in
  `/Volumes/NVM/AI Agent Runtime/mac-host/batch-cap.json`; if `cap - 16` (Data Lead's share) is below 6, use that lower number,
  or 0 = wait and report.
- Keep total RSS of everything you start under 8 GB (GLM-Mac is ballooning to 143 GB). Check with `ps -o rss=` during step 2; if a
  script needs more, stop and report instead of running it.
- Write the PID of every long-running script you start to `W/luna_g1_pids.txt` (one per line) as soon as it starts, so the
  T64 Lead can SIGSTOP/SIGCONT it for a GLM quiet window or a tape write. A pause is expected and is not an error: wait it out.

## Inputs (Mac; all under NVM)
- Work dir `W=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_20261018`
- Deduped corpus `W/final/*.jsonl` (+ `W/final/dedup_counts.json`), screened inputs and per-shard `W/screened/*.counts.json`.
- Order list (existing first, then new; this is the file order for every builder): the `files` array in `W/final/dedup_counts.json`
  if present, else the order in `W/dedup_g1.log` ("sigs <name>" lines).
- Pinned fetch lists: `experiments/t64_quality/g1_fetch_list_v1.json` (LFS sha256 + revisions), `g2_fetch_list_v1.json` (not used for G1).
- Provenance: `W/../acquisition_20261013/verified_source_inventory_v3.json`.
- Scripts (repo `/Volumes/NVM/AI Coding Projects/Tensor64`, run with `python3 -I`, `nice -n 10`, `taskpolicy -a -c utility`):
  `experiments/t64_quality/g2_build_root_v1.py`, `g2_locked_eval_v1.py`, format spec
  `docs/research_notes/2026-10-18_ddp_two_4090_receipt_v1.md` ("Large-corpus root format").
- Frozen tokenizer dir: the one named in g2_build_root_v1.py usage (vocab 8192); the script aborts if it is not 8192.

## Steps
1. Write `W/registry_g1_v1.json` per the g2_build_root_v1.py docstring: `sources` (name, license, revision; index = source_id),
   `shards` (filename -> lfs_sha256 from the fetch list; existing-portion files use the acquisition inventory sha), `policy`
   (rule_module_sha256 = sha256 of `experiments/t64_quality/g1_screen_v1.py` and its rule modules, marker_list_sha256 as the script expects).
   Licence column: Cosmopedia = "ODC-BY corpus; generator Mixtral-8x7B-Instruct"; others as in the inventory. Do not invent values:
   a missing sha/licence -> stop and report.
2. `g2_build_root_v1.py W/final <OUT_ROOT> <tokenizer dir> W/registry_g1_v1.json <files in order>` with
   `OUT_ROOT=/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018` (create-only; abort if it exists).
3. `g2_locked_eval_v1.py <OUT_ROOT> <tokenizer.json>`; keep its stdout in `W/locked_eval_g1.log`.
4. Verify with `zhash -r <OUT_ROOT>` (never perl shasum); save the list to `<OUT_ROOT>/SHA256SUMS.txt`.
5. Write `docs/research_notes/2026-10-18_g1_receipt_tables_v1.md` with numbers only: unique tokens and documents by source and by
   screened/deduped file (from `W/screened/*.counts.json` and `dedup_counts.json`), dedup losses (dropped / total), filter-rate table
   per source (examined, kept, below_edu_threshold, policy_excluded and each `reason:*`), locked-eval hit count (documents flagged),
   root path, SHA list path. No conclusions, no policy judgements. Commit only that doc (`git pull --rebase --autostash`, commit, push).

## Never touch
- Anything in `W/screened`, `W/raw`, `W/final` (read-only); running or paused processes (do not signal any pid, do not CONT/STOP);
  `W/stopped_pids*.txt`.
- Mac load rules: no more than 6 workers, no Qwen gateway, no tape/ZFS tools, nothing on WRX80, nothing under `~`
  (O-050: all outputs on NVM, no new hidden dirs/files).
- Other agents' uncommitted files in the repo; the Data Lead cursor `docs/research_notes/2026-10-18_data_lead_cursor.md`.
- Policy: do not change source lists, exclusions, thresholds, licences or the ordered file list.

## Receipt and stop
Reply to the Lead (w1:p5) AND the Data Lead (w1:p2): `herdr --session claude agent prompt w1:p5 "[peer luna-g1 via herdr; not the owner] ..."` and the same to `w1:p2`, with
commit hash, root path, SHA list path, locked-eval hit count, and anything that failed or looked inconsistent. Then stop.
On any script error, missing value, or mismatched count: stop and report; do not guess or work around it.
