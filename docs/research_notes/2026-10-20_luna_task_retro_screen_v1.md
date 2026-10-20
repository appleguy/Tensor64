# Luna task: screen the fetched Internet Archive retro-magazine text (2026-10-20)

Owner exact words: "Let's also add retro gaming and retro computing training data sources" and "Nintendo power is great to include, and similar magazines!!". Assigned by the T64 Data Lead. Continuation of zd 20261020-065224-4da9 (your report docs/research_notes/2026-10-20_retro_pipeline_v1.md, commit 79d3bde).

## Goal / finish line
The Data Lead fetched all 536 IA text derivatives (sha1-verified, 272 MB, 18 items) to /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/ia/<identifier>/<file> (read-only for you). Produce screened training input from them:
1. One derivative per issue (prefer DjVuTXT; fall back to hOCR then OCR Search Text; never double-count an issue); per-issue provenance (identifier, title, issue/date parsed from the filename, derivative used, origin_url, rights note from retro_fetch_list_v1.json, source_group "retro_magazine" or the right group for manuals/guides). Extend retro_source_pipeline_v1.py (new subcommand `ia`, keep `local`/`probe` behaviour and tests green) to walk the ia/ tree and apply your OCR clean-up, segmenting issues into bounded prose passages (about 500-20,000 characters) so the length gate works.
2. Run the existing policy screen (g1_screen_v1.py, `normalized_g1_v1`), no edu threshold. Output to /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/screened/ (create only; same JSONL schema as the G2 screened files: text, id, source_group, meta, plus sig if the screen adds it) with per-file counts.json.
3. Report docs/research_notes/2026-10-20_retro_screen_results_v1.md: per item: issues, passages, chars, estimated tokens (frozen 8K tokenizer at /Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1 if loadable, else chars/4.2), keep rates, top policy-exclusion reasons, OCR-garbage ratio before/after, 10 random kept passages shown per item class (verbatim, short), and a list of items that should be dropped for OCR quality with the evidence. Numbers and evidence only.
Rights: record per doc; the owner does NOT gate on licence. Policy otherwise unchanged (English prose only; no code/hex/math; persona/refusal flagged by the existing screen).

## Never touch
- WRX80; `retro_20261020/ia` and `ia_fetch.log` (read-only); anything under `g1_20261018/`/`g2_20261019/`; running processes; the Data Lead cursor; others' uncommitted files; `~`.
- Mac: nice -n 10, `taskpolicy -a -c utility`, at most 4 threads, RSS under 8 GB. Disk I/O is never held for tape or GLM (owner O-054).

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w8:p1 "[peer luna via herdr; not the owner] ..."` with commit hash, output path, token estimates and anything that failed. Commit script, tests and the report (git pull --rebase --autostash, commit, push), no data. Then stop.
