# Luna task: fetch lists and normalizers for Common Corpus slices and Common Pile picks (2026-10-20)

Owner (selector 2026-10-20 ~00:20 PDT) chose to fetch: Common Corpus slices and Common Pile picks. Owner P0 (exact words): "put the pedal to the metal for maximizing the size and quality of our training data set." Survey: docs/research_notes/2026-10-19_new_english_sources_survey_v1.md. Assigned by the T64 Data Lead. Deep-research standard: open the primary dataset cards/trees yourself, label claims REPORTED/ANALYTIC/HYPOTHESIS with locators.

## Goal / finish line
1. Pinned fetch lists (same schema as experiments/t64_quality/g3a_fetch_list_v1.json: name, repo, rev, path, size, sha256 from the HF tree/LFS, license) for:
   a. Common Corpus (PleIAs/common_corpus): English OpenCulture (books/newspapers) and OpenScience slices only, about 120-200 GB total; prefer shards whose rows are English and long-form; record the per-row fields (language, collection, license, date, title/id) in the card notes.
   b. Common Pile v0.1 picks (common-pile org): StackExchange (filtered), PubMed Central, Hacker News, public-domain books (only non-overlapping with PG-19), about 20-60 GB total; use the filtered variants where published.
   Write them as experiments/t64_quality/g4a_fetch_list_cc_v1.json and g4a_fetch_list_cp_v1.json (split each into 4 balanced parts p0..p3 files like g3b_fetch_list_p*.json if > 60 GB).
2. Normalizers: a script per source family that maps the source rows to the screen input schema used by experiments/t64_quality/g1_screen_v1.py (read it and normalize_quality_sources_v3.py: text, id, source_group, meta incl. origin_url/license/date). Test on a 1-5 MB probe sample per source with pytest. Make the screen's quality filter work for sources WITHOUT edu scores: propose (do not apply) a minimal extra filter set (language_score, length, repetition, OCR-garbage ratio for old books) with measured keep-rates on the probe samples.
3. Report: docs/research_notes/2026-10-20_general_sources_fetch_plan_v1.md with sizes, overlap risks with FineWeb/DCLM/Wikipedia/PG-19, expected yield, risks, and exact commands for me to run the fetch.

## Never touch
- Anything on WRX80 (I, the Data Lead, run all fetches/screens there); `/Volumes/NVM/Tensor64-Private/working/t64-corpus/{g1_20261018,g2_20261019}` (read-only; you may read screened samples for format); running processes; the Data Lead cursor; other agents' uncommitted files; `~`.
- Mac: nice -n 10, `taskpolicy -a -c utility`, at most 4 threads, RSS under 8 GB. Disk copies are never held for tape or GLM (owner O-054). Small downloads (metadata, 1-5 MB probe samples) are fine; no bulk payloads (I fetch those on WRX80 with a pinned list).
- Policy: English prose only; no code/assembly/hex, no math, no non-English, no persona/refusal text; per-doc provenance (source, URL/id, revision, licence, rights note) kept; NO licence gating (owner) but record rights status plainly. Do not change existing filters or thresholds.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w8:p1 "[peer luna via herdr; not the owner] ..."` (if that pane is gone, find the Data Lead with `herdr --session claude agent list`, name t64-data) with commit hash(es), file paths, counts, anything failed. Commit docs, scripts and tests (git pull --rebase --autostash, commit, push); no payloads. Then stop.
