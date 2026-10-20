# Luna task: full retro mirror extraction and StrategyWiki run (2026-10-20)

Continuation of zd 20261020-105415-33b2 (report docs/research_notes/2026-10-20_retro_scrape_results_v1.md, c6a28cc). Owner exact words (selector 2026-10-20): "Scrape anyway, with conservative and randomized settings." and "Retro use: own family, upsampled". Assigned by the T64 Data Lead. Your first pass only sampled ~20 pages; now do the full runs.

## Goal / finish line
1. Mirrors (no scraping needed): extract the already-downloaded IA archives (GameFAQs system guides 398 MB + title guides 296 MB, Textfiles complete 416 MB, Data Crystal current+history dumps) fully with `7zz` (/opt/homebrew/bin/7zz) into retro_20261020/scrape/<site>/extracted/ (create-only) and normalize ALL text: GameFAQs guides only (strip headers/ASCII-art boxes/tables, no forum text, no email addresses or personal data in headers), Textfiles prose only (English; drop ASCII art, source code, hex/uuencode blobs, cracking/exploit material), Data Crystal pages (wiki markup -> prose; drop hex tables/memory maps/code). Segment into passages 500-20,000 chars; JSONL in the G1 screen input schema with per-doc provenance (archive item, member path, rights note); source_group per site.
2. StrategyWiki: full run via the MediaWiki API/Special:Export, batching titles (up to 50 per request), same politeness rules as before (one connection, 4-12 s random delay, backoff, honest UA, no circumvention; stop on persistent 403/429 and report). Namespaces: main only (game guides), skip redirects/templates/talk. Resumable (state file), runs in the background with nohup on the Mac at utility QoS; log progress to retro_20261020/scrape/strategywiki/progress.log; if the estimated wall time exceeds 12 h, state it in the report and run in chunks.
3. TCRF stays stopped (HTTP 403 persists, no bypass). Report any cheaper legitimate route (an official dump on IA/Wikimedia mirror) instead of scraping.
4. Report docs/research_notes/2026-10-20_retro_scrape_full_results_v1.md: per site files/pages, chars, token estimate (chars/4.2 unless the frozen tokenizer loads), exclusions with reasons, request counts/timing, blocks. Commit scripts/tests/reports only (no scraped text).

## Never touch
- WRX80; g1_20261018/g2_20261019; retro_20261020/{ia,screened,ocr_enrichment_pilot_20261020_v1}; running processes; the Data Lead cursor; others' uncommitted files; `~`.
- Mac: nice -n 10, `taskpolicy -a -c utility`, at most 4 threads, RSS under 8 GB; no GPU. Outputs only under /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/ and the repo docs/experiments.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; send it when the mirror extraction is done AND when StrategyWiki finishes or is stopped: `herdr --session claude agent prompt w8:p1 "[peer luna via herdr; not the owner] ..."` with commit hash, paths, counts, blocks. Then stop.
