# Luna task: conservative scrape of the robots-blocked retro sources (2026-10-20)

Owner decision (AskUserQuestion selector 2026-10-20 ~08:30 PDT, exact words): "Scrape anyway, with conservative and randomized settings. Work with z-archive project to improve state of the art OCR enrichment." Context: the sources are StrategyWiki (robots.txt disallows GPTBot), GameFAQs (HTTP 403), The Cutting Room Floor (HTTP 403), Textfiles.com (timeouts). Your report: docs/research_notes/2026-10-20_retro_pipeline_v1.md. Assigned by the T64 Data Lead; the owner has made the call to proceed despite robots.txt for this private research project, and asked for conservative, randomized settings.

## Goal / finish line
A resumable scraper per source (experiments/t64_quality/retro_scrape_v1.py + tests) and a first full or sampled run, writing raw pages to retro_20261020/scrape/<site>/ and normalized JSONL (G1 screen input schema, per-doc provenance: URL, fetched-at, revision/timestamp, licence or rights note) so the existing retro pipeline and g1_screen_v1.py  can screen it.
Politeness and safety rules (binding):
- ONE connection per site, random delay between requests uniform 4-12 s (plus occasional longer pauses), exponential backoff on 429/5xx, honor Retry-After, global cap per site per hour, run only from the Mac, a plain honest descriptive User-Agent with a contact string of the project (no browser impersonation).
- Prefer official bulk routes first: StrategyWiki and TCRF are MediaWiki sites, use Special:Export / the API (action=query, generator=allpages, prop=revisions) which is lighter than page crawling; Textfiles.com has per-section index pages; GameFAQs guides are plain-text FAQ pages (/faqs/ID); use Internet Archive mirrors when they carry the same material (GameFAQs 7z 0.69 GB, Textfiles 7z 0.42 GB, Data Crystal dumps) - those need no scraping at all, take them first.
- Do NOT circumvent active blocks: no IP/proxy rotation, no spoofed browser fingerprints, no CAPTCHA/Cloudflare bypass, no credential use. If a site answers 403/429 persistently after backoff, STOP that site and report the exact responses; the Data Lead will decide.
- Respect only what the owner waived (robots.txt); record the robots.txt state and the decision in each run's manifest.
Screen with the existing policy (English prose only; no code/hex/ASCII-art tables; strip templates, infobox, nav; GameFAQs: guides only, no forum/user text with personal data) and report per site: pages, chars, estimated tokens (frozen 8K tokenizer), keep rate, blocks encountered, total request counts and time. Write docs/research_notes/2026-10-20_retro_scrape_results_v1.md.

## Never touch
- WRX80; `/Volumes/NVM/Tensor64-Private/working/t64-corpus/{g1_20261018,g2_20261019,retro_20261020/ia,retro_20261020/screened}` (read-only); running processes; the Data Lead cursor; other agents' uncommitted files; `~`.
- Mac: nice -n 10, `taskpolicy -a -c utility`, at most 4 threads, RSS under 8 GB; no GPU use. Disk I/O is never held for tape or GLM (owner O-054). Outputs only under /Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/ (new subdirs, create-only) and the repo docs/experiments.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w8:p1 "[peer luna via herdr; not the owner] ..."` with commit hash, paths, counts, anything that failed or was blocked. Commit scripts, tests and reports only (no scraped/copyrighted text in git). Then stop.
