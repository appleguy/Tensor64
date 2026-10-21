# Full retro scrape results v1 — 2026-10-21

**Snapshot:** 11:23 AM PDT, 2026-10-21. Mirror extraction and normalization are complete. StrategyWiki is still running in a resumable 12-hour chunk; counts below are an interim snapshot and the authorized Lead receipt is pending its completion or next stop.

## Summary

The five existing Internet Archive archives were fully extracted with `7zz` into the private scrape tree and verified against archive metadata. GameFAQs, Textfiles, and Data Crystal normalization processed 161,368 source documents/revisions, attempted 266,946 passages, and kept 226,739 full-run passages. The kept passages contain 3,104,732,227 characters, or an estimated 739,221,959 tokens at `characters / 4.2`. The cumulative site JSONL files hold 226,752 G1-shaped records, including 13 records from the earlier sample.

Source text, extracted files, API responses, request logs, progress state, and normalized JSONL remain outside Git at `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/`. This report and the scraper code are the only task artifacts in the repository.

## Method and provenance

GameFAQs guides were screened to retain guide prose, with headers, ASCII art, personal contact details, code, and forum/user content excluded. Textfiles retained English prose while excluding code, hex and uuencoded blobs, ASCII art, and cracking/exploit material. Data Crystal current and history XML were converted from namespace-zero wiki revisions to prose, excluding redirects, code, maps, and non-prose. G1 input rows carry source identifiers, archive item/member provenance or page/revision provenance, source group, rights note, and fetch time. Passage splitting follows the 500–20,000 character contract.

All token figures are estimates using `characters / 4.2`; the frozen tokenizer is unavailable on this Mac. The scraper emits the G1 screen input shape; the downstream G1 screening runtime itself was not run because its Mac dependencies are absent.

## Mirror output

| Source | Archive members/pages scanned | Eligible documents/revisions processed | Normalized source chars | Passages attempted | Passages kept | Kept chars | Estimated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| GameFAQs | 122,901 | 105,604 | 2,735,878,794 | 190,677 | 165,998 | 2,319,944,194 | 552,367,665 |
| Textfiles | 60,621 | 36,471 | 903,701,794 | 64,516 | 53,806 | 751,540,363 | 178,938,182 |
| Data Crystal | 19,293 revisions (1,165 archive members) | 19,293 | 89,796,384 | 11,753 | 6,935 | 33,247,670 | 7,916,112 |
| **Total** | **202,815** | **161,368** | **3,729,376,972** | **266,946** | **226,739** | **3,104,732,227** | **739,221,959** |

The counts above describe the completed full passes, not only the latest invocation. The Textfiles continuation launched after the Lead's response completed idempotently: 36,471 documents were already present and it added zero documents or duplicate rows. Its saved counts show all eligible files processed with the committed linear hex-dump detector.

### Passage and document exclusions

These are the normalizer's recorded exclusion-reason counts for each completed mirror pass; some source passages can carry more than one policy reason.

- **GameFAQs:** `below_500_char_minimum=249`; `code_or_markup=10,744`; `code_topic_lexicon=106`; `exploit_or_malware_instruction_marker=37`; `low_english_function_words=5,400`; `math_arithmetic_expressions=7,392`; `math_latex_or_symbols=2,053`; `math_lexicon_broad=4`; `math_lexicon_strict=110`; `non_english=868`; `non_english_accent_density=223`; `not_english_guide_prose=901`; `refusal_marker=239`; `too_short_for_signature=29`.
- **Textfiles:** `below_500_char_minimum=47`; `binary_payload=881`; `code_or_markup=4,494`; `code_topic_lexicon=248`; `cracking_or_exploit_content=86`; `cracking_or_exploit_path=1,606`; `hex_dump_blob=2`; `low_english_function_words=971`; `math_arithmetic_expressions=1,101`; `math_latex_or_symbols=1,885`; `math_lexicon_broad=18`; `math_lexicon_strict=212`; `non_english=35`; `non_english_accent_density=3,153`; `not_english_prose=1,115`; `refusal_marker=272`; `source_code_content=19`; `too_short_for_500_char_passage=130`; `too_short_for_signature=438`; `uuencoded_blob=78`.
- **Data Crystal:** `below_500_char_minimum=2,306`; `code_or_markup=158`; `code_topic_lexicon=98`; `low_english_function_words=2,757`; `math_arithmetic_expressions=1,509`; `math_latex_or_symbols=1,423`; `math_lexicon_broad=26`; `math_lexicon_strict=42`; `non_english=43`; `non_english_accent_density=7`; `not_english_prose=7,108`; `redirect=247`; `too_short_for_signature=100`.

### Verified archives

Each archive matched its Internet Archive SHA-1 metadata. The five archives total 1,136,314,429 compressed bytes and 6,071,168,983 unpacked bytes. Their extraction receipts record `7zz` extraction with three threads, create-only (`-aos`) behavior, and member-size verification.

| Archive | Members | Unpacked bytes | SHA-1 | Source and rights note |
|---|---:|---:|---|---|
| GameFAQs system guides | 67,278 | 2,119,596,842 | `e398bc50627218ea531926f2b5d9f30fd66f7e64` | [IA: gamefaqs_txt](https://archive.org/details/gamefaqs_txt); author-owned text, no blanket training license identified. |
| GameFAQs title guides | 55,695 | 1,778,753,419 | `83a6e8287b70dcda5c728dd48aed912a1ee79b0e` | [IA: gamefaqs_txt](https://archive.org/details/gamefaqs_txt); author-owned text, no blanket training license identified. |
| Textfiles complete archive | 60,618 | 1,758,850,182 | `9916877554635df71e604299e3e34328870afed1` | [IA item](https://archive.org/details/textfiles.com-complete-archive); rights vary by file, with no blanket license. |
| Data Crystal current dump | 1,158 | 214,093,800 | `723196b7f57e8c6345e1244a2111aa4634bd5038` | [IA item](https://archive.org/details/wiki-datacrystal.romhacking.net_wikid); GFDL 1.2 unless otherwise noted. |
| Data Crystal history dump | 7 | 199,874,740 | `5a86f39c1f57186bb7ac10906f5325bf1a5472b7` | [IA item](https://archive.org/details/wiki-datacrystal.romhacking.net_wikid); GFDL 1.2 unless otherwise noted. |

## StrategyWiki API status

The namespace-zero, nonredirect title enumeration completed in 116 batches and found 57,829 titles. The export is capped at 50 titles per API call, with one connection, a randomized 4–12 second delay, a 30–90 second pause every four requests, a strict 30-request rolling hourly cap, and no proxy or fingerprint rotation.

At this snapshot the continuous run is active in chunk 1, using `nice -n 10` and utility QoS. It has completed 150 of 1,157 export batches: 7,500 pages processed, 4,309 passages kept, and 17,576,922 kept characters (about 4,185,029 estimated tokens). The current detailed page ledger has recorded reasons including `below_500_char_minimum`, `low_english_function_words`, `code_or_markup`, math exclusions, `non_english`, and `too_short_for_signature`; these are partial while export continues.

Since the full run began, the API log records 266 HTTP 200 requests (116 enumeration plus 150 export batches) and four HTTP 503 retries, 270 attempts total through 11:20:50 AM PDT. The 503 responses arrived at 8:07–8:08 PM PDT on Oct. 20 after the requester's retry policy was exhausted; the crawler stopped and saved cursor batch 131. After a 15.07-hour backoff, the persisted cursor and shared rate ledger were checked: no StrategyWiki request was present in the previous hour. The run resumed at batch 131 at 11:13 AM PDT on Oct. 21 and has continued receiving HTTP 200 responses. The live state is `strategywiki/full_state.json`; progress is in `strategywiki/progress.log`.

There are 1,007 export batches remaining at this snapshot, a lower bound of 33.6 hours at the 30-request/hour cap. The background process automatically starts new 12-hour chunks until completion or a new stop response. No StrategyWiki 403/429 has occurred. No Lead receipt has been sent while the crawl remains active.

## TCRF access

TCRF stayed stopped after four HTTP 403 responses between 11:04:37 and 11:04:58 AM PDT on Oct. 20; no bypass was attempted and no TCRF text was collected. The official TCRF GitHub organization describes its repositories as wiki assets, and the search found no official complete database dump. The official [Download 2 page](https://tcrf.net/Download_2) returned HTTP 503 in the earlier direct check. A search of official TCRF, Internet Archive, and Wikimedia surfaces did not find a cheaper legitimate full-dump route as of Oct. 21. Unofficial mirrors were not used.

## Runtime and performance evidence

Mirror extraction used the compiled `/opt/homebrew/bin/7zz` with three threads. The completed GameFAQs pass processed 2,735,878,794 normalized characters over 4,877 seconds, about 560,949 characters/s (0.535 MiB/s). A CPU sample during the stalled Textfiles pass showed one core fully occupied in Python's regex engine on `art/DECUS/climber.txt` (342,167 bytes). The committed linear hex-dump detector scanned that file's 5,052 lines in 0.010 seconds, removing the catastrophic-backtracking hotspot.

An uncached sequential read of the five compressed archives measured the NVM volume at 490.50 MiB/s (1,136,314,429 bytes in 2.209 seconds) using a single-thread C reader with macOS `F_NOCACHE`. The end-to-end normalization rate is far below this read ceiling because it includes Python cleanup, per-file classification, policy filtering, and JSONL writes; the observed hotspot was CPU-bound. The specific pathological regex was fixed; a fresh end-to-end speed comparison is unavailable because the completed create-only corpus was not rewritten. This was one low-priority read while StrategyWiki was network-bound; no repeated disk stress run was made.

The code's 10 focused unit tests and `py_compile` passed in the prior implementation turn. This snapshot report contains no scraped text. Final request counts, page exclusions, throughput review, report update, and the authorized Lead receipt remain for the StrategyWiki completion/stop.

## Private output locations

- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/gamefaqs/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/textfiles/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/datacrystal/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/strategywiki/full_processed.jsonl` and `records/` (active full export); `strategywiki/normalized.jsonl` is still the earlier sample and will be rebuilt when the full export completes.
