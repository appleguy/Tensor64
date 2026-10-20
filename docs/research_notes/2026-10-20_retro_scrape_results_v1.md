# Retro corpus scrape results v1 — 2026-10-20

## Outcome

Implemented a resumable, create-only scraper and produced sampled, policy-screened JSONL under the private corpus tree. The sample contains 20 pages/files from accessible sources; 15 passed the English-prose screen, retaining 166,359 characters (about 39,608 tokens at the documented `chars / 4.2` estimate). TCRF remained blocked and contributed no text. This is a source sample, not a corpus-wide yield estimate.

Raw pages, mirror archives, request logs, manifests, and normalized JSONL remain outside Git at `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/`. No source text is included in this report or committed.

## Method and safeguards

The scraper is `experiments/t64_quality/retro_scrape_v1.py`; its offline tests are `experiments/t64_quality/test_retro_scrape_v1.py`. It uses a descriptive project User-Agent, disables environment proxy use, allows one in-flight request per host, waits a random 4–12 seconds between requests, pauses 30–90 seconds every four requests, caps each site at 30 requests/hour, honors `Retry-After`, and backs off exponentially on transient errors. A 403 receives one delayed retry, then that source stops. No proxy rotation, fingerprint impersonation, CAPTCHA or Cloudflare bypass, or credentials were used. The task-specific owner waiver for robots restrictions is recorded in each source manifest.

MediaWiki requests use `action=query`, `generator=allpages`, and revision content through the [MediaWiki Query API](https://www.mediawiki.org/wiki/API:Query) and [Revisions API](https://www.mediawiki.org/wiki/API:Revisions). Bulk Internet Archive mirrors were used for GameFAQs, Textfiles, and Data Crystal. The screen excludes short/non-prose, code-like, ASCII-art, personal-contact, and exploit-instruction material according to source-specific rules. Each normalized row carries source URL, fetch time, revision/timestamp where available, and license/rights notes.

The frozen 8K tokenizer runtime is unavailable on this Mac (`tokenizers` is not installed), so token counts below are estimates using `chars / 4.2`, not frozen-tokenizer measurements. The G1 screening runtime dependencies (`pyarrow` and `xxhash`) are also absent; normalized rows use the G1 screen input shape and the scraper applies the existing policy rules, but `g1_screen_v1.py` itself was not run.

## Sample results

Counts below describe the source result rows from the final sampled pass, not cumulative records retained across earlier resumptions. Keep rate is pages/files kept divided by those sampled.

| Source | Request events | Sampled | Kept | Characters kept | Estimated tokens | Access and rights |
|---|---:|---:|---:|---:|---:|---|
| StrategyWiki | 3 | 5 | 4 | 27,339 | 6,509 | API returned HTTP 200; revision-specific CC BY-SA 3.0/4.0 terms, attribution and share-alike retained. |
| GameFAQs | 2 | 5 | 5 | 110,823 | 26,386 | Two Internet Archive guide archives; author-owned text, no blanket training license identified. |
| Textfiles | 1 | 5 | 3 | 27,323 | 6,505 | Internet Archive mirror; rights vary by item, with no corpus-wide license identified. |
| Data Crystal | 2 | 5 | 3 | 874 | 208 | Current XML dump sampled; Internet Archive metadata reports GFDL 1.2 unless otherwise noted. The history dump was downloaded but not sampled. |
| The Cutting Room Floor | 4 | 0 | 0 | 0 | 0 | Robots endpoint and API returned HTTP 403 after retry; stopped without bypass. |
| **Total** | **12** | **20** | **15** | **166,359** | **39,608** | **75% of sampled pages/files kept from accessible sources.** |

The 12 request events include robots checks, API attempts, and mirror downloads; source-level event counts sum to 12. GameFAQs and Data Crystal direct robots checks had previously returned 403; Textfiles’ direct robots check timed out. Those direct sources were not crawled: the task waiver was applied only to robots restrictions, and Internet Archive mirrors were used. StrategyWiki’s robots file returned 200 and disallows GPTBot; the owner waiver is recorded in its manifest. TCRF’s robots/API responses were 403; access stopped after the retry.

One StrategyWiki page had already been normalized for the same revision with different extracted text. The earlier record was preserved by the create-only rule, and the new raw revision response remains available for review. This is why the source’s current-pass row count differs from cumulative manifest counts. A later run summary will expose current-pass counts separately from accumulated records.

## Verified mirror archives

Each downloaded archive matched its Internet Archive SHA-1 metadata.

| Source archive | Size | SHA-1 | Metadata |
|---|---:|---|---|
| GameFAQs system guides | 397,964,881 B | `e398bc50627218ea531926f2b5d9f30fd66f7e64` | [Internet Archive item](https://archive.org/details/gamefaqs_txt) |
| GameFAQs title guides | 295,972,874 B | `83a6e8287b70dcda5c728dd48aed912a1ee79b0e` | [Internet Archive item](https://archive.org/details/gamefaqs_txt) |
| Textfiles complete archive | 416,339,465 B | `9916877554635df71e604299e3e34328870afed1` | [Internet Archive item](https://archive.org/details/textfiles.com-complete-archive) |
| Data Crystal current dump | 18,978,316 B | `723196b7f57e8c6345e1244a2111aa4634bd5038` | [Internet Archive item](https://archive.org/details/wiki-datacrystal.romhacking.net_wikid) |
| Data Crystal history dump | 7,058,893 B | `5a86f39c1f57186bb7ac10906f5325bf1a5472b7` | [Internet Archive item](https://archive.org/details/wiki-datacrystal.romhacking.net_wikid) |
| **Total** | **1,136,314,429 B** | | |

StrategyWiki licensing is described on its [license page](https://strategywiki.org/wiki/StrategyWiki:License). No blanket reuse/training license was identified for GameFAQs guides or Textfiles files; their normalized records carry that limitation. Data Crystal license metadata is preserved with per-page exceptions.

## Runtime, outputs, and limits

The successful mirror-acquisition pass took 180.93 seconds; a cache-reuse sampling/normalization pass took 12.18 seconds. A prior attempt ended after downloading the first archive due to an internal `NameError`; the code was fixed and the task resumed without overwriting source files. Completed passes were run with `nice -n 10`, `taskpolicy -a -c utility`, and one thread. Recorded peak RSS was 216,449,024 B for the acquisition pass and 674,267,136 B for cached processing, both below the 8 GiB ceiling. From first request to final summary the run window was 11:04 AM–11:15 AM PDT.

Normalized inputs are at:

- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/strategywiki/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/gamefaqs/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/textfiles/normalized.jsonl`
- `/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/scrape/datacrystal/normalized.jsonl`

The OCR-enrichment work remains separate from this scrape deliverable. This task supplies a small, provenance-bearing text sample for downstream corpus experiments; it does not claim an OCR quality improvement or a completed held-out OCR evaluation.
