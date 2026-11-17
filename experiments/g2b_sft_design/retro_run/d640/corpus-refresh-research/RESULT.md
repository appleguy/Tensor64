Incomplete: pass 138 — expanded quality scan is processing CC group5; full source and final gates incomplete.
Pass 105 snapshot: CC 122 / 8,566,933 / 11,805,576,417; FineWeb 4 acquired files / 3,250,736 / 4,053,214,728; DCLM 4 / 3,112,000 / 5,168,153,410; Cosmopedia 4 / 1,505,156 / 1,363,301,463. Quality worker PID 66412 is reading DCLM shard 1; results pending.

Incomplete: pass 87 corrected heldout200 discovery and confirmed zero exact 13-gram hits on one shard; full build, schema agreement, global dedup, quality and full-set decontamination remain.
Incomplete: pass 86 found zero exact 13-gram hits in the ten-shard sample against available refs; heldout200/full-corpus scans, all-320 dedup, quality and M1/M2 remain.

ArcadeRTFM machine database: 4,320 unique JSON records, 9.145MB, 6,382,586 D640 tokens measured from per-record serialization with tokenizer SHA 27ac228a…c611 (CC0 applies to this database only; not linked manuals). Pan Docs adds 107,350 measured D640 body tokens under CC0. Combined confirmed local-source retro corpus ~6.49M tokens before cross-source dedup. At a 4x repetition budget it supports only ~0.40% of 6.5B and ~0.20% of 13B; at 5% share it repeats ~51x/~102x. Not enough for substantial retro steering. Evidence `sources/S129.md` and `S133.md`; reproducible data/script reside under shared tmp.

Magazine scans and manuals are not cleared; do not use GameFAQs/textfiles/retro_docs absent per-item rights. Broad candidates still need exact D640 global dedup and source-level licenses; heldout eval scan only samples 250k docs/source. M1 queued, no review, M2/saturation/integration pending.


Pass 35: MAME upstream COPYING confirms only its `hash` data directory is CC0, not all MAME code/media; software lists are XML metadata (S291). This is a newly identified retro-domain candidate; size and practical unique D640-token yield remain unmeasured, so recommendation remains incomplete.

Pass 36: measured MAME 0.289 full hash XML data: 777 files/113,791,214 bytes; 67.503M tokens raw XML, but only 4.742M content-field tokens across 141,893 records and 4.612M after exact record dedup. It is sparse metadata; CC0 of hash directory does not demonstrate individual prose provenance, and no ROM/media are part of candidate. Candidate pool (ArcadeRTFM + Pan Docs + MAME dedup) is ~11.10M D640 tokens pre-cross-dedup, insufficient for substantial retro mix at conservative <=4 exposures. OSGL CC0 open-game description corpus newly identified, not yet measured. Still incomplete; M2/integration/saturation remain outstanding.

Pass 37: OSGL current repo snapshot (commit fc981264…, 2026-10-10) has 2,063 entry Markdown files; raw entries total 903,338 D640 tokens, including tools/frameworks/metadata. CC0, but contemporary OSS focus, erroneous/outdated-data caveat and small scale make it only an auxiliary source, not meaningful retro supply. Earlier 1,486/site-2021 figure was stale. Still incomplete.
Correction: Pass 35 cited an unrelated pre-existing S291 for MAME docs; correct saved MAME doc is S293. MAME COPYING is S292.

Pass 38: 101 BASIC Computer Games is a high-relevance lead but only 516,230 D640 tokens; its 1975 DEC printing itself says copyright DEC, and games credit distinct contributors. Ahl public-domain release is reported secondhand, while rights in contributor submissions/DEC edition are unconfirmed. Exclude until rights instrument/chain confirmed; archive hosting is not a license. Core confirmed retro pool remains ~11.1M raw tokens before cross-dedup/quality cuts, insufficient for meaningful training share. Still incomplete.

Pass 44: Libre Arcade has detailed per-file licensing but is small and mixed; Homebrew Hub is metadata/game binaries with individual title rights; retro_docs/Manx manual sources do not offer blanket training licenses. No new adequate retro prose corpus. Primary details: `sources/S319.md`–`S323.md`. Saturation 0/3; M1 unreviewed; M2/integration pending.

Pass 45 measured a compact licensed retro prose lead: Learn6502 CC BY 4.0 tutorial = 12,377 raw D640 tokens; historical MAME docs repo CC0 = 107,811 raw tokens; full RST and tokenizer method in `sources/S328-mame-docs/` and `count_retro_docs_pass45.py`. Together they are only ~0.00185% of 6.5B unique tokens before filtering or overlap. Prog8 manual is a 174,397-token GPL-3 candidate but scope requires content-level review. The licensed retro prose shortage remains unsolved. Full findings and sources: `CURSOR.md`, `SOURCES.tsv`, `SEARCHES.tsv`, `sources/S324.md`–`S329.md`.
M1 status transmission is now verified: Beads comment `6607074f-fe60-5a8b-a5ae-4b58cceaccec` and Agent Mail section to tensor64-lead. Draft queue file exists, but no observed PaperclipWeb run output/review yet. M2 and integration remain pending.

Pass 46 incorporates `experiments/g2b_sft_design/decontam/decontam13.py` (main `25682dbb`, Bead `t-train.30`) as the required exact-overlap filter: stream all final source shards, index all eval variants/fields (including answer/reference), drop a document on a verified exact 13-token window, save manifest and audit hits. It is not semantic decontamination and the prior 250k/source scan is only a sample. Three DCLM answer/reference-side hits remain review/exclusion candidates; most other exact hits are question/title fragments. Primary papers S330-S333 support separate exact/approx dedup and explain lexical/semantic contamination limits.

Pass 47: primary evidence S334-S336 shows repetition risk depends on sparse architecture and concentrated repeats; the MoE study flags degradation beginning around 4x in its setup, not a universal D640 limit. Full notes: `sources/S334.md`–`S336.md`; query log and synthesis: `SEARCHES.tsv`, `CURSOR.md`.

Pass 48: new leading supplement candidate is canonical PleIAs/SYNTH (CC BY 4.0): source paper tests a 13B-total/1B-active MoE on about 50B tokens; dataset scale is about 75B Pleias tokens, 80% English by sample count, not D640 tokens. Truncated-answer user report requires raw-data quality audit. See sources/S337.md–S343.md and S345.md–S349.md, SEARCHES.tsv, and CURSOR.md.

Pass 48 update: SYNTH paper reports a 600M comparison favoring its synthetic curriculum over FineWiki/FinePDFs-Edu at those recipes, plus its own heldout-entity scan; not a D640-quality/decontamination substitute. 20-row viewer preview tokenized with frozen D640 8K tokenizer: 22,632 query+reason+answer tokens; sequential, partial API sample only. Truncated-answer user report could not be reproduced (linked viewer 429).

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — quantifying model-specific unique capacity and judging synthetic-vs-web mix requires source-level evidence and data validation.


Pass 49: Official SYNTH repo and schema support pinned shard checksums and stratified audit; no dedup rate, unique D640 capacity, or Tensor64 decontam result was found. User truncation report remains unverified; keep SYNTH as a canary/supplement pending raw-Parquet QA and global dedup. Sources `S350.md`–`S354.md`; one additional five-query round, saturation 0/3. M1/M2 and integration still pending.


Pass 50: Common Corpus materially expands the licensed-base shortlist: paper reports ~1.999T PleIAs-token corpus with per-document licensing/provenance, but no D640 capacity or global cross-source dedup guarantee; own D640 tokenization, whitelist, dedup, and heldout filter remain mandatory. Official viewer's Parquet scan failed at 430MB/300MB cap, favor streaming shards. Sources `S355.md`–`S358.md`; 1 new five-query round; saturation 0/3.


Pass 51: Prior Tensor64 G4a Common Corpus manifests enumerate 320 mixed shards (~133 GiB) at old revision `307910e4`; the plan explicitly requires row-level filtering and has no license gating. It is not a fetched/validated corpus or capacity result; do not reuse as-is. Sources `S359.md`–`S360.md`; 1 five-query local search round, saturation 0/3.


Pass 52: ICLR edition has 968.76B English and 1.13851T PD PleIAs tokens; inclusion-exclusion lower-bounds English∩PD at 108.62B in that edition, not D640 unique capacity. Latest card is 2.267T vs paper 1.999T; resolve revision. HF user report flags 450 schema-mismatched Parquet files; require schema-normalizing shard audit. Sources `S361.md`–`S364.md`; 1 five-query round, saturation 0/3.


Pass 53 correction: current official API SHA `307910e4` equals the G4 manifest SHA; those 320 shards are a selected subset of 10,000 current Parquet files, not an obsolete snapshot or completed fetch. Card/paper token totals still disagree at same reported SHA (measurement semantics unresolved). Schema mismatch report has no visible maintainer resolution. Sources `S365.md`–`S366.md`; 1 five-query round; saturation 0/3.


Pass 54: One pinned Common Corpus shard (70,697 rows) contains 96.60M English PleIAs tokens; exact PD+CC0 labels total 68.57M (~71%), measured from metadata only. Not D640 tokens or unique capacity; no dedup/decontam. Common Pile paper adds global fuzzy dedup and controlled 1.7B comparison outperforming Common Corpus among open datasets; new quality rival. Wikimedia notes share-alike obligations; strict license whitelist required. Sources `S367.md`–`S370.md`; `count_cc_shard_metadata_pass54.py`; 1 five-query round; saturation 0/3.


Pass 55 new result: full 320/320 G4a Common Corpus metadata scan yields 24.603B English exact-label PD+CC0 PleIAs tokens (24.541B exact PD), from 33.734B English tokens; see `cc_g4a_manifest_metadata_pass55.json`. Metadata-only, no document text, D640 token conversion, unique dedup, quality audit, or heldout scan. Retry cleared both transient timeouts. Candidate remains unvetted and goal incomplete.


Pass 57 result: strict English+Written+exact PD/CC0 in the pinned 320-shard Common Corpus subset is 23.176B PleIAs tokens (23.122B exact PD, 54.8M CC0). Script/report `count_cc_g4a_manifest_written_license_pass57.py`, `cc_g4a_manifest_written_license_pass57.json`; not D640-tokenized or de-duplicated, not legal verification.


Pass 58: with the exact D640 tokenizer SHA, one pinned Common Corpus shard produced 87.263M English Written exact-PD/CC0 D640 tokens after within-shard exact-document dedup (10,604 unique docs); tokenizer ratio 1.271x vs PleIAs metadata on this shard. This is not a global or representative capacity estimate. See `cc_sample_d640_tokenization_pass58.json` and S381; goal remains incomplete.


Pass 59 exact 13-D640-token heldout scan of the one measured shard found zero verified matches across `loop_eval_questions95`, `fixed95_references`, `panel391`, and `blind_screen_128_prompts`. This is sample-only; paraphrase/semantic leakage and all other corpus documents remain unchecked. See `cc_sample_decontam_pass59.json` and S385; do not call the candidate decontaminated.


Pass 60: measured three additional G4a shards using frozen D640 tokenizer; output `cc_shard_samples_pass60.json`, scanner `scan_cc_shard_samples_pass60.py`. Across partitions 2–4: 305.58M exact-within-shard unique-document D640 tokens; adding prior partition-1 slice gives 392.84M observed, not cross-shard/global unique. New literature supports caution on MoE repeats but mixture studies show no universal one-epoch limit. Sources S386–S388. Saturation 0/3; M1 review/M2/integration still pending.


## FINALIZE provisional verdict (2026-11-17)
Standardization candidate: revision-pinned Common Corpus G4a, English+Written, exact Public Domain/CC0 only; not production-ready pending global unique-yield, legal/provenance, and complete heldout decontamination gates. Four measured sample shards provide 392.84M within-shard exact-document-unique D640 tokens, not globally unique capacity. Extrapolating their 1.2615 D640/PleIAs-token ratio to the exact 23.176B English Written PD/CC0 PleIAs metadata count gives ~29.24B D640 tokens, only a rough projection before global dedup/quality/decontamination; if fully usable, 6.5B/13B would consume ~0.22/~0.44 of this pool (not epochs/repeats). FineWeb-Edu remains a quality benchmark/fallback; DCLM-Baseline is excluded based on its research-only terms in prior evidence; SmolLM subcorpora overlap and are not additive unique supply. No responsible final 6.5B/13B source epoch totals are possible until globally unique eligible pool and shares are measured.

Build sequence, gates, and unknowns are in CURSOR.md. Integration item: `b-b1lv7` (tensor64-lead, integrate). Sources: 141 logged source rows (142 physical lines including header); newly added primary sources S386–S393. The FINALIZE web-search round was run and five official/primary pages were opened, but the required ChatGPT Web Extra High final follow-up in the M1 thread is unavailable in this environment; therefore the research goal remains incomplete and the native goal stays active.


## Illustrative one-pass mix arithmetic (not yet a production recipe)
Using the two currently rights-cleared local retro assets only (ArcadeRTFM database 6,382,586 + Pan Docs 107,350 = 6,489,936 D640 tokens, before cross-source dedup), include each retro token once. At 6.5B total that is 0.09985% retro / 99.90015% broad base; at 13B it is 0.04992% / 99.95008%. This avoids replaying the known retro pool, but is too little to claim substantial retro steering. Reaching 5% would require 50.1x replay at 6.5B and 100.2x at 13B, a poor fit with MoE repetition evidence. Therefore no feasible safe and meaningfully retro-steered final mixture is currently evidenced. Do not silently fill the old retro slot with rights-uncleared GameFAQs. Increase retro share only after locating additional rights-cleared unique material and measuring its deduplicated D640 yield, or after owner explicitly accepts higher repetition risk.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires resolving Web milestone access and turning projected candidate capacity into a measured globally deduplicated/decontaminated mixture with defensible shares and exposure.

### Pass 61: VGHF Computer Entertainer (S399–S403)
The rights-holder collection record states a full digitized run, CC BY 4.0 with VGHF attribution, and 102 issues (plus 3 volumes); the archive search resolves to 102 documents and two folder records. An individual item record embeds a downloadable unrestricted PDF descriptor and 18.2 MB length; one Commons sample PDF is text-extractable, but this is not evidence that every issue has OCR or that Commons hosts the full run. Exploratory guessed download endpoints return 403, and no PDF corpus/token count was obtained. Treat this as a high-priority rights-cleared retro candidate—not yet included in measured supply. Cards S399–S403 and matching D lane copies.

### Pass 62 — VGHF Computer Entertainer
The full 102-issue public-download set was retrieved through VGHF's item download API and machine-text extracted. Frozen D640 tokenizer output: 3,795,445 tokens, zero exact duplicate extracted documents, 16.76M chars. Repro artifacts: `vghf_102_item_manifest_pass62.tsv`, `vghf_102_item_measurement_pass62.json`, `measure_vghf_102_pass62.py`; source cards S404-S408 and PDF/OCR sample S404.

Combined with the preexisting ArcadeRTFM + Pan Docs figures, the raw additive upper bound is 10,285,381 tokens (not cross-deduplicated). That is only 0.1582%/0.0791% of 6.5B/13B; 5% share would replay about 31.6x/63.2x. It strengthens source rights/relevance but does not yield a meaningful low-replay retro fraction. OCR and contamination quality remain unverified; no production inclusion until QA, dedup, heldout exclusion, and attribution metadata are applied.

Current source log: 156 opened-source records (157 physical lines including header); Pass 62 added S404–S408. M1 review and same-thread M2 ChatGPT Web round remain incomplete, so no saturation/stop claim is made.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires more rights-cleared retro supply and corpus-wide OCR/near-dedup/decontamination QA, plus the unavailable same-thread Web milestone review.

### Pass 63 — VGHF exact decontamination
Compared all extracted VGHF issue text against 13-token exact shingles from every available question/prompt/answer/reference/source-passage field in the sealed loop_eval_questions95, fixed95, panel391 and blind-screen128 fixtures. The 102-document corpus contained 3,634,243 unique 13-grams and yielded zero matching documents (receipt and script: `vghf_eval_scan_pass63.json`, `scan_vghf_eval_pass63.py`; fixture hashes included). The existing holdout lineage establishes heldout200 as 95 fixed + 105 panel items drawn from fixed95 and panel391. This is a positive exact-overlap screen, not semantic/paraphrase clearance or OCR-noise-proof clearance.

OCR quality remains an open gate: adjacent historical digitization research shows searchable raw OCR can have meaningful word error. None of those benchmark rates transfer to VGHF. See S409-S412. Do not treat all extracted text as clean without a page-level sampled audit.

Current source log: 160 opened-source records (161 physical lines including header); Pass 63 added S409–S412. Integration remains `b-b1lv7` (`tensor64-lead`, integrate). M1 review/M2 Web follow-up remain outstanding; no saturation or stop condition is claimed.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work is stratified OCR/near-dedup/semantic decontamination, identifying more rights-cleared retro volume, and completing the required Web reviews.

### Pass 64 — visual OCR spot-check
Convenience sample: issue first pages from 1982/1984/1988/1990 plus page 8 from three 16-page issues (7 pages of 1,632). In these renders, printed text is generally legible and two-column reading order looks usable, but this was not a random or ground-truth transcription study. No WER/CER or corpus-wide quality claim is justified; tables, ads, names, page-order effects, and OCR noise remain open. Keep VGHF material gated on a reproducible stratified page sample with manual ground truth and thresholds. OCR QA methods S413-S415.

Current source log: 163 opened-source records (164 physical lines including header); Pass 64 added S413–S415. M1 review/M2 Web follow-up remain outstanding, so no saturation/stop claim is made.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires stratified ground-truth OCR/near-dedup/semantic decontamination, further rights-cleared retro supply, and completing required Web reviews.

### Pass 65 — independent OCR disagreement screen
Seed 65 selected two issues per volume grouping (9 volumes), then a uniform random page from each (18 pages). Embedded PDF text and Tesseract 5 output had median normalized word-bag F1 0.970 (mean 0.947, minimum 0.710); low values were concentrated in dense release/availability tables. Sequence edit rate is not valid OCR accuracy here because different column-reading order dominates. Files `vghf_ocr_sample_pass65.tsv`, `vghf_ocr_sample_pass65.json`, and both scripts preserve the measurements. This is an anomaly/engine-disagreement screen, not a ground-truth quality estimate. Use article-level segmentation, remove mail-order/ad boilerplate and poorly ordered tables, and require a stratified manual transcription QA before the source enters training.

Current source log: 166 opened-source records (167 physical lines including header); Pass 65 added S416–S418. M1 review and M2 Web follow-up remain incomplete; do not mark saturation or stop condition met.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work is manual ground-truth OCR and content cleanup, global dedup/semantic contamination, broader retro volume, and Web milestone completion.


### Pass 66 — rights-cleared retro magazine candidate check
Search/open records: `sources/S419.md`–`S421.md`; query log in `SEARCHES.tsv`; 169 opened sources total. Classic Computer Magazine Archive exposes 35 Creative Computing issues as full text, but does not establish reuse permission. A third-party archive reports David Ahl's public-domain declaration, but this is not primary rights evidence or confirmation that contributor/third-party contents are included; do not ingest pending rights-holder verification. VGHF's official CC BY 4.0 record supports the measured Computer Entertainer corpus only. No adequate new retro corpus found; known additive pool is 10,285,381 D640 tokens pre-dedup/filtering. Continue rights/coverage verification, global unique-capacity audit, OCR validation, and search.

M1 review and M2 Web follow-up remain incomplete; do not claim saturation or stop condition met.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires rights scope verification, sufficient unique-token sources and global decontamination, plus required Web reviews.


### Pass 67 — Creative Computing chain-of-title check
Primary records now contradict blanket reuse assumptions: VGHF's official catalog says it holds a partial 45-issue collection and places Ziff Davis's acquisition around June 1982; a contemporaneous 1984 Creative Computing article says the acquisition occurred in 1981. The reported public-domain statement concerns Ahl's works and has not been found as a primary source; it cannot clear the whole magazine, contributors, embedded content, or post-acquisition issues. Exclude this candidate pending rights-holder documentation. See `sources/S422.md`–`S423.md` and query log. No new eligible corpus or D640 yield; measured known retro remains 10,285,381 additive tokens before dedup/filtering.

M1 review and M2 Web follow-up remain incomplete; no saturation/stop claim.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires rights/unique-yield closure across sources, exact and semantic contamination checks, and required Web rounds.


### Pass 68 — adjacent retro-magazine leads and preservation rights
A newly found 1979–85 Computing Today archive is topical but has no reuse grant; exclude it absent rights-holder authorization. Game Preservation Society policy confirms that preservation/archive display does not itself convey rights and quoted source works retain their own rights. A secondary MHDL guide describes older, mostly pre-1964 media trade periodicals with public-domain research and OCR downloads, but the accessible collection page did not expose the corpus and this era/domain is only adjacent; not measured or included. Sources S424-S427; 175 opened-source rows total. No new eligible D640 capacity.

M1 review/M2 Web follow-up remain incomplete. Search saturation is 0/3; no stop condition.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work needs rights-clear, measured base/retro capacity, global dedup and contamination audit, and required Web milestone rounds.


### Pass 69 — release structure and open-base candidate comparison
Common Pile is confirmed as a serious open-text alternative: official release separates raw 8TB/30-source data from 31 filtered/deduplicated source artifacts; NeurIPS reports Comma 7B experiments at 1T and 2T *exposure*. These are not D640 unique-token capacity or safe-epoch proof. Common Corpus remains the leading base candidate on claimed per-document provenance and permissive/public-domain scope, but current measured D640 evidence is only small-shard extrapolation, not globally unique capacity. No final mix can yet be supported. Sources S428-S431; 179 opened sources.

M1 review/M2 final Web round are still outstanding; saturation 0/3.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — decisive work remains actual streaming/tokenizer/global dedup, per-row rights/quality filters, exposure modeling, and required Web integration.


### Pass 70 — Common Corpus D640 exact uniqueness, ten-shard subtype
Measured all ten `subset_100_2` parquet paths in the 320-shard pinned G4a manifest. Within this subtype, strict English+Written+exact PD/CC0 selection yields 115,952 rows; 672 exact duplicate docs (including 248 cross-shard); 115,280 unique documents; 982,502,698 globally exact-document-unique D640 tokens (tokenizer SHA `27ac228a…c611`). This is only 10/320 shards and one shard subtype; no near-dedup, quality, semantic, or eval filtering. It does not verify the total 320-shard unique pool.

Using the sample D640/PleIAs ratio 1.263876 on the exact metadata count 23,176,476,202 PleIAs tokens for all 320 English+Written+PD/CC0 rows projects ~29.29B D640 tokens. This agrees with the earlier 4-shard projection (~29.24B) but remains unverified: shard subtypes may have different tokenization ratios, and the estimate is before full cross-shard/cross-source dedup and quality/heldout removals. It would be 4.51x/2.25x the 6.5B/13B run budgets only if the projection holds; not a safe epoch claim. Run artifacts/scripts: `cc_random_shard_sample_pass70.*`, `cc_shard6_measurement_pass70.*`, `cc_exact_dedup_subset1002_pass70.*`.

New primary source evidence: Common Pile's own training README provides per-source repeat rates and explicitly warns tokenizer counts can change; a preprint testing dense 34M–344M models finds unique-data penalties scale with model/compute, with no direct D640 MoE/Engram safe-repeat threshold. Sources S432-S434.

M1 review and M2 Web round remain incomplete; saturation 0/3.


Pass 71: the Common Corpus report’s duplicate claim is limited to early experiments and methods (metadata/source-level dedup); it is not a global dedup receipt. Dataset-card token_count is tokenizer-specific, and a user reports schema drift across 450 files. Pin/normalize schema, count each manifest shard, then globally exact-deduplicate text under D640 before projecting capacity. Sources S435-S437.


Pass 72: one additional shard (`common_corpus_1/subset_1_1.parquet`) yielded 86.749M exact-unique D640 tokens from 10,677 exact-unique eligible documents. Its D640/PleIAs ratio (~1.266) is close to the ten-shard `subset_100_2` sample (~1.264), but this is still one shard vs another subtype sample; no full-corpus extrapolation is validated. Receipt/script in `cc_measure_single_shard_pass72.json` / `.py`.


Pass 73: a second large shard from Common Corpus folder 1 measured 86.230M D640 tokens from 10,565 exact-unique eligible docs, close to 86.749M in the first shard. This supports stability only within two sampled folder-1 files; global capacity and dedup remain unverified. See `cc_measure_single_shard_pass73.json` / `.py`.


Pass 74: a shard from collection folder 2 had 102.849M D640 exact-unique tokens, ~18.6% above the two sampled folder-1 shards. This reinforces that subtype- and collection-stratified measurements are necessary; tokenizer-ratio similarity does not eliminate source yield variation. Receipt/script `cc_measure_single_shard_pass74.json` / `.py`.


Pass 75: folder 3's sample shard yielded 98.376M D640 exact-unique tokens across 12,018 eligible docs. Three sampled folders span 86.2M–102.8M tokens/shard; not a probability-weighted full-manifest estimate and no cross-shard dedup. Receipt/script `cc_measure_single_shard_pass75.json` / `.py`.


Pass 76: folder 4 sample yielded 96.075M exact-unique D640 tokens from 11,039 eligible documents. Four samples across folders 1–4 average 96.05M and span 86.23M–102.85M; this is not a representative estimator of the full 320 shards. See `cc_measure_single_shard_pass76.json` / `.py`.


Pass 77: folder 5 yielded 96.772M D640 exact-unique tokens from 11,248 eligible docs. Across five folder-index samples yield ranges 86.23M–102.85M per selected shard; this convenience sample is not a full-manifest estimate or globally deduplicated count. Receipt/script `cc_measure_single_shard_pass77.json` / `.py`.


Pass 78: folder 6 yielded 93.566M D640 tokens from 11,262 exact-unique eligible docs. Six folder-index shards span 86.23M–102.85M, but are not a probability sample and lack cross-shard dedup; full pool remains unknown. See `cc_measure_single_shard_pass78.json` / `.py`.


Pass 79: folder 7 sample yielded 95.004M exact-unique D640 tokens from 11,251 eligible docs. Seven convenience samples span 86.23M–102.85M; not representative or globally de-duplicated full-source capacity. Receipt/script `cc_measure_single_shard_pass79.json` / `.py`.


Pass 80: folder 8 shard yielded zero rows for the target English + Written + exact PD/CC0 filter, although it contains 46,573 rows. Metadata shows prevalent English PD records are tagged Spoken and CC0 rows semantic data. Treat as a real composition exclusion, not missing tokens; build subtype-aware capacity estimates. See `cc_measure_single_shard_pass80.json` and `_profile.json`.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires full candidate tokenization and global dedup, source-quality/heldout filtering, and required Web reviews.

Pass 81: a successful metadata scan across all 320 pinned G4a shards sums 23.176B PleIAs tokens / 3.466M rows for English + Written + exact PD/CC0. This is not D640-tokenized or globally unique. Folder 8 contributes 1.067B (~4.6%), much lower than other folder ranges (~2.20–2.59B); the selected pool is not shard-uniform. A misspelled `Publc Domain` label contributes another 56.6M but remains excluded until verified. Receipt/script `cc_manifest_stratification_pass81.json` / `.py`.


Pass 82: folder8 `subset_87_8` produced 104.751M D640 tokens across 12,651 exact-unique eligible docs, contrasting with `subset_1_1` zero eligible rows. Folder8 is heterogeneous; shardwise source/license metadata must drive eligibility, not folder-level average. Receipt/script `cc_measure_single_shard_pass82.json` / `.py`.


Pass 83: folder9 `subset_1_1` yielded 94.003M exact-unique D640 tokens from 11,294 eligible docs. Together with folder8’s zero-yield counterexample and 104.751M high-eligible shard, this reinforces file-level filtering. These convenience samples do not estimate total unique corpus size. Receipt/script `cc_measure_single_shard_pass83.json` / `.py`.


Pass 84: folder10 `subset_1_1` yields 102.828M exact-unique D640 tokens from 12,156 eligible docs; 194 in-shard exact duplicates. Now one matching first-shard sample exists for each of ten folders, plus folder8 second sample and ten `subset_100_2` shards. This remains convenience sampling, not all-manifest D640/global unique capacity. Receipt/script `cc_measure_single_shard_pass84.json` / `.py`.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires global dedup, source-quality/heldout filtering, complete candidate comparison and required Web reviews.

Pass 85: across one file from each of ten folders, exact global SHA256 dedup removed 200 cross-shard duplicate docs / 200,174 D640 tokens (102,953 selected rows; 102,324 unique documents; 866,021,270 tokens after global exact dedup). This is not a random or full-manifest dedup rate; no near/source-family dedup or heldout/quality filter. Receipt/script `cc_exact_dedup_first_shard_each_folder_pass85.json` / `.py`.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires full-manifest dedup, quality/heldout filtering, complete candidate comparison and required Web reviews.

Pass 86: exact 13-D640-token-shingle scan of 102,953 eligible docs / 866.329M tokens across the ten first-shard-per-folder sample found zero document hits against sealed loop_eval_questions95, fixed95_references, panel391, and blind_screen_128_prompts. Fingerprints were used only as lookup and all hits tuple-verified. `heldout200` file was absent and not tested; no semantic/near-duplicate claim. Receipt/script `cc_first_shard_decontam_pass86.json` / `scan_cc_first_shard_decontam_pass86.py`.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — remaining work requires heldout200/full-source contamination, global dedup, source-quality filtering, candidate comparison and required Web reviews.


Pass 87: heldout200 found at `/Volumes/Vault/Tensor64/b-913l8-refresh/evals/heldout200.jsonl`; folder10 first shard scan: 12,350 eligible docs / 102,835,818 D640 tokens, zero exact 13-token hits against heldout200 and four eval references. One-shard-only. Schema-confirmation request sent to tokenizer integrator; no reply yet. Receipt/script in `experiments/g2b_sft_design/retro_run/d640/corpus-refresh-research/`.

Build inventory (read-only): pinned Common Corpus manifest has 320 remote shards (143,308,291,891 bytes) and zero local files. Vault acquisition contains only 4 parquet files per each of FineWeb-Edu dedup (3,250,736 rows), DCLM-Edu (3,112,000), and Cosmopedia v2 (1,505,156); these are partial, present-file totals, not full source totals. Full tokenization remains blocked on absent candidate shards. Receipt/tool: `experiments/g2b_sft_design/corpus_build/source_inventory.json` / `inventory_sources.py`.

Next-difficulty: 4.0 — full-corpus build and cross-source design remain unresolved.


Pass 88 incremental tokenizer checkpoint: 4 fully SHA-verified shards, 42,837 eligible docs, 344,401,083 normalized D640 tokens. Parquet input bytes total 1,728,303,921; per-shard outputs are ignored local data files with durable JSONL manifests and SHA markers. Both downloader and tokenizer processes are live; resume by polling PIDs 93374 and 44189 rather than restarting.

Pass 88: downloaded Common Corpus shards into ignored `experiments/g2b_sft_design/corpus_build/data/cc` using exact G4a SHA256 checks. At latest check 45/320 files (19,894,427,546 bytes), 8 files partial; aria2c PID 93374 still live, log at `experiments/g2b_sft_design/corpus_build/data/cc_download.log`. Poll the same process. Added reproducible preparer and batched D640 tokenizer; unit tests 3 passed. The tokenizer's provisional output has `quality_score`/`dedup_cluster` null and decontamination pending; don't consume before remaining stages.

Next-difficulty: 4.0 — finish a 143GB acquisition and implement cross-source dedup, quality, decontamination and agreed manifest.

Latest live checkpoint: Common Corpus 45/320 checksum-complete (19,894,427,546 bytes); 14 shards tokenized, 149,855 eligible docs / 1,200,032,684 normalized D640 tokens. Downloader PID 44875 and resumable tokenizer PID 83695 are live.

Next-difficulty: 4.0 — acquisition and full cross-source pipeline remain unfinished.

Live update: 86/320 Common Corpus shards SHA-verified (38,820,806,159 bytes); 26 shard manifests cover 278,301 eligible docs and 2,224,206,190 normalized D640 tokens. Vault tokenizer is actively processing the first available FineWeb file (CPU-bound); no Vault shard is committed complete yet. PIDs: aria2c 44875, CC tokenizer 83695, Vault tokenizer 98471.

Next-difficulty: 4.0 — remaining full acquisition, all-source dedup and quality/decontamination stages are substantial.

Current incremental status: 155/320 CC shards SHA-verified (70,340,044,480 bytes); 45 CC shards tokenized (493,170 eligible docs / 4,043,253,673 normalized tokens). FineWeb-Edu 2 present parquet shards tokenized (1,625,368 docs / 1,985,688,148 D640 tokens). The current P2 SQLite retokenizer is still running; no final P2 stats yet. Cleared retro outputs: ArcadeRTFM 4,320 records / 6,382,586 tokens and Pan Docs 75 docs / 107,350 tokens.

Next-difficulty: 4.0 — remaining acquisition and corpus-wide dedup, quality and heldout work remain.

Latest checkpoint: 178/320 Common Corpus files checksum-complete (80,507,445,519 bytes); 48 tokenization manifests (527,912 eligible docs / 4,346,026,485 D640 tokens). FineWeb-Edu 2 files tokenized (1,625,368 docs / 1,985,688,148 tokens); DCLM/Cosmopedia not yet complete. P2 retokenization wrote 154,697,392 bytes and remains in flight. Live aria2c PID 44875; resumed CC/Vault tokenizers PIDs 94834/95408; P2 PID 62595. The earlier CC/Vault tokenizer sessions terminated with KeyboardInterrupt; marker-verified resume restarted them and preserves complete shards.

Next-difficulty: 4.0 — full acquisition, all-source dedup, quality and heldout remain.

Latest live checkpoint: 219/320 Common Corpus shards checksum-complete (98,305,154,639 bytes); 57 shard manifests cover 632,670 eligible docs / 5,254,330,912 normalized D640 tokens. FineWeb-Edu: 2 files, 1,625,368 docs / 1,985,688,148 D640 tokens. P2 current-mix JSONL currently 365,550,475 bytes. Current process IDs: aria2c 44875, P2 62595, CC 94834, Vault 95408.

Next-difficulty: 4.0 — acquisition plus full-source dedup, quality and heldout auditing remain.

Latest progress at pass89 start: pinned CC 248/320 SHA-verified (110,484,207,105 bytes); new v1-normalized outputs are being recomputed. Previous collapsed-whitespace CC/Vault/P2 token counts are superseded and must not be used. Correct v1 retro outputs: ArcadeRTFM 4,320 / 6,382,586 tokens; Pan Docs 75 / 107,275 tokens. P2, CC and Vault tokenizers now run with the corrected v1 normalizer; download continues.

Next-difficulty: 4.0 — the cross-source corpus build is still underway.

Latest: Common Corpus acquisition complete (320/320 G4a shards, 143,308,291,891 bytes; all present with exact manifest sizes, per-file SHA256 was required by aria2). Correct-normalizer v1 tokenization currently has 13 CC shards (139,110 docs / 1,130,572,674 tokens) and one FineWeb shard (812,684 docs / 1,021,881,730 tokens). P2 v1 rewrite is active; other Vault source groups are not yet processed with v1.


## Pass 106 — completed provisional quality scan; corrected eligible-row accounting
- Re-read TASK/GOAL/CURSOR and verified native goal active. Primary tokenizer remains frozen SHA 27ac228a…c611; agent correction confirms 4918b865 is auxiliary only.
- Quality worker PID 66412 finished. The frozen input was 96 Parquet manifests (89 CC, 4 FineWeb, 3 DCLM), not the later-growing tokenized corpus: 5,754,421 scored, 5,677,641 kept, 76,780 dropped (1.333%). Reason counts: low-stopword 30,242; symbol 463; repeated lines 1,074; short 33,627; garble 3,251; non-ASCII 1,041; digit-heavy 1,857; boilerplate 10,827. Mean score .77646. Reviewed 32 excerpts sampled across 16 keep/drop reason files. Findings include valid Arabic/Greek/classical text and short legal decisions rejected, digit-heavy tables may be valid, and a legitimate eBook hit boilerplate; therefore rates are diagnostic, not an accepted threshold. Full notes/samples at `experiments/g2b_sft_design/corpus_build/data/quality_partial_pass100.jsonl` and sibling `quality_partial_pass100_samples/` (ignored generated data).
- Important correction: earlier cursor “rows” figures for CC were raw parquet rows, not eligible selected documents. Correct v1 selected counts at this checkpoint: CC 1,464,493 eligible docs / 12,399,115,717 tokens (128 complete markers); FineWeb 3,250,736 / 4,053,214,728; DCLM 3,112,000 / 5,168,153,410; Cosmopedia 1,505,156 / 1,363,301,463. Do not use historical CC `rows` as eligible counts. These are candidate totals, before global dedup/quality/contamination; CC tokenizer PID 4912 still live.
- Still missing: explicit manifest-schema agreement; complete FineWeb (4/234) and Cosmopedia (4/104) acquisition; P2 rights admission (all license null); retro support; production quality including language-ID (current heuristic scan lacks it); global exact/near dedup; full decontam13 and final manifest/summary. The provisional scan does not cover P2/retro, later markers, or the full acquisition.
- Next: keep the existing CC tokenizer running; obtain schema response; resolve source completeness/rights and add language-ID, then run full global dedup, quality and decontam gates. No completion claim.


## Pass 107 — CC tokenizer continues after quality scan
- Confirmed native goal active; re-read current lane instructions. Waited 30s on the previously verified CC tokenizer PID 4912; it remains live. Exact v1 marker snapshot advanced from 136 to 140 Common Corpus shards. CC currently has 1,598,380 selected (eligible) documents / 13,555,622,997 D640 tokens. The prior pass106 snapshot was 1,464,493 / 12,399,115,717. This is incremental live progress, not complete coverage or final corpus size. Vault acquired-set counts unchanged: FineWeb 4 files (3,250,736 selected / 4,053,214,728 tokens), DCLM 4 (3,112,000 / 5,168,153,410), Cosmopedia 4 (1,505,156 / 1,363,301,463).
- Rechecked t64-tok-sonnet inbox: no schema reply. Sent a Beads progress comment to b-b1lv7 with the current corrected counts and remaining gates.
- Scope still incomplete: CC 140/320; FineWeb 4/234 and Cosmopedia 4/104; complete source/rights admission, schema agreement, language-ID, global exact/near dedup, full decontam13, final manifest/summary/recommendation remain. The quality scan is the fixed partial input snapshot from pass100 only, and no quality policy is finalized.
- Next: let the validated CC tokenizer advance; pursue schema/source resolution and continue implementing the global pipeline without treating the partial scan as final.


## Pass 108 — tokenize rights-cleared retro sources with per-row provenance
- Confirmed native goal active; inspected existing tokenization code before running it. Ran `tokenize_retro_cleared.py` under frozen D640 tokenizer SHA 27ac228a…c611. It emitted 4,320 ArcadeRTFM machine records / 6,382,586 tokens and 75 Pan Docs documents / 107,275 tokens, each with source, license, rights note, origin, row/document offset, D640 count, normalized-text SHA-256, and pending dedup/decontam fields. Validation found all required values populated and 4,395 distinct row content hashes. Files are ignored generated outputs at `experiments/g2b_sft_design/corpus_build/data/tokenized/arcadertfm_cc0.jsonl` and `pandocs_cc0.jsonl`.
- This run's reproducible Pan Docs count (107,275) differs by 75 tokens from prior stored pass45/pass62 figure (107,350); use the emitted current output as direct measurement and reconcile the discrepancy before final recommendation. Combined additive supply here is 6,489,861 tokens before cross-source dedup. At one inclusion, that is 0.099844% of 6.5B and 0.049922% of 13B; this does not establish final deduplicated retro share and is far below a meaningful 5% steering allocation without heavy replay. Other retro source counts in prior research (e.g. VGHF) are separate and not part of this particular tokenizer output.
- Posted this measured update to b-b1lv7. Schema remains unconfirmed; CC tokenization and full-source coverage are incomplete; global dedup, full language/quality filter, decontam13, final retro tier/replay recommendation and final manifest/summary remain open.
- Next: reconcile included retro inventory/measurement, obtain schema confirmation, keep CC tokenization moving and proceed toward whole-candidate dedup/quality/decontamination rather than treating this emitted subset as the final corpus.


## Pass 109 — restart current-mix provenance pass and request explicit schema
- Re-read lane TASK/GOAL/CURSOR and confirmed native goal active. Existing output review showed no `current_p2_v1.jsonl`; started the provided read-only-SQLite re-tokenizer against `/Volumes/Vault/Tensor64/b-913l8-refresh/p2.sqlite`, writing only under the Tensor64 repo generated-data directory. Its live process PID 97435 has the 2.1GB SQLite input open; no output yet at 1:56 elapsed, so keep/poll this exact process and do not duplicate it. P2 all-null licensing remains unresolved, so output is provenance audit only and not admissible for training absent rights proof.
- Resent a precise manifest schema approve/correct request to `t64-tok-sonnet` (doc_id, source, license, url_origin, rights_note, d640_tokens, content_hash, dedup_cluster, quality_score, decontam_status, shard_offset, text_normalization plus source-specific provenance/split) and asked if it meets tokenizer provenance-clean fit requirements. It is queued to mailbox; no response claimed.
- CC tokenizer PID 4912 remains live. Outstanding source coverage, P2 rights, explicit schema agreement, global exact/near dedup, final quality including language ID, full decontam13 and final outputs remain.
- Next: poll PID 97435, verify complete row count/hash/rights fields, check schema inbox, continue advancing full CC tokenization and cross-source gates.


## Pass 110 — P2 re-tokenization confirmed live and advancing
- Polled the existing P2 worker session (PID 97435) and confirmed progress, not a stale handle: emitted 200,704 complete rows / 243,750,292 D640 tokens at the latest flushed batch; output file has subsequently reached 210,931 lines / 55 MB while the process remains CPU-active. Keep this exact worker running. Target SQLite table has 789,952 docs; no completion claim yet.
- The P2 output retains null license and an explicit unresolved-rights note for every document, so even completed provenance/tokenization is not clean-corpus admission.
- Manifest-schema request remains unanswered in mailbox; no schema agreement asserted. Continue checking; pipeline stays incomplete on every global gate.
- Next: poll session 74896/PID 97435 until it exits normally, validate exact count/hash and sample fields, then continue CC and source-wide dedup/quality/decontamination.


## Pass 111 — simultaneous candidate tokenization advances
- Re-read D/TASK/GOAL/CURSOR; native goal active. Re-polled P2 session 74896/PID 97435: still live at 6:27, CPU-active; latest flushed batch 301,056 rows / 368,166,648 D640 tokens; output now 397,197 complete JSONL lines. Target is 789,952 rows. Continue same process.
- CC v1 marker snapshot advanced to 170/320 completed shards, 1,933,778 selected eligible docs / 16,431,568,363 D640 tokens (only exact v1 markers); PID 4912 still live. These are pre-dedup candidate counts.
- Schema request still queued/unanswered at last check; P2 null-license rights unresolved. Full source acquisition, accepted quality policy/language-ID, global exact/near dedup, full decontamination, final manifest and summary remain open.
- Next: let the two validated jobs complete/advance, then verify row provenance and proceed with cross-source processing.


## Pass 112 — P2 and CC tokenization verified advancing
- Revalidated native goal and lane scope; schema mailbox still had no reply at the last check. Polled session 74896: P2 PID 97435 remains live and flushed 600,064 rows / 732,735,844 D640 tokens; subsequent JSONL length can be ahead of last complete progress message. Target table total 789,952; output still incomplete. P2 all-null license means the resulting data remains rights-unresolved.
- CC v1 markers: 176/320 complete; 2,001,642 selected eligible documents / 17,001,062,519 D640 tokens. This advances from 170 shards; pre-dedup candidate totals only.
- Added b-b1lv7 progress comment. All-source global exact/near dedup, measured finalized quality/language ID, decontam13, rights admission, complete source coverage, final manifest/summary and schema agreement remain unfulfilled.
- Next: keep existing tokenization sessions running, then verify process terminal state and full rows before including stable outputs in corpus-wide gates.


## Pass 113 — current P2 complete; provisional global exact dedup launched quality refresh
- Revalidated active native goal. Current P2 retokenizer session 74896 exited 0; final worker stdout confirms all 789,952 rows / 960,502,224 tokens using tokenizer SHA 27ac228a…c611. Full JSONL audit: 789,952 unique doc_ids, all rows have 64-character content_hash and populated source, rights_note, token count, offset, normalization and split fields; every license is null. Thus P2 provenance is measurable but rights remain unresolved and it cannot enter the clean training fit absent evidence. Output is ignored W data `corpus_build/data/tokenized/current_p2_v1.jsonl`.
- Launched Go exact dedup over a fixed snapshot of 202 manifests (completed v1 Parquet markers plus P2 and both retro JSONL outputs): 10,788,320 candidate rows; exact hash grouping kept 10,229,156 and dropped 559,164 (5.18%). Source-pair report records 499,387 `dclm_edu -> current_p2:dclm_edu0`, 29,342 DCLM self-dups, 21,662 CC self-dups, 8,686 Cosmopedia self-dups, and smaller cross-source pairs. Outputs `corpus_build/data/exact_partial_pass113.jsonl` + `_pairs.json`; this is a partial moving-corpus snapshot, not final/global completion. Hash-only exact is valid for these supplied manifests, but first-input retention makes it an audit and does not settle rights-based winner selection.
- Started fresh Go quality pass over all 204 complete-v1 Parquet manifests currently present, excluding P2 and retro because their source offsets are SQLite/document layouts unsupported by quality reader. PID 96223 is verified live, currently reading Common Corpus shard `subset_1_1.parquet`, 48s elapsed, ~10.2 GB RSS. Do not restart; this is provisional and still lacks language-ID, retro and P2 coverage.
- Added b-b1lv7 comment with the P2 validation, exact-dedup measurements and quality-job limitation. Schema mail still unanswered. CC tokenizer PID 4912 remains live. Full candidate acquisition, rights review, schema, complete exact/near dedup, language-aware quality, full decontam13 and final manifest/summary remain open.
- Next: poll quality PID 96223/session 12776 through completion and review samples; continue CC tokenization, then rerun global stages over full eligible/admissible inventory with near dedup and contamination.


## Pass 114 — expanded quality scan advances through CC shard set
- Native goal remains active; current inbox check still has no schema reply. After a verified 60-second wait, quality PID 96223 remains live at 4:52 elapsed / ~10.6GB RSS; `lsof` shows it has advanced from CC shard1 to `common_corpus_2/subset_7_3.parquet`. It is running the fixed 204-manifest complete-v1 Parquet snapshot launched pass113; no result file yet, as output is emitted after finishing. Do not restart.
- CC v1 tokenizer PID 4912 remains live. Exact v1 markers now 210/320 Common Corpus shards, 2,386,859 selected eligible documents / 20,244,290,458 D640 tokens. Candidate-only, before dedup/quality/contamination.
- P2 full pass is complete (789,952 rows) but rights unresolved (all license null); current partial exact snapshot covered 10,788,320 records with 559,164 exact dups, while near dedup and final global rerun remain. M1/Web not applicable per build TASK.
- Next: keep both known processes running; poll quality PID 96223 until terminal, then review its rates/samples. Continue CC tokenization and required full-candidate stages.


## Pass 115 — quality process continues into CC shard group 4
- Revalidated active native goal and the running quality process PID 96223 after a 60s wait. At 7:37 elapsed, ~10.0GB RSS, `lsof` shows it progressed from Common Corpus shard group 3 into `common_corpus_4/subset_1_1.parquet`. It remains on its fixed 204-manifest complete-v1 Parquet input; output not emitted, do not restart.
- CC v1 exact-normalizer markers now 215/320 complete, 2,444,038 eligible selected docs / 20,724,743,860 D640 tokens. Candidate-only, pre-global-gates. CC tokenizer still active.
- Schema response remains absent. Need full near-dedup, language-ID quality, full decontam13, full candidate source coverage/admission and final manifest/summary.
- Next: continue polling verified quality PID until it completes and inspect the saved rates/samples; keep CC tokenizer live.


## Pass 116 — expanded quality pass active in CC group 5
- Revalidated native goal active. After a 60-second verified wait, quality PID 96223 remains live at 10:52 elapsed / ~10.8GB RSS, with `common_corpus_5/subset_65_1.parquet` open; fixed 204-manifest pass113 snapshot has no emitted result yet. Do not restart this exact worker.
- CC tokenizer PID 4912 continues. Exact-v1 completed markers now 232/320, with 2,584,480 eligible selected docs / 21,901,805,767 tokens; these remain candidate values pre-global gates.
- Schema agreement and full candidate processing remain incomplete. Next: keep process running; inspect final scan and samples once produced; proceed toward full dedup, language-ID, decontam and manifest after scan.


## Pass 117 — CC candidates and active quality scan advance
- Verified quality PID 96223 live after a 60-second wait: 13:33 elapsed, ~10.8GB RSS, currently reading `common_corpus_6/subset_74_4.parquet`. It continues the fixed 204-v1-Parquet quality snapshot, with no final output emitted; don't restart.
- Complete exact-v1 Common Corpus markers advanced to 248/320 shards, 2,646,950 selected eligible docs / 22,418,139,613 D640 tokens. CC tokenization PID 4912 still active; candidate totals, not post-global-dedup or quality.
- Schema reply not received. Full source coverage, rights resolution, near dedup, language-ID, decontam13 and final manifest/summary remain outstanding.
- Next: allow the quality run to finish, examine samples and rates, then continue whole-candidate pipeline; keep tokenizer live.


## Pass 118 — expanded quality scan reaches acquired Vault inputs
- Revalidated native goal. Quality PID 96223 remains live at 15:35 elapsed / ~11.2GB RSS, and `lsof` shows it has finished the Common Corpus portion of the fixed input list and moved into `cosmopedia_v2/train-00002-of-00104.parquet` (the second of four locally acquired files). Output not yet emitted. Keep same worker.
- CC tokenizer continues; complete v1 markers 258/320 shards, 2,732,676 selected eligible docs / 23,127,531,048 D640 tokens. These are partial candidate totals.
- Quality snapshot covers all 204 complete-v1 Parquet markers present at its launch, i.e. that snapshot's Common Corpus plus currently acquired Vault files; P2 and retro excluded for format/rights support, and FineWeb/Cosmopedia source acquisitions remain incomplete. Need language ID and final policy validation.
- Next: poll quality process through completion and review rates/samples; keep current full CC tokenization advancing.


## Pass 119 — quality snapshot advances to DCLM subset
- Verified quality PID 96223 live at 20:27 elapsed / ~11.3GB RSS. It has progressed through the CC snapshot and four Cosmopedia Parquet files; now reads DCLM acquired shard `000_00002.parquet` (2/4). It has no final output yet. Continue same process, no restart.
- CC tokenizer PID 4912 remains live. Completed exact-v1 marker snapshot: 275/320 shards, 2,928,267 eligible documents / 24,776,378,227 tokens. These are candidate metrics, pre-dedup/quality/contamination.
- Schema response, complete source coverage/rights, near dedup, language-ID and final held-out decontam/manifest/summary remain open.
- Next: let quality reach FineWeb and finish; review resulting sample artifacts, then continue full CC tokenization and remaining global gates.


## Pass 120 — quality scan reaches final DCLM acquired file
- Revalidated quality PID 96223 live at 23:53 / ~11.3GB RSS. `lsof` shows it on DCLM acquired shard `000_00004.parquet` (4/4), with FineWeb still remaining in the fixed manifest order. No quality output yet; keep the same process.
- CC tokenizer PID 4912 live; complete v1 markers now 286/320, 3,055,159 selected eligible docs / 25,845,060,195 D640 tokens. Candidate-only values.
- All final gates remain open, including schema, near dedup, language-ID, full-set contamination checks, acquisition completeness and final manifest/recommendation.
- Next: let quality proceed through FineWeb and terminate normally; inspect outputs and samples, continue the all-320 tokenizer.


## Pass 121 — quality snapshot progresses across FineWeb inputs
- Verified quality PID 96223 still live after 60 seconds: 27:04 elapsed, ~11.3GB RSS, advanced from FineWeb shard 1 to `train-00002-of-00234.parquet` (2/4 acquired files). This fixed pass113 snapshot has no output yet; continue same process.
- CC tokenizer PID 4912 is active; exact-v1 markers now 296/320, 3,175,330 eligible selected docs / 26,854,821,624 D640 tokens. Candidate-only.
- Schema, full-source acquisition/rights, exact final rerun, near dedup, language-ID quality, full decontam and final output remain incomplete.
- Next: allow quality to finish its remaining FineWeb files, inspect metrics/sample artifacts, continue full CC tokenizer.


## Pass 122 — CC tokenization advances while CPU-heavy FineWeb scan runs
- Revalidated quality PID 96223: 31:19 elapsed, ~11.3GB RSS, still CPU-active (sampled CPU increased) while `lsof` remained on FineWeb shard 3 for about three minutes. This is not a terminal process or confirmed stall; keep and poll the existing worker rather than restarting. No output yet.
- CC tokenizer PID 4912 continues; exact-v1 complete markers 306/320, 3,296,412 selected eligible docs / 27,880,870,593 D640 tokens. Candidate-only.
- Full corpus gates remain open; current quality snapshot is fixed/partial and lacks P2, retro and language-ID. Schema reply remains absent.
- Next: continue same running scan and tokenizer, then review exact completion and sample output before further whole-corpus stages.


## Pass 123 — all CC tokenization complete; expanded quality and exact dedup measured
- Revalidated native goal. CC tokenizer PID 4912 is no longer present; authoritative exact-v1 marker audit verifies 320/320 Common Corpus markers with output files, 3,465,761 selected eligible rows / 29,313,199,053 D640 tokens; 19 shards have zero selected rows. This is tokenized candidate supply, not unique/final.
- Expanded quality worker session 12776 exited 0 for its frozen 204 complete-v1 Parquet manifests: 10,050,236 scored, 9,898,916 kept, 151,320 dropped (1.505636%). Per-rule counts: short 65,988; low_stopword 66,465; boilerplate 14,656; garble 6,802; digit 4,276; non-ASCII 2,322; repeated lines 2,508; symbol 1,015 (overlapping). Reviewed 32 excerpts, two from each of 16 rule keep/drop sample files. False-positive concerns confirmed: low-stopword and non-ASCII reject valid Arabic, low-stopword also catches historical OCR, `short` rejects valid court decisions, boilerplate can reject valid eBooks; digit-heavy official tables may be valid. These heuristic rates do not define an accepted policy; no LID used. Results `corpus_build/data/quality_partial_pass113.jsonl`, samples sibling directory (ignored generated data); partial acquisition and snapshot remain non-final.
- Current exact snapshot completed over 335 manifests (320 CC + 12 acquired Vault Parquet + full P2 + 2 retro JSONL): 12,128,000 rows; 11,540,987 kept; 587,013 exact duplicate rows dropped (4.84%). Pair counts at `exact_partial_pass124_pairs.json`; output `exact_partial_pass124.jsonl`. This is a moving candidate snapshot and not final source admission/keeper policy.
- Launched current near-dedup pass over the 332 Parquet manifests (excluding P2 SQLite and retro JSONL offsets) and skipping exact drops via pass124 output. Session 23597 remains the process to poll. This stage is partial but advances the needed near-dedup implementation.
- Schema reply still not received; FineWeb/Cosmopedia are only 4/234 and 4/104 acquired; P2 license remains null; final quality needs language ID and retro offsets; full decontam13 and final manifest/summary/recommendation remain.
- Next: poll near-dedup to completion, validate metrics, then address remaining format/rights coverage and final contamination stage.


## Pass 124 — updated full-CC exact snapshot; near-dedup active
- Re-read lane TASK/GOAL/CURSOR, native goal active. CC tokenizer PID 4912 is terminal; validated all 320 complete v1 markers and outputs, with 3,465,761 eligible docs / 29,313,199,053 D640 tokens.
- Completed exact dedup on a 335-manifest snapshot (all 320 CC, all 12 currently acquired Vault Parquets, complete P2 re-tokenization, ArcadeRTFM and Pan Docs): 12,128,000 input rows, 11,540,987 retained, 587,013 exact duplicate rows dropped (4.84%). By kept-source -> duplicate-source: CC->CC 49,510; DCLM->P2:dclm_edu0 499,387; DCLM->DCLM 29,342; Cosmopedia->Cosmopedia 8,686; remaining cross pairs: DCLM->FineWeb 59, DCLM->CC 2, FineWeb->P2 27. Full pair receipt `exact_partial_pass124_pairs.json`; per-doc result `exact_partial_pass124.jsonl`. Snapshot is still partial source inventory (FineWeb 4/234, Cosmopedia 4/104); P2 null-license rights unresolved, and first-occurrence retention is not a final rights-aware keeper policy.
- Pass113 quality scan completed on a fixed subset of 204 complete v1 Parquet manifests: 10,050,236 docs; 9,898,916 kept / 151,320 dropped (1.5056%). Reviewed two excerpts per each of 16 sample files (32 samples). Examples confirm valid Arabic gets rejected by low-stopword/non-ASCII/garble rules, valid short legal opinions get rejected, and boilerplate can hit genuine eBook text; rule combination/rates are not accepted quality policy. No LID yet. Receipts/results under ignored `corpus_build/data/quality_partial_pass113*`.
- Near dedup launched with exact drops excluded over the 332 Parquet manifests (all 320 CC + acquired Vault Parquets; P2/retro excluded for non-Parquet offsets) using Go LSH 16x8, Jaccard threshold 0.8, 12 workers. Session 23597/PID 71377 live at 2:46, ~11.5GB RSS; currently reading Common Corpus shard group1. Do not restart; output will be partial until source acquisition and other formats are supported.
- Outstanding: schema confirmation; complete Vault source acquisition/rights; P2 admission evidence; near-dedup completion/final keeper audit; language-ID final quality; full decontam13 against heldout200/fixed95/panel391; retro integration; final provenance manifest/per-source summary/recommendation.
- Next: poll near PID 71377/session 23597, then verify clusters/drops; continue through the other final gates.


## Pass 125 — near-dedup signature construction advances
- Revalidated near-dedup session 23597/PID 71377. At 6:22 elapsed / ~11.6GB RSS, `lsof` shows current scan on Common Corpus group 2 `subset_1_1.parquet`, after earlier group1, confirming forward progress through its manifest-ordered text-signature pass. No near output emitted yet; keep same process.
- All 320 CC tokenizer outputs remain validated complete (3,465,761 selected docs / 29,313,199,053 tokens). Existing exact snapshot is fixed and partial across current available sources.
- Next: allow MinHash signature/candidate calculation to finish and inspect exact/near metrics; retain current limitations and final gates.


## Pass 126 — near-dedup scan advances to CC shard group 3
- Revalidated near session 23597/PID 71377; at 9:12 elapsed / ~11.8GB RSS, `lsof` shows it has advanced from CC group2 to group3 `subset_14_5.parquet` while constructing MinHash signatures. It remains CPU/I/O active; no output yet. Continue the same process.
- Full CC v1 tokenization completion and pass124 exact/quality results remain as previously documented.
- Near-stage output cannot yet be evaluated; current scope is the fixed 332 Parquet subset, not retro/P2, and final source acquisition/rights, LID and decontamination remain open.
- Next: poll this active worker until it exits and emits near result, then validate its clusters and per-source drops.


## Pass 127 — near-dedup signature pass advances to CC group 4
- Revalidated the active near process after a 60-second wait: PID 71377/session23597 at 12:21 elapsed / ~12.0GB RSS, now reading CC group4 `subset_27_9.parquet`, after group3. This is live progress in signature construction, not result completion; keep same worker.
- Rechecked tokenizer peer inbox: no schema response yet. Do not claim schema agreement.
- Existing coverage and remaining-gate status unchanged: no final full-source acquisition, near results, rights-admission, LID quality, full contamination, or final manifest/recommendation.
- Next: continue polling near worker; validate output upon terminal exit.


## Pass 128 — near-dedup signature builder reaches CC group 5
- Revalidated near session 23597/PID 71377 after 60s: 15:32 elapsed / ~12.2GB RSS; `lsof` shows it has moved from CC group4 into `common_corpus_5/subset_43_4.parquet`. It remains active in the text-signature pass; output not yet emitted. Continue the same worker.
- No new schema response; full-source, near results, language-aware quality, decontam and manifest finalization remain outstanding.
- Next: keep polling until the full near pass exits; then inspect output row counts and drop metrics.


## Pass 129 — near-dedup scan advances to CC group 6
- Revalidated near session 23597/PID 71377: live at 18:12 elapsed / ~12.4GB RSS, `lsof` shows it advanced into `common_corpus_6/subset_58_9.parquet`. It is still CPU active in signature construction, no output yet. Do not restart.
- Output remains limited to the fixed available Parquet candidate inputs; P2 and retro are not in the near pass. Full schema, source rights/completeness, LID, decontamination and final output remain outstanding.
- Next: allow the job to finish signature work, LSH candidates and emit metrics; verify before integration.


## Pass 130 — near-dedup signatures reach CC group 7
- Verified PID 71377/session23597 remains active at 20:51 / ~12.8GB RSS, with `common_corpus_7/subset_7_3.parquet` open. It has progressed from group6 to group7; signature construction is ongoing, no near output yet. Keep this exact process.
- Partial exact and quality evidence is logged in pass123–124. Remaining final-source coverage/rights, near output audit, schema, LID and decontamination still open.
- Next: wait/poll for signature scan completion and LSH result; then check source-pair/dedup stats and actual row coverage.

## Pass 131 — near-dedup advances through CC group 9
The near-dedup worker is still active at 23:52 elapsed, ~13.4GB RSS, reading `common_corpus_9/subset_58_9.parquet`. There is no emitted output to assess. Scope is still the partial Parquet snapshot; source/schema/rights/LID/decontamination and final manifest gates remain open.

## Pass 132 — near-dedup reaches acquired DCLM Parquet
PID 71377/session 23597 is live at 27:24 elapsed / ~14.7GB RSS and has advanced into acquired DCLM shard `000_00001.parquet` after CC and Cosmopedia inputs. It has not emitted output; scope and all final corpus gates remain incomplete.

## Pass 133 — near-dedup reaches FineWeb
The active near worker (PID 71377/session 23597) is at 28:59 elapsed / ~18.1GB RSS, reading acquired FineWeb shard `train-00001-of-00234.parquet`. No near output yet; sources remain partial and P2/retro excluded, so all final dedup and corpus gates remain incomplete.

## Pass 134 — near-dedup advances to third acquired FineWeb shard
PID 71377/session 23597 is live at 31:38 elapsed / ~20.1GB RSS and has advanced to `train-00003-of-00234.parquet`. No result has been emitted; the available source snapshot and final quality, decontamination, and manifest gates remain incomplete.

## Pass 135 — near-dedup completes on the available Parquet snapshot
Near-dedup produced `near_partial_pass124.jsonl` after 1,876.4s signature generation and 53.9s LSH: 11,246,051 signable docs, 3,239,009 candidates, 2,596,279 linked pairs, 122,741 near drops (1.09%; 16x8 bands/rows, Jaccard threshold .80). Output audit confirms 11,333,653 rows exactly matching the 332 input manifests: 11,123,313 kept, 87,599 exact drops and 122,741 near drops; three un-signable rows remain in the output.

Near removed-source pairs (keeper → removed), joined against input provenance with no missing IDs or 12-char keeper-prefix collisions: CC→CC 47,699; CC→DCLM 32; CC→FineWeb 77; Cosmopedia→Cosmopedia 789; DCLM→CC 20; DCLM→DCLM 38,338; DCLM→FineWeb 29,150; FineWeb→CC 5; FineWeb→DCLM 6,364; FineWeb→FineWeb 267. Scope is partial: 4/234 FineWeb, 4/104 Cosmopedia, four DCLM Parquets, all 320 CC; P2/retro excluded. Not a final corpus dedup result.

## Pass 136 — expanded quality scan launched over all available Parquet rows
Launched a 12-worker quality scan over all 332 available Parquet manifests (320 CC plus acquired Vault), with per-rule sample output. At 02:25 elapsed, PID 63170/session 51314 is active at ~12.8GB RSS and ~456% CPU on CC group10. Outputs will be `corpus_build/data/quality_partial_pass136.jsonl` and `quality_partial_pass136_samples/`; runner `run_quality_available_pass136.py`. This uses provisional English-oriented heuristic thresholds; sample findings from pass113 (valid non-English, OCR, legal short text and eBook boilerplate false positives) still prevent treating it as an accepted filter. The current acquisition is partial and the scan does not satisfy LID or full-corpus requirements.

## Pass 137 — quality scan advances; schema reconciliation request sent
Quality PID 63170/session 51314 remains active at 07:48 elapsed / ~12.9GB RSS, now on CC group4 `subset_4_2.parquet`; no output yet. An independent read-only check of shared NVM-Private `schema5` enrichment receipt verifies all 320 CC fit manifests and same frozen D640 tokenizer totals: 3,465,761 rows / 29,313,199,053 tokens. Its rows use `tok_counts{"27ac228a":N}`, `utf8_bytes`, `raw_sha256`, `teacher_scored`, `content_hash`, `url_origin`, `source_record_id`, `rights_note`, and `text_normalization`. This validates a compatible source schema exists but is not t64-tok-sonnet agreement or quality/decontam acceptance. Peer-mail ID 5969 requests explicit canonical schema/count/hash confirmation; no response claimed.

## Pass 138 — quality scan advances through CC group 5
At 10:05 elapsed, quality PID 63170/session 51314 is still active (~12.9GB RSS, ~939% CPU) and reading `common_corpus_5/subset_87_8.parquet`; it has emitted no output. t64-tok-sonnet has not replied to schema reconciliation mail 5969. This scan is still an incomplete partial-source pass, not accepted quality filtering.

Next-difficulty: 4.0 — full tokenization, rights/dedup/quality and contamination remain.
