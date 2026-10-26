# Overlap check of our evaluation documents against the public text of the Nemotron pre-training data: pre-registered protocol (t64-codesign, 2026-10-25 21:14 PDT)

STATUS: PRE-REGISTERED, NOTHING SCANNED. Committed before any reference text was read. The only network reads for this note were listings and sizes (Hugging Face Hub API, Common Crawl index pages, one HEAD request per sampled file); no dataset file was downloaded, no model loaded, no GPU, no ChatGPT, no WRX. The rule in section 4 is declared now and is not changed after a result exists; a change needs a new version of this note with the reason, written before the run it applies to.

Labels: DATA = read from a named source today; DERIVED = arithmetic on DATA; ESTIMATE = extrapolated from a measured rate on a different input; UNKNOWN = not established. Scratch with every listing and probe output: `AI_Agent_Runtime/tmp/t64-codesign/overlap_protocol/` (collinfo.json, fw2_data_dirs.jsonl, nemocc_paths.txt, nemocc_head.tsv, cdx_probe.log, README copies).

## 1. Question and what the answer is used for

Which of our evaluation documents also occur, as text, in pre-training data that NVIDIA published for the Nemotron family and that its model card or training summary names as input to Nemotron-3.5-Super-VL? Use: when Nemotron is scored as a teacher (S1 in `2026-10-25_eval_strategy_v1.md`), the score is reported on the full set and on the set without flagged documents, the same way the student-side flags are used. It is a measurement of exposure. It is not a certificate of cleanliness and cannot become one (section 6). Qwen's pre-training data is not public, so no equivalent check exists for it; the asymmetry is stated in section 6 item 6.

## 2. Query side (the documents we check), pinned

| set | documents | pins | text source |
|---|---|---|---|
| Stage B final | 2,499 (books 500, question-and-answer 500, recent encyclopedic 500, science 500, web-edu 499) | manifest.jsonl sha256 `0ffd757a2170dbe634921a34635517103ae0e7f3e853b240ba5e0946d569b360`, docs.jsonl `bc53d3cbc82a320eb3029b3cda4ab0a9b7f4f11eac2e05bc7885e3b14c3692f9` (ledger entry that supersedes the provisional a581a077/ebfc705b pair) | `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB_final/docs.jsonl` |
| Stage A clean | 499 | manifest `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`, docs `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94` | `.../stageB2/stageA_clean/docs.jsonl` |
| Q16 head-screen scored set | 1,024 documents, 4,172,452 UTF-8 bytes | candidate file sha256 `a151d87af9cdc0ca5004bb6a285b8b0daa15f1b8f550f05e961aded7af4d538b` | text from `iter_source_docs` in `experiments/t64_quality/q16_exact_once_scorer.py` (the text the scorer scores), written to a private JSONL under `AI_Agent_Runtime/tmp`, never staged |
| Q16 head-screen training windows (secondary) | 219,260 documents, 900,002,942 B | export manifest `8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f`, 12 decoded shards listed in `2026-10-25_public_set_containment_q16_mix_v1_files/train_shards.sha256` | `AI_Agent_Runtime/tmp/t64-codesign/containment/q16_train_text/` |

How I read "the Q16 head-screen windows": the 1,024 scored documents are the evaluation side; the 219,260-document training mix is the secondary question "how much of the text the student trains on has the teacher probably seen" (relevant to how peaked its labels are). If the goal meant only one of them, the other drops out at no change to the cost, because the network read is shared. The Stage B and Stage A manifests carry `url`, `domain`, `host`, `source_repo` for every document (DATA).

Expected exposure by domain, from provenance (DERIVED from the manifest, not measured): web-edu 499 documents come from HuggingFaceFW/fineweb-edu, which is cut from Common Crawl, so the highest chance of a hit; science 500 are PubMed Central articles (common-pile/licensed_pubmed), question-and-answer 500 are Stack Exchange (12 sites), books 500 are HathiTrust pre-1929 scans (one Dolma shard): their original channels are not Common Crawl, so a Common Crawl-derived reference sees them only through mirror copies; recent encyclopedic 500 are English Wikipedia pages with source dates 2026-09-24 to 2026-10-25, after the latest data collection NVIDIA states (card: December 2025; summary: July 2026), so they are a built-in negative control.

## 3. Reference side: where the public text can be read, what it costs (DATA unless marked)

NVIDIA's documents disagree on detail (card: foundation corpus is Nemotron 3 data, text more than 10T tokens, public list with collection period 4/23/2025 for Common Crawl, CC-NEWS and FineWeb-2; summary: text 1B to 10T bucket, names only FineWeb2, Common Crawl, CC-News, latest collection July 2026; see section 4f of the candidates note). The card also names Nemotron-CC-v2 and v2.1 (9.1T tokens, English web filtered from Common Crawl). The protocol therefore treats the three named public sources separately.

| source | what it is | size (DATA) | readable without a bulk download? | role here |
|---|---|---|---|---|
| FineWeb2 (`HuggingFaceFW/fineweb-2`, not gated, ODC-By) | non-English web text only: 1,913 language folders plus 1,870 `_removed` folders; its README says "For English data, please refer to the original FineWeb"; there is no English folder; 96 Common Crawl dumps 2013 to April 2024; columns text, id, dump, url, date | `/data` 20,150,080,364,825 B (20.15 TB) | listing and README yes; text no | NOT SCANNED: our documents are English, so FineWeb2 cannot hold them except through language-ID errors; 20 TB for that is not worth it. This is the main surprise of today's reading: of the three named sources, FineWeb2 is the least relevant to English evaluation text |
| Common Crawl (raw) | 129 crawls on the index server; newest CC-MAIN-2026-43: 2.16 B pages, WARC 86.19 TiB, WET text 5.85 TiB, URL index (CDX) 0.23 TiB, columnar URL index 0.20 TiB per crawl | per crawl, see left | metadata only: URL index. MEASURED 2026-10-25 about 21:09 PDT: 6 of 6 single-URL queries to the CDX server (CC-MAIN-2025-26) returned HTTP 504 after 10.3 to 10.4 s each, while `collinfo.json` answered in 0.43 s; I stopped after six calls and did not retry | NOT SCANNED as text (86 TiB per crawl). The URL-only check is dropped: for the web-edu documents the page is in Common Crawl by construction (FineWeb-Edu is cut from it), so a URL hit carries no information exactly where the prior is highest, and the index server did not answer |
| CC-News | daily news WARC files from 2016 | 2016 to 2025 sum 47.12 TiB compressed WARC (2025 alone 5,988 files, 5.842 TiB); 2026 not yet tabulated | listing only | NOT SCANNED: no news-domain document in our five domains by manifest; web-edu hosts (457 sites) were not classified, so a few news pages among them are UNKNOWN |
| Nemotron-CC original, public bucket (precursor of v2, NOT named by either NVIDIA document for this model; used as the closest ungated English Common Crawl-derived text) | `data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/data-jsonl`, `.jsonl.zstd`, keys text, language, warc_record_id, url; crawls CC-MAIN-2013-20 to CC-MAIN-2024-30 (99); 4.4T globally deduplicated original tokens ("actual") plus 1.9T synthetic | whole set 10.4 TiB in 31,279 objects. `actual` partitions: high 2,755 objects, medium-high 2,454, medium 9,678, medium-low 4,287, low 1,964 = 21,138 objects; ESTIMATE from 4 HEAD-sampled objects per partition (mean 357, 360, 381, 386, 379 MB): 7.95 TB (high 0.98, medium-high 0.88, medium 3.69, medium-low 1.66, low 0.74) | yes for listing (`data-jsonl.paths.gz`, 103 KB) and per-object HEAD; S3 bucket listing is denied (AccessDenied); text only by reading objects. No account, no gate, hosted under the AWS Open Data program | HEADLINE ARM N1: all five `actual` quality tiers |
| Nemotron-CC-v2 and v2.1 (named by the card), organic English subsets | Hub datasets `nvidia/Nemotron-CC-v2` (3,359.8 B organic tokens, "Without using LLM") and `nvidia/Nemotron-CC-v2.1` (96.4 B organic tokens; snapshots CC-MAIN-2025-18, 2025-21, 2025-26); parquet, columns text, metadata (warc_id), uuid; globally deduplicated | v2: High-Quality 1,110,302,262,436 B, Medium-High 987,615,645,702, Medium-Quality 3,984,536,664,979; v2.1: 46,775,890,933 + 30,488,865,815 + 98,467,866,582; organic total 6.258 TB (v2 6.082, v2.1 0.176) | listing and README yes without login; the files are gated by manual approval ("NVIDIA Data Agreement for Model Training", checkbox "I agree to use this dataset for model training purposes ONLY", fields Company and Institutional Email) | OPTIONAL ARM N2: adds the 2024 to 2025 snapshots; needs the owner's account action (section 8, A1) |
| Same repositories, synthetic and translated subsets | rephrases by Qwen3-30B-A3B, Mistral-Nemo and others, diverse QA, translations | v2: High-Quality-Synthetic 2.357 TB, Diverse-QA 1.186 TB, Translated-Diverse-QA 0.708 TB; v2.1: Medium-High-Quality-Synthetic 3.835 TB, other synthetic and translated 0.58 TB | same | NOT SCANNED in the headline: rewritten text, a word-window match on rewritten text mostly measures nothing; optional later |
| peS2o (`allenai/peS2o`, named in the card as a public source, not gated, ODC-By) | scientific papers | 307,709,288,741 B (0.31 TB) | listing yes | OPTIONAL ARM E1 for the science domain only: cheap (about 24 to 40 minutes of network at 130 to 214 MB/s) and the science channel is not Common Crawl |

Not covered by any arm (private or not retrievable): the card's "private third-party text" and licensed data, NVIDIA's own crawl (nvidiabot, images and video, domains listed in the summary), Wikimedia dumps, the code and math corpora, benchmark training splits the card lists (ARC, MMLU auxiliary train, GSM8K, HotpotQA and others), synthetic data from the Qwen3.5/GLM/Kimi/DeepSeek/gpt-oss models the summary lists, and all post-training data.

## 4. Method (reuses the existing binary and its declared rules; nothing new is invented except the stream feeder)

Binary: Go `contain`, source `experiments/t64_quality/go/contain/` (last change `ac19674c`), built binary sha256 `480e7ca5405691c644ac2aa95f204cc517b4996a59193618bd2ff4f1893112e7` (the one used for the 2026-10-25 public-set scan; 20 Go tests). It holds the query side in memory and streams reference files, so memory is proportional to the query side: Stage B alone is 1,378,750 distinct 13-word windows; all four sets with the training windows (900 MB of text, about 150 M windows) are ESTIMATED at 6 to 10 GiB, within the Mac's 192 GiB; without the training windows below 1 GiB.

Rules, all already declared elsewhere and applied here unchanged:
1. M1 (document flag, from the Stage B ledger decision, 80 or more distinct 13-word windows shared, `contain -mode shingle -n 13`, lower-case whitespace words). A document is FLAGGED by M1 when it shares at least 80 distinct 13-word windows with the reference.
2. M2 (8-gram, from the public-set note section 3, `contain -mode shingle -n 8`): for every document report the share of its distinct 8-word windows found in the reference at three descriptive cut points (at least one window, 25% or more, 50% or more). A document with fewer than 80 distinct 13-word windows cannot be flagged by M1; it is flagged by M2 when 50% or more of its 8-word windows are found, and counted as "flagged by M2 only". Documents too short for a mode are counted UNSCANNED for that mode, never clean.
3. Exact mode (`-mode exact`, whole normalised string contiguous, 4 or more words) is not a separate pass for documents: a whole document that is contiguous in a reference row already shares all its windows, so M1/M2 flag it; exact mode is kept for the optional add-on of the 22,802 public benchmark items plus 67,000 BLiMP pairs (the public-set note), which could ride the same stream at small extra CPU. Default: add-on off; decided at the pilot (section 5). The card itself lists ARC, MMLU auxiliary train, MCTest and other benchmark training splits as training data, so a hit there would be disclosed exposure, not news.
4. Reports per set and per domain: documents flagged by M1, by M2 only, by neither, UNSCANNED; share of documents and of bytes with a Wilson 95% interval; the full sidecar `nemotron_public_flags` (document id, M1 count, M2 shares, first reference file and line; no text) committed as counts only, like the Stage A/B sidecars.
5. Counts are LOWER bounds: word-window matching misses re-spelled, re-extracted (different boilerplate stripping) or paraphrased copies.

Feeder (the only new code; not built yet): `contain` opens each reference path with `os.Open` and reads lines with a 4 MiB buffered reader, so named pipes work. Design to avoid a stall: K pipes (K = workers, 8 to 12), each with one long-lived writer that decodes its share of the objects in order (`curl` of the object into `zstd -dc`, rows {text, url, warc_record_id}; `contain` ignores the extra keys) and logs, per object, the line number where it starts, so "first hit file:line" can be mapped back to an object and a row. Two `contain` processes (`-n 13` and `-n 8`) read two copies of the stream through `tee`, so the network is paid once. Plain shell plus `curl` and `zstd` (both installed); if it outgrows that, it becomes a small Go program (z-agent-go default). For N2 the decode step is DuckDB's `read_parquet` over `hf://` with the owner's token (DuckDB is installed; column projection reads only text and uuid) or the Hub's resolve URLs.

Follow-up analysis on flagged documents only (cheap): re-read the named object once, take the hit row, compare its `url` with ours (same address versus mirror copy), and hand-check 20 hits per domain (bounded), as the independent check did for the student corpus.

## 5. Controls and pilot (declared now)

Pilot P0, three objects (one each from high, medium, low `actual`, about 1.1 GB total), run on the full pipeline, before any full run:
- C1 positive: 20 reference rows taken from the pulled objects are added to the query side verbatim; all 20 must be flagged by M1 (else stop, the pipeline is wrong).
- C2 partial: the first half of 5 of them; must show about 50% of 8-word windows.
- C3 negative: word-shuffled copies of the 20; must share no 13-word window beyond chance (expected 0).
- C4 negative by construction: the 500 + 93 recent encyclopedic documents (dated 2026-09-15 or later); expected near 0 flags; whatever is flagged is inspected and sets the boilerplate floor for the other domains (Wikipedia biographies share template phrases).
- Measured at the pilot and recorded before the go decision: network MB/s (one connection and 8 in parallel), zstd decode MB/s, scan MB/s of both passes with and without the training windows in the query side, peak memory, and whether the three keys exist. Stop rule: if measured network is below 50 MB/s or the scan below 80 MB/s per pass, the projected total exceeds 6 days; stop and ask instead of running.

### 5a. Pilot declaration (written 2026-10-25 21:24 PDT (commit 1acb2e60), after the owner's "Yes, pilot only" and before any object byte was read)

Only choices the text above leaves open are fixed here; no rule of section 4 changes.
- Objects (rule: the third HEAD-sampled object of each `actual` partition in `nemocc_head.tsv`): high `CC-MAIN-2021-43-part-00026`, medium `CC-MAIN-2021-04-part-00054`, low `CC-MAIN-2020-29-part-00022`, each `data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/data-jsonl/quality=<q>/kind=actual/kind2=actual/<name>.jsonl.zstd` (sizes 358,480,512, 379,857,418 and 383,541,709 B from the HEAD sample, 1.12 GB in all). Nothing else is read from the bucket.
- Query side of the pilot: Stage B final (2,499) and Stage A clean (499) at the pinned hashes of section 2, one file per set and domain (domain names Stage A `stageA_*`, Stage B `stageB_*`), plus the control files. The Q16 scored set is not extracted for the pilot. Pilot counts for the real sets are DESCRIPTIVE ONLY (three files are 0.006% of the reference): they are not results and do not enter the exposure report.
- Control rows: rows with at least 300 whitespace words, taken in line order, 7 from the high object, 7 from medium, 6 from low (20). C1: the 20 rows verbatim (expect M1 flag, first reference = the source object and row, or an earlier identical row). C2a: the first half of the words of the first 5 C1 rows (every window occurs in the reference, so expect a 100% share; M2 share at least 0.99). C2b: the same 5 rows, first half real and second half word-shuffled (my reading of "the first half ... about 50%"; expected share about 0.5 minus 3.5/(words - 7), pass band 0.40 to 0.55 on the 8-word share). C3: the 20 rows word-shuffled with a fixed seed (expect 0 shared 13-word windows for every row, and an 8-word share below 0.02). C4: the 500 + 93 recent encyclopedic documents (source dates checked to be 2026-09-15 or later before the run); with three files the power to find a hit is almost nil, so C4 here only confirms there is no structural false-positive; the boilerplate floor is read at the full run.
- Pass rule: C1 20 of 20, C2a 5 of 5, C2b 5 of 5 inside the band, C3 20 of 20; any failure stops the pilot with no go recommendation. A C4 flag is inspected and reported, not a stop.
- Rate protocol: network = object high with one connection, object medium with 8 range connections, object low with one connection (MB/s from curl's own byte counter and wall clock; the stop rule is applied to the best of them); decode = `zstd -dc` to /dev/null per object; scan = both passes concurrently at 3 workers each under `nice -n 10` (6 busy threads, the promise made to mac-lead), query side without and then with the 219,260 training windows, decoded MB/s and `/usr/bin/time -l` peak resident set; per-worker rate is reported so the 12-worker figure is an ESTIMATE, not a measurement. Keys checked on every row of the three objects. A 64 MB range of the high object is also read through the real `curl | zstd -dc | pipe` path to test the feeder over https.

### 5b. Pilot result (run 2026-10-25 21:25 to 21:43 PDT; evidence `2026-10-25_nemotron_overlap_pilot_v1_files/`, numbers in section 10)

All controls passed as declared in 5a, so the pipeline (feeder, ledger mapping, both passes) is not wrong: C1 20 of 20 flagged, every first reference equal to the source object and row; C2a 5 of 5 at 100%; C2b 5 of 5 inside the band (8-word share 0.490 to 0.495); C3 20 of 20 at zero shared windows in both passes; C4 0 of 593 flagged by M1 and 0 by the 50% rule of M2. The stop rule did not fire. No go decision for the 7.95 TB read is taken here: it needs the owner's separate yes.

## 6. What a hit proves, what a miss proves

A hit (M1 or M2 flag):
1. Proves: the same word sequence occurs in a corpus NVIDIA publishes and ties to this model family. It shows the text was available to NVIDIA's pipeline.
2. Does not prove: that this model's training run read that row. Sampling, the quality tiers chosen, epochs and the card-versus-summary disagreement on volume are all unstated; the original Nemotron-CC is the precursor, not the named v2/v2.1 (N2 closes part of this gap).
3. Does not prove memorisation or an inflated score. It marks the document as possibly exposed; the teacher score is then reported with and without it (HYPOTHESIS on direction: lower bits per byte on exposed documents).
4. A hit whose source is a mirror copy (other URL) is still the same text; a boilerplate hit (short repeated template) is a false alarm; the follow-up hand check separates them.

A miss:
5. Proves only that no overlap at the declared threshold exists in the checked reference (N1, and N2/E1 if run). It does not prove absence from raw Common Crawl, CC-News, FineWeb2, Wikimedia, private third-party text, NVIDIA's crawl, synthetic rewrites, or post-training data. A clean certificate is impossible and the report must not use that word. Domains whose original channel is not Common Crawl (books, science, question-and-answer) have low power; web-edu has the highest.
6. Asymmetry with Qwen: the Qwen score has no such check; the Nemotron-unflagged set is therefore reported also for Qwen as a sensitivity set, never as a cleanliness claim.

Default use rule (HYPOTHESIS, a default for t64-training, who owns the verdict code; changeable before the first full run): a domain with 20% or more of its documents flagged by M1 is reported as "exposed" for Nemotron and kept out of the pooled cross-teacher headline; the unflagged remainder is reported beside it. The frozen manifests are never edited; no document is redrawn.

## 7. Cost (ESTIMATE unless marked; no money, no GPU, no cloud)

| item | N1 alone | N1 plus N2 | E1 (peS2o) |
|---|---|---|---|
| inbound network | 7.95 TB (DERIVED from sampled object sizes, 21,138 objects) | 14.21 TB (adds 6.258 TB) | 0.31 TB |
| network time at the two rates this Mac measured today (130 and 214 MB/s from Hugging Face; the Common Crawl bucket rate is UNMEASURED until the pilot) | 10.3 to 17.0 h | 18.4 to 30.4 h | 0.4 to 0.7 h |
| reference text after decode | about 17.6 to 19.8 TB (4.4T tokens at 4.0 to 4.5 B per token) | about 13.8 to 15.6 TB more | about 0.3 to 1 TB (ratio UNKNOWN) |
| CPU (24-core Mac Pro), per pass | scan rates measured earlier: 447 MB/s at 12 workers (51 GB, Stage B against the student corpus, 13-word) and 150 to 190 MB/s at 4 workers (900 MB, public items); so 11 to 37 h wall per pass; two passes concurrently about 1 to 3 days; the network time is hidden inside it | similar added share | negligible |
| disk | no reference text is stored: pipes only, plus logs and the flag sidecar (under 100 MB); scratch under `AI_Agent_Runtime/tmp`; NVM has 5.5 TiB free | same | same |
| memory | below 1 GiB, or 6 to 10 GiB with the training windows | same | same |
| write wear on NVM | negligible | negligible | negligible |

The pilot exists to replace the estimate columns with measurements before the big run.

## 8. Owner approvals needed (selector-ready; defaults if unanswered: do nothing beyond this note)

- A1 (account action, owner only; I will not accept an agreement or create a token): to read N2 the owner must request and accept access to the gated `nvidia/Nemotron-CC-v2` and `nvidia/Nemotron-CC-v2.1` repositories. The agreement text says the data may be used "for model training purposes ONLY"; an overlap check is an evaluation use, so whether it fits is the owner's call (I make no reading of the licence). N1 and E1 need no account.
- A2 (bulk read): permission for the pilot (about 1.1 GB, three objects) and, after its numbers are in the note, for N1 (7.95 TB inbound, streamed, nothing stored); N2 and E1 separately.
- A3 (CPU window): a niced run of up to about 1 to 3 days on the Mac Pro CPU, CPU and network only; mac-lead holds the Qwen reload slot and its timing runs, so I tell mac-lead before the start and cap the workers (the 2026-10-25 11:11 scan did the same). No model load, no GPU, no console.
- A4 (optional adds): the public benchmark items on the same stream (add-on of rule 3), the synthetic subsets (not recommended), CC-News or raw Common Crawl (not feasible at this size).
- Not needed: ChatGPT, WRX, cloud, any spending, any change to a frozen manifest.

## 9. Order of work when approved

P0 pilot and controls, record numbers here; owner go on N1; N1 run, sidecar, hand check; then N2 only if A1 is granted; E1 if wanted; fill section 10; mail t64-training the sidecar path for the Nemotron S1 report. Super VL performance numbers are wrx-lead's and t64-training's and go in the candidates note, not here.

## 10. Results

### 10.1 Pilot P0 (2026-10-25 21:25 to 21:43 PDT; three objects, 1,121,879,639 B compressed, 2,957,198,555 B decoded, 889,679 rows; evidence `2026-10-25_nemotron_overlap_pilot_v1_files/`, scratch `AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot/`)

Labels as in the header. Everything in the three tables is MEASURED on this Mac; the scan used local copies read through the real feeder (`curl file://` then `zstd -dc` then named pipe), the https path was tested separately on a 64 MiB range.

Network (curl, `data.commoncrawl.org`, HTTP/2, no account):

| probe | bytes | seconds | MB/s |
|---|---|---|---|
| high, one connection | 358,480,512 | 6.923 | 51.8 |
| low, one connection | 383,541,709 | 3.373 | 113.7 |
| medium, 8 range connections | 379,857,418 | 3.450 or more (the longest part's own curl timer; the script clock failed, parts 1.48 to 3.45 s) | 110 or less |
| high, first 64 MiB through the feeder (`curl`, `zstd -dc`, pipe) | 67,108,864 | 0.687 | 97.7 |

Two one-connection reads of similar size seconds apart differ 2.2 times, and 8 connections gave no more than one fast connection, so a sustained rate over a day is UNKNOWN; the stop rule (50 MB/s) is met by the best and by the worst probe.

Decode: `zstd -dc` of the three objects took 1.00, 1.04 and 1.03 s (0.95 to 0.98 GB/s decoded, one thread); decoded/compressed 2.64. Every row of all three objects has `text`, `language`, `warc_record_id` and `url` (rows 272,807 high, 231,458 medium, 385,414 low; the feeder ledger line counts equal an independent `wc -l`).

Scan (both passes at once, `contain -w 3` each under `nice -n 10`, 6 busy threads; scan rate = decoded bytes / longest object time in the ledger):

| query side | documents | distinct 13-word / 8-word windows | scan s | MB/s per pass | per pipe | contain wall (13 / 8) | peak resident (13 / 8) |
|---|---|---|---|---|---|---|---|
| A: Stage B + Stage A + controls | 3,048 | 1,823,789 / 1,832,712 | 21.5 | 137.5 | 46.4 to 47.0 | 22.5 / 22.2 s | 0.35 / 0.36 GiB |
| B: A plus the 219,260 training windows | 222,308 | 142,540,396 / 143,096,430 | 27.9 | 106.1 | 35.8 to 36.4 | 101.3 / 101.8 s (query load about 73 s) | 24.4 / 24.3 GiB |

The memory ESTIMATE of section 4 was right without the training windows (below 1 GiB) and wrong with them: 6 to 10 GiB was too low by 2.4 to 4 times; two passes need about 49 GiB. The stop rule (80 MB/s per pass) is met by both rows.

Controls (declared in 5a; `analysis_A.txt`): C1 20 of 20 flagged, matched equals distinct windows for all 20, the first reference is the source object and row in all 20 (for one row the best location holds 806 of 813 windows, the other 7 sit in another row); C2a 5 of 5 at 100% in both passes (flagged by M1 too); C2b 8-word share 0.490 to 0.495 (13-word 0.483 to 0.492); C3 0 shared windows in both passes for all 20; C4: 0 of 500 and 0 of 93 flagged by M1, 0 of 593 at a 50% share in M2. The 8-word "at least one window" share of the recent encyclopedic documents is 149 of 500 and 30 of 93 (about 30%), so that cut point measures common phrases, not overlap (the boilerplate floor for any one-window count is about 30% against three files); only the 50% cut is used as a flag.

Real sets against these three files, DESCRIPTIVE ONLY (not results): M1 flags Stage B books 1, question-and-answer 1, web-edu 1, science 0, recent encyclopedic 0; Stage A 0 in all five domains; M2 at 50% or more: 0 in all ten. The three Stage B hits (132 of 790, 81 of 896 and 88 of 772 windows) point to pages with other addresses (a study-help question page, an astrology blog and an herbal-treatment page), so a copy of the text under another URL is detected as designed; they were compared by address only, not read in full.

### 10.2 Projection for the full read (ESTIMATE, from the pilot rates; replaces the section 7 estimate columns only after the owner's go)

- Decoded volume: 7.95 TB (itself an ESTIMATE from 20 HEAD sizes) times 2.64 = about 21.0 TB (section 7 assumed 17.6 to 19.8 TB; the ratio comes from one object per tier).
- Scan-bound at the current cap (3 workers per pass): 42.4 h without the training windows, 55.0 h with them; at 6 workers per pass about 21 h and 28 h.
- Network-bound floor: 7.95 TB at 110 MB/s is 20.1 h (at 52 MB/s 42.5 h). The compressed input the scan consumes is 17.4 MB/s per worker, so about 6 workers per pass already ask for the measured ceiling and 12 would only help if parallel connections really add rate, which the pilot could not show.
- So N1 takes roughly 20 to 55 hours (about 1 to 2.3 days), inside the 6-day stop rule; the cheapest honest first step is 3 workers per pass, query side without the training windows.
- Not measured: a sustained https run over many objects, retries (the feeder has none: a failed object ends its pipe and is recorded in the ledger, so a full run needs an object-level retry before it starts), N2 parquet decoding, the Q16 scored set (1,024 documents) on the query side (not yet extracted), the benchmark-item add-on of rule 3 (stays off).

### 10.3 Owner decision after the pilot (2026-10-25 about 9:4x PM, selector answers, exact)

Full read of the 7.95 TB public set (N1): "Not now". Gated Nemotron-CC-v2 and v2.1 (N2): "Skip the gated sets". So nothing more is downloaded, N2 is dropped unless the owner reopens it, and no Nemotron-side exposure flags exist: the Nemotron teacher score has no exposure split from this check. On a later yes for N1: tell mac-lead first, add an object-level retry to the feeder, extract the Q16 scored-set text (1,024 documents), run at 3 workers per pass under nice 10 (about 42 h without the training windows), then fill this section and mail t64-training the flag counts.
