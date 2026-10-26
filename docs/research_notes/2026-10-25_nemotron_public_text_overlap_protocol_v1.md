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

None yet. This section is empty on purpose.
