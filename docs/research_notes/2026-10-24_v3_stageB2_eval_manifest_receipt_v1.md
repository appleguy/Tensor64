# Teacher Selection v3 Stage B2 Eval Manifest Receipt

Date: 2026-10-24
Seed: 20261024
Total Documents: 2129
Target Spec: `/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md` (lines 154-200, 258-268)

## 1. Domain Stratification, Document Counts, and Shortfalls

| Domain | Count | Target | Status | Distinct Clusters | Shards / Sources |
|---|---|---|---|---|---|
| web-edu | 500 | 500 | MET | 458 | `007_00002.jsonl`, `007_00003.jsonl` (FineWeb-Edu, ODC-By 1.0) |
| books | 500 | 500 | MET | 500 | `public_library_1929_dolma-0002.json.gz` (Public Domain) |
| qa | 500 | 500 | MET | 12 | 4 shards: `stackexchange-dolma-0002, 0003, 0007, 0010` (CC BY-SA 4.0) |
| science | 500 | 500 | MET | 500 | 3 shards: `licensed_pubmed-0002, 0003, 0005` (CC BY 4.0) |
| recent encyclopedic | 129 | 500 | **SHORTFALL (-371)** | 1 | `wiki_recent` (English Wikipedia new 2026-09-15..10-22, CC BY-SA 4.0 / GFDL) |
| **Total** | **2129** | **2,500** | **SHORTFALL (-371)** | | |

### Recent Encyclopedic Shortfall Analysis
- **Available clean inventory**: Exactly 129 clean post-cutoff Wikipedia articles (created 2026-09-15..2026-10-22, >=1500 chars, passing `policy_screen_pretrain_v1`, `winscan_wiki.json` max_matches < 3, and all hard post-filters) were backfilled after holding out the 102 Stage A articles.
- **Specification compliance**: Per task instructions, all 129 available clean articles were selected and the shortfall of 371 documents is explicitly reported. **No padding from older pre-cutoff Wikipedia was performed.**

### Retro Gaming Inventory Note
- `retro gaming`: **MISSING**
- No independent English retro inventory exists outside `retro_root_i`/`g4a`/`g3` with license info. As required by specification, this domain is recorded as MISSING and not invented.

## 2. Hard Post-Filter Verification and Drop Statistics

Hard filters enforced on ALL domains:
1. Non-English scripts: drop if any run of >=10 characters in Cyrillic, CJK, Arabic, Hebrew, Devanagari, Thai, Greek.
2. Code fences: drop if ``` or ~~~ appears anywhere.
3. HTML tags: drop closing tags `</tag>` or common markup elements (`<p>`, `<div>`, `<span>`, `<br>`, etc.).
4. LaTeX: drop `$$` or `\begin{`.
5. Code patterns: drop `public class`, `#include`, `def \w+\(`, `SELECT .* FROM`, `function\(`, `=>`.
6. Function words (stopgate): drop if English stopword ratio on first 5000 bytes < 0.12.

### Per-Rule Candidate Drops (During Candidate Screening)
- **web-edu drops**: {"low_stopword_ratio": 3, "non_english_script": 13, "html_tag": 1}
- **books drops**: {"html_tag": 8, "code_pattern": 3, "latex": 1, "low_stopword_ratio": 3}
- **qa drops**: {}
- **science drops**: {"code_pattern": 9, "low_stopword_ratio": 1}
- **recent encyclopedic drops**: {"non_english_script": 19, "low_stopword_ratio": 1}

### Stage A Filter Report Audit
Evaluated all 512 Stage A documents from `/Volumes/NVM/Tensor64-Data/v3_eval_work/out` against the same hard post-filters (without modifying `out/`):
- Total Stage A documents: 512
- Stage A documents dropped by hard filters: 13 (2.5%)
- Breakdown: 10 non-English script runs (mostly transliterated names/scripts in wiki), 3 code patterns (`def x(`, `function(`, `=>`).
- Detailed report written to `stageB2/stageA_filter_report.json`.

## 3. QA Allowed Non-Technical Sites & Balancing Analysis

Target criteria:
- English-language non-technical StackExchange sites only.
- Exclude technical sites (stackoverflow, superuser, softwareengineering, sitecore, ethereum, unix, etc.) and non-English sites (russian, esperanto, es/ru.stackoverflow, german, french, etc.).
- Target >=8 allowed distinct sites with >=40 docs each.
- Cap any single site at <= 12% (<=60 docs).

### Unused Shards Probing Report
As required by task instruction, probed 8 unused common-pile stackexchange shards:
- `stackexchange-dolma-0005.json.gz`: 100% `math.stackexchange.com` (excluded: technical/math/LaTeX)
- `stackexchange-dolma-0006.json.gz`: 100% `math.stackexchange.com` (excluded: technical/math/LaTeX)
- `stackexchange-dolma-0013.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
- `stackexchange-dolma-0014.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
- `stackexchange-dolma-0015.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
- `stackexchange-dolma-0017.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
- `stackexchange-dolma-0018.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
- `stackexchange-dolma-0019.json.gz`: 100% `stackoverflow.com` (excluded: technical/code)
All 8 probed unused shards contained exclusively technical/code/math sites. Per specification, stopped after probing 8 shards and extracted allowed non-technical English sites from shards 0002, 0003, 0007, 0010.

### Final QA Site Distribution (12 distinct sites, all >=41 docs, cap <= 8.4%)
Total QA documents: 500 across 12 distinct sites (exceeding >=8 sites requirement):
- `outdoors.stackexchange.com`: 42 docs (8.4%)
- `fitness.stackexchange.com`: 42 docs (8.4%)
- `diy.stackexchange.com`: 42 docs (8.4%)
- `movies.stackexchange.com`: 42 docs (8.4%)
- `money.stackexchange.com`: 42 docs (8.4%)
- `expatriates.stackexchange.com`: 42 docs (8.4%)
- `parenting.stackexchange.com`: 42 docs (8.4%)
- `music.stackexchange.com`: 42 docs (8.4%)
- `philosophy.stackexchange.com`: 41 docs (8.2%)
- `pets.stackexchange.com`: 41 docs (8.2%)
- `skeptics.stackexchange.com`: 41 docs (8.2%)
- `sound.stackexchange.com`: 41 docs (8.2%)

Every site complies with the <= 12% cap (highest is 42 docs = 8.4%).
All 12 sites have >= 41 documents (exceeding the >=40 requirement).

## 4. Disjointness Receipts

### (a) Disjointness vs Stage A (512 docs)
- Tested against all 512 Stage A documents from `/Volumes/NVM/Tensor64-Data/v3_eval_work/out/manifest.jsonl`.
- Overlapping doc IDs: **0**
- Overlapping text sha256 hashes: **0**
- Overlapping normalized exact hashes: **0**
- Near-dup 14-band MinHash collisions: **0**
- Candidates dropped during Stage A filter: 7

### (b) Shard Disjointness vs Every Root Build Manifest
Checked input_files and shards in all 7 production roots:
- `g2_root_a`: 0 overlapping shards
- `g3_root_c2`: 0 overlapping shards
- `g3_root_d`: 0 overlapping shards
- `g4a_root_h`: 0 overlapping shards
- `retro_root_i`: 0 overlapping shards
- `g1fix_root`: 0 overlapping shards
- `g1_root_20261018`: 0 overlapping shards

### (c) Near-Duplicate MinHash Disjointness vs Cached npz
- Scanned across all 1518 cached `.npz` files in `g2/scratch/`, `g4a_work/scratch_dedup/`, `retro_work/scratch/`, and `retro_work/xscratch/`.
- Method: 14-band MinHash (identical to `g2_dedup_v2.py` / `go/lshband`, 112 permutations, seed 1996) + exact 64-bit normalized text hash on both full text and excerpt.
- Candidates dropped due to near-dup collisions with roots: 0
- Final Stage B2 collision count: **0 hits (100% disjoint)**.

### (d) Rust Locked-Evaluation Scan
- Binary: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/target-native/release/t64-pipeline-rust-v1` (`scan-locked`)
- Evaluated against: 288 unique encoded prompt needles across all 48 prompts of `experiments/t64_quality/eval_english_facts_128_v1.jsonl` using frozen 8K tokenizer (`experiments/t64_quality/tokenizer.json`).
- Scanned tokens: 2043103
- Hits: **0** (`hits: []`, `occ: 0`, `cross: 0`)

### (e) 13-Word Shingle Decontamination Check (`go/decontam`)
- Binary: `/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/go/decontam/decontam`
- Reference corpus: `eval_facts_ref.jsonl` (42 sampled 13-word shingles, fnv64a % 8 == 0)
- Threshold: `-min 1` (any single shared sampled 13-word shingle drops document)
- Results: **kept 2129, dropped 0**.

## 5. Tool Versions and Commit SHAs
- Tensor64 commit SHA: 51b03763f59065e199046a5cc1ae8d03f9cc9bb3
- zagent commit SHA: e167886a82043d299c7a742c83d1a06c47031dc3
- Tokenizer: `experiments/t64_quality/tokenizer.json` (SHA256: `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`)
- Locked fixture: `experiments/t64_quality/eval_english_facts_128_v1.jsonl` (SHA256: `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`)

## 6. Deliverables Checklist
- [x] `manifest.jsonl`: 2129 rows with all required schema fields.
- [x] `docs.jsonl`: 2129 rows with `doc_id` and full `text` excerpt.
- [x] `receipt.md`: this file.
- [x] `manifest.sha256`: checksum over manifest.jsonl, docs.jsonl, receipt.md, verified via `zhash -c`.
- [x] `stageA_filter_report.json`: audit report of hard filters on Stage A.

## Review addendum (t64-data, 2026-10-24 22:4x)
- Dropped v3_stageB2_web-edu_0147 (adb command-line syntax doc, code-like); v3_stageB2_web-edu_0064 kept (regex false match on "public classrooms"). web-edu now 499, total 2128. Final hash list covers manifest, docs, receipt.
- Stage A (out/) is UNCHANGED but 13 docs fail the hard filters (stageA_filter_report.json; 10 foreign-script runs, mostly wiki names, 3 code patterns); filtered Stage A set: stageA_clean/ (499 docs).
