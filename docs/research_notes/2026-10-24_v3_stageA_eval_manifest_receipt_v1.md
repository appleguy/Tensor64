# Teacher Selection v3 Stage A Eval Manifest Receipt

Date: 2026-10-24
Seed: 20261024
Total Documents: 512
Target Spec: `/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md` (lines 154-200, 258-268)

## 1. Domain Stratification and Document Counts

| Domain | Count | Byte Range | Char Range (Excerpt) | Shard / Source |
|---|---|---|---|---|
| web-edu | 103 | 1549 - 8168 | 1549 - 8161 | `007_00001.jsonl` (FineWeb-Edu, ODC-By 1.0) |
| books | 103 | 1765 - 8179 | 1763 - 8163 | `public_library_1929_dolma-0001.json.gz` (Public Domain) |
| qa | 102 | 1516 - 7252 | 1516 - 7252 | `stackexchange-dolma-0001.json.gz` (CC BY-SA 4.0) |
| science | 102 | 1504 - 8136 | 1504 - 8134 | `licensed_pubmed-0001.json.gz` (CC BY 4.0) |
| recent encyclopedic | 102 | 2460 - 8174 | 2460 - 8172 | `wiki_recent` (English Wikipedia new 2026-09-15..10-22, CC BY-SA 4.0 / GFDL) |
| **Total** | **512** | | | |

> **Retro Gaming Inventory Note:**
> `retro gaming`: **MISSING**
> No independent inventory exists outside `retro_root_i`. As required by specification, this domain is recorded as MISSING and not invented.

## 2. Disjointness Receipts

### (a) Shard Disjointness vs Every Root Build Manifest
Checked input_files and shards in all 7 production roots:
- `g2_root_a`: 0 overlapping shards (checked 129 input files)
- `g3_root_c2`: 0 overlapping shards (checked 29 input files)
- `g3_root_d`: 0 overlapping shards (checked 36 input files)
- `g4a_root_h`: 0 overlapping shards (checked 326 input files)
- `retro_root_i`: 0 overlapping shards (checked 22 input files)
- `g1fix_root`: 0 overlapping shards (checked 25 input files)
- `g1_root_20261018`: 0 overlapping shards (checked 25 input files)

### (b) Near-Duplicate MinHash Disjointness
- Cached pass-A signature files scanned: 1518 `.npz` files across `/Volumes/NVM/Tensor64-Data/g2/scratch/`, `/Volumes/NVM/Tensor64-Data/g4a_work/scratch_dedup/`, `/Volumes/NVM/Tensor64-Data/retro_work/scratch/`, and `/Volumes/NVM/Tensor64-Data/retro_work/xscratch/`.
- Method: 14-band MinHash (identical to `g2_dedup_v2.py` / `go/lshband`, 112 permutations, seed 1996) + exact 64-bit normalized text hash on both full text and paragraph-cut excerpt.
- Candidates dropped during filtering: 0
- Final 512 evaluation documents near-dup collision count: **0 hits (100% disjoint)**.

### (c) Rust Locked-Evaluation Scan
- Binary: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/target-native/release/t64-pipeline-rust-v1` (`scan-locked`)
- Evaluated against: 288 unique encoded prompt needles (all 6 canonical forms across all 48 prompts of `experiments/t64_quality/eval_english_facts_128_v1.jsonl`) using frozen 8K tokenizer (`experiments/t64_quality/tokenizer.json`, SHA256 `1e2fcb26...`).
- Scanned tokens: 734064
- Hits: **0** (`hits: []`, `occ: 0`, `cross: 0`)

### (d) 13-Word Shingle Decontamination Check (`go/decontam`)
- Binary: `/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/go/decontam/decontam`
- Reference corpus: `eval_english_facts_128_v1.jsonl` (42 sampled 13-word shingles, fnv64a % 8 == 0)
- Threshold: `-min 1` (any single shared sampled 13-word shingle drops document)
- Results: **kept 512, dropped 0**.

## 3. Tool Versions and Commit SHAs
- Tensor64 commit SHA: ae9fd60f22c5863d240bc93c8d779753cd065643
- zagent commit SHA: 9de072495094940a7a52f2759fae95bd99fb14fc
- Tokenizer: `experiments/t64_quality/tokenizer.json` (SHA256: `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`)
- Locked fixture: `experiments/t64_quality/eval_english_facts_128_v1.jsonl` (SHA256: `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`)

## 4. Deliverables Checklist
- [x] `manifest.jsonl`: 512 rows, valid JSONL with all required schema fields.
- [x] `docs.jsonl`: 512 rows with `doc_id` and full `text` excerpt.
- [x] `manifest.sha256`: verified via `zhash -c`.
- [x] `receipt.md`: this file.

## 5. Review addendum (t64-data, 2026-10-24)
- Independence limits: qa = 1 site cluster (all 102 docs from blender.stackexchange.com; the unused SE shard is site-sorted); recent encyclopedic = 1 site (en.wikipedia.org) but 102 distinct pages; web-edu 100 hosts; books 103 and science 102 distinct clusters. Cluster bootstrap should treat qa as one cluster, or Stage B should draw qa from several SE shards.
- Retro gaming domain MISSING (above). Stage B (2,500) not built: needs t64-training's domain list and more unused shards.
- Hash list covers manifest.jsonl, docs.jsonl, receipt.md (zhash).
