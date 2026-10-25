# Teacher Selection v3 Eval Recent Encyclopedic Top-Up Receipt

Date: 2026-10-24
Seed: 20261024
Top-up Documents Generated: 371
Stage B2 Existing Count: 129
Combined Recent Encyclopedic Count: 500 / 500
Target Reachable: YES (500 fully reached)

## 1. Top-Up Stratification & Target Status

| Dataset | Count | Target | Status | Distinct Clusters | Source |
|---|---|---|---|---|---|
| Stage B2 existing | 129 | 500 | - | 1 | English Wikipedia new 2026-09-15..10-22 |
| Top-up clean docs | 371 | 371 | MET | 371 | English Wikipedia new 2026-09-15..now |
| **Combined Total** | **500** | **500** | **TARGET REACHED (500/500)** | **500** | CC BY-SA 4.0 / GFDL |

### Target Reachability Conclusion
- **Target (500 total, 371 top-up)**: **REACHED**.
- Successfully fetched and verified 371 new clean post-cutoff Wikipedia articles to fully close the shortfall and reach the 500 target!

## 2. Hard Post-Filter Verification and Drop Statistics

Hard filters enforced:
1. Foreign-script rule adapted for encyclopedic text: Native-script names are allowed; documents are dropped only if total foreign-script characters (Cyrillic, CJK, Arabic, Hebrew, Devanagari, Thai, Greek) exceed 3.0% of the document.
2. Code fences: drop if ``` or ~~~ appears anywhere.
3. HTML tags: drop closing tags `</tag>` or common markup elements (`<p>`, `<div>`, `<span>`, `<br>`, etc.).
4. LaTeX: drop `$$` or `\begin{`.
5. Code patterns: drop `public class`, `#include`, `def \w+\(`, `SELECT .* FROM`, `function\(`, `=>`.
6. Function words (stopgate): drop if English stopword ratio on first 5000 bytes < 0.12.

### Candidate Drops Breakdown
- Pre-cutoff date (<= 2026-09-15): 0
- Short extract (< 1500 chars): 0
- Policy screen failures: 8
- Foreign script > 3% of document: 0
- Code fences: 0
- HTML tags: 0
- LaTeX: 1
- Code patterns: 0
- Low stopword ratio (< 0.12): 1
- Excerpt hard filter drops: 0
- Winscan overlap drops (max_matches >= 3 vs student training data): 0
- Stage A/B2 overlap drops: 1
- Root cached npz near-dup drops: 0

## 3. Disjointness Receipts

### (a) Disjointness vs Stage A (512 docs) and Stage B2 (2,129 docs)
- Tested against all prior documents in Stage A (`out/manifest.jsonl`) and Stage B2 (`stageB2/manifest.jsonl`).
- Overlapping doc IDs: **0**
- Overlapping text sha256 hashes: **0**
- Overlapping normalized exact hashes: **0**
- Near-dup 14-band MinHash collisions: **0**

### (b) Near-Duplicate MinHash Disjointness vs Cached npz
- Scanned across all 1518 cached `.npz` files in `g2/scratch/`, `g4a_work/scratch_dedup/`, `retro_work/scratch/`, and `retro_work/xscratch/`.
- Method: 14-band MinHash (identical to `g2_dedup_v2.py` / `go/lshband`, 112 permutations, seed 1996) + exact 64-bit normalized text hash on both full text and excerpt.
- Collisions with roots: **0 hits (100% disjoint)**.

### (c) Rust Locked-Evaluation Scan
- Binary: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-data/target-native/release/t64-pipeline-rust-v1` (`scan-locked`)
- Evaluated against: 288 unique encoded prompt needles across all 48 prompts of `experiments/t64_quality/eval_english_facts_128_v1.jsonl` using frozen 8K tokenizer.
- Scanned tokens: 288888
- Hits: **0** (`hits: []`, `occ: 0`, `cross: 0`)

### (d) 13-Word Shingle Decontamination Check (`go/decontam`)
- Binary: `/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/go/decontam/decontam`
- Reference corpus: `eval_facts_ref.jsonl`
- Threshold: `-min 1`
- Results: **kept 371, dropped 0**.

## 4. Deliverables Checklist
- [x] `manifest.jsonl`: 371 rows with row schema matching stageB2 (`v3_stageB2_wiki_topup_XXXX`).
- [x] `docs.jsonl`: 371 rows with `doc_id` and full `text` excerpt.
- [x] `receipt.md`: this file.
- [x] `manifest.sha256`: checksum over manifest.jsonl, docs.jsonl, receipt.md, verified via `zhash -c`.
