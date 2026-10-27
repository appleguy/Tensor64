# Q16 leakage and disjointness receipt

**Disposition: leakage hold remains open.** The results below are bounded to the enumerated memberships and lexical rules. They do not establish semantic or source-family independence. Use the phrase “no matches under enumerated rules” only for the specific comparisons marked zero below.

## Results

| Comparison | Result | Interpretation |
|---|---:|---|
| Q16 selection vs Stage A (499 docs), exact document ID | 0 | No identity matches. |
| Q16 selection vs Stage A, raw UTF-8 text SHA-256 | 0 | No byte-identical text matches. |
| Q16 selection vs Stage A, NFKC + casefold + collapsed-whitespace SHA-256 | 0 | No normalized whole-document matches. |
| Q16 selection vs Stage A, established MinHash 14×8 candidate rule, exact 5-word-shingle Jaccard ≥0.70 | 0 candidates / 0 verified pairs | No matches under this rule; it has low recall around Jaccard 0.5–0.6 and does not test semantic/source-family overlap. |
| Q16 selection vs Stage B (2,499 docs), same four rules | 0 | No matches under the enumerated rules. |
| Stage A vs Stage B, exact ID, raw SHA, normalized SHA, MinHash 14×8 with exact Jaccard ≥0.70 | 0 | No matches under the enumerated rules. |
| panel64 ID membership vs Stage A | 64/64 IDs present | panel64 is a Stage A subset by ID. Its scoring JSONL contains no source text, so it had no independent text fingerprint scan. Q16 vs Stage A was scanned above. |
| Q16 selection vs prior General root document-hash sidecar | 218,841/219,260 selected hashes present | The Q16 selection is largely a subset of this General root. The 419 absent hashes are not explained by this membership check. This is a membership result, not evidence of evaluation leakage by itself. |

### Locked evaluation and factual benchmark scan

All 219,260 Q16 documents (900,002,942 decoded UTF-8 bytes; 146,641,041 words) were scanned locally. The patched pretraining window rule covers every row with 60-word windows at stride 45 and explicitly appends the final non-stride-aligned tail. Q16 text was partitioned across three `nice 10` CPU workers. The scan used M1 exact whole-unit matches on the normalized word stream and M3 content-word containment with the answer present in the same window. The script does not run MinHash on pretraining windows; these evaluation-set results therefore do not include MinHash.

| Method | Distinct Q16 docs | Unique eval items | Unique doc-item pairs | Meaning |
|---|---:|---:|---:|---|
| M1 exact normalized whole-unit | 11 | 10 | 15 | Direct lexical matches requiring manual disposition before any freeze. One locked48 item, seven MC factual items, and two freeform items were matched. |
| M3 containment + answer | 287 | 64 | 419 | Review candidates only; not proof of contamination. Fifty-two MC factual items and twelve freeform items were represented. |

The sanitized item-level records use keyed HMACs for Q16 row identifiers and are in [q16_locked_eval_candidates_hmac.jsonl](q16_locked_eval_candidates_hmac.jsonl). Raw snippets and corpus text remain in local scratch only. The scanner’s result is a hold signal; it is not a clearance.

### Existing General-root locked-prompt hits

The pinned General-root scanner flagged 182 documents (189 exact occurrences) against 48 locked prompts. I decoded only the flagged token spans using the pinned tokenizer and classified each hit against the original prompt text: all 178 train hits and all four validation hits contain a true raw prompt; zero were token-rule artifacts. HMAC row identifiers and classifications are in [q16_locked_eval_overlap_hmac.tsv](q16_locked_eval_overlap_hmac.tsv). This confirms that the earlier 178-hit count is not explained by a tokenizer-only false positive.

## Membership scope and limitations

- The audited Q16 membership is the selected-document hash list and its decoded text export. The text receipt still pins tokenizer SHA `69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a`; the intended Lightning tokenizer SHA is `1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db`. This audit does not certify a Lightning-retokenized root.
- The panel64 IDs resolve exactly to Stage A IDs. The panel64 scoring JSONL has no text payload, so only this ID relationship was checked directly.
- No separate train, confirmation, or lockbox membership manifest was found in the inspected Q16 research directory, leakage-review directory, or v3 evaluation-work directory. This receipt does not claim coverage of unlisted memberships.
- The Q16-to-Stage A/B document comparison used exact IDs, raw UTF-8 SHA-256, the patched NFKC/casefold/whitespace fingerprint, and the existing repository MinHash implementation (112 permutations, seed 1996, 5-word shingles, 14 bands × 8 rows) followed by exact Jaccard verification at 0.70. The result says nothing about near-duplicates below that threshold or semantic/source-family overlap.
- The Q16-to-evaluation scan used all rows and tail-inclusive windows, but only M1 and M3. It did not run 14×8 MinHash on pretraining windows, nor did it run the patched SFT all-user-turn check because no SFT membership set was part of the supplied inputs.
- Raw data and text snippets were kept local. The committed sidecars contain keyed HMAC row IDs, benchmark item identifiers, methods, and classifications only.

## Inputs and hashes

| Input | SHA-256 / pinned digest |
|---|---|
| leakage_v2.patch | `1de4b5ad6a1742fd7fe7c94e2ebe83b915fb667dd7e6a207ece2c8495ff7a70c` |
| Q16 export manifest | `8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f` |
| Q16 selected-doc hash list | `0419fcfd11d6816685f2060e7632f887b80b6ca8bc4be9f6f0491686dc69473c` |
| Q16 decoded-text receipt | `e34ae0e4f7d90ae42d5a72243e92feae99bfbc0b32f10f01c4f8705e851f6f20` |
| Stage A manifest | `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee` |
| Stage B manifest | `0ffd757a2170dbe634921a34635517103ae0e7f3e853b240ba5e0946d569b360` |
| panel64 IDs | `7ae94fd646bf6016ca6a3e31f33ec9b7710985d18c0c257ab6aa33e9594a1060` |
| panel64 scoring JSONL | `dfee85814b0eebe5f7c4a7623ff21992c0b9e5836e18ea64c89b757568c0830a` |
| locked48 fixture | `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5` |
| factual MC600 JSONL | `870e92532de085e3c3cfe04e50d543b145b8e694194182363ff1033bbc12509a` |
| factual freeform100 JSONL | `ab3f929af21f35dc6736cfe0a1c537d0996b833bcf7571889cc9a999fa97a288` |
| General-root build manifest | `d2f24e774cca53513b853954a33a01d9be014fb5e5be310b2e6e0ce25d475930` |
| General-root locked-hit sidecar | `9641f221c90157c580ec956095e7b0c5cb91e13383870eba4378b5e2ad652866` |
| General-root document-hash sidecar digest from build manifest | `529c04185b1354cd8a60ef039da20c330677b7051a8315b317b2083b7c681160` |
| [Q16-to-evaluation HMAC sidecar](q16_locked_eval_candidates_hmac.jsonl) | `8c474fe6c4b5d425a45e22b750caff045c2eff1ecd5154770528fba6e6d764e7` |
| [General-root locked-hit HMAC sidecar](q16_locked_eval_overlap_hmac.tsv) | `d52a60e82d872fbd9b3f72af50ae209216a629e003eb067b9e0fc9d796c6cfcd` |

The decoded-text receipt records the 12 Q16 shard hashes and binds them to the export manifest. The MinHash parameters and normalization implementation were read from the repository’s `g2_dedup_v2.py`; the patch was applied only to a scratch copy. No repository source was changed for this audit.

## Decision

Do not close the leakage hold or freeze these panels from this receipt. Manually disposition the 11 M1 Q16 document hits; review the M3 candidates if the freeze rule requires it; provide the missing confirmation/lockbox membership manifests and panel64 source text if those sets must be certified; then rerun the enumerated checks on the final Lightning-tokenized root. This receipt reports only that there were no matches under enumerated rules for the specified Q16–Stage A/B document comparisons.
