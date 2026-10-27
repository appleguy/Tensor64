# Lightning 16K Q16 candidate dispositions

Updated: {{dt}}

**Status: leakage hold OPEN; Qwen-versus-Lightning remains UNCLEAN.** This disposition creates a conservative train/selection membership view after the lexical candidates are removed. It is not clearance, an owner-selected screen, or a finalized freeze packet.

## Candidate decisions

The independently reproduced Lightning 16K scan sidecar has SHA-256 `33ed9a07c9c6fec94223e078d1db755bbed3277a52a9bc20f48da1030a136263` and 436 unique document-method-item rows. The disposition script matched every one of those rows to the private scanner flags and checked all candidate HMACs against the source membership.

| Corpus | Candidate basis | Documents | Disposition |
|---|---|---:|---|
| Q16 train | M1 exact whole-unit, 15 pairs across 10 items | 11 | `locked-item-text`; exclude all 11 |
| Q16 train | M3 containment-plus-answer, 419 pairs across 64 items | 287 | One document also has M1; 286 M3-only documents are `unresolved`; exclude all |
| Q16 selection candidate | M3 containment-plus-answer, 2 pairs across 2 items | 2 | `unresolved`; exclude both from selection |

The train M1/M3 intersection is one document, so the train exclusion union is 297 unique documents. No candidate was kept as harmless topical overlap. The document-level decisions and public evaluation IDs are in [lightning16k_q16_candidate_dispositions_v1.jsonl](lightning16k_q16_candidate_dispositions_v1.jsonl); the keyed-HMAC exclusion list is [lightning16k_q16_exclusions_hmac_v1.jsonl](lightning16k_q16_exclusions_hmac_v1.jsonl). The exclusion-list SHA-256 is `42ac65bdbd444d57d342c11f24d268f2ec8d433782972ca74cd8b95bf67b4eef`.

## Resulting membership view

Token totals include the single EOS token per document. The clean-membership SHA-256 is computed over source-order rows of `corpus<TAB>doc_hmac<TAB>tokens_including_eos<LF>` after exclusion.

| Corpus | Documents before → after | Tokens before → after | Excluded |
|---|---:|---:|---:|
| Q16 train | 219,260 → 218,963 | 223,898,613 → 223,150,977 | 297 documents; 747,636 tokens |
| Q16 selection candidate | 968 → 966 | 1,004,098 → 1,002,947 | 2 documents; 1,151 tokens |

| Corpus | Clean-membership SHA-256 |
|---|---|
| Q16 train | `3b070fc8ca834c7c0381410b9f51c6343e455dec9e6b0ca4271bdd7f31f97210` |
| Q16 selection candidate | `d9b62dc9d343f1eb235aad4edf98e5975826b663d014597b912ee6f067e990e4` |

The machine-readable totals, source-hash-manifest pins, and output hashes are in [lightning16k_q16_clean_membership_summary_v1.json](lightning16k_q16_clean_membership_summary_v1.json). These digests identify the filtered membership; the original token export is unchanged. The 32-byte HMAC key remains mode 0600 in private scratch. Raw hashes, text, flags, and snippets are not in Git.

## MinHash pretraining-window pass

The previously untested M2 pass completed on all 219,260 train documents: 146,641,041 words and 3,292,752 tail-inclusive 60-word windows at stride 45. It used 128 permutations, 3-word shingles, 32 bands × 4 rows, and exact Jaccard verification at 0.5. On the Mac CPU, three workers at nice 10 completed in 94.91 seconds. The pass found zero documents, items, or document-item pairs. Inputs were re-hash-checked with `zhash -j 3` against the pinned audit-input manifest. Details are in [lightning16k_q16_prewin_minhash_v1.json](lightning16k_q16_prewin_minhash_v1.json). This is HOST lexical evidence only.

## Still open

- **General-root 178 train + 4 validation findings:** no crosswalk to current Q16 train/selection is possible from the handed-off artifacts. The old sidecar contains keyed row HMACs, but its key and a raw-document-hash crosswalk are absent from the data handoff and the scoped training scratch. The current 218,841/219,260 General-root membership count does not identify which rows were flagged. Resolution needs the old key in secure local scratch or a keyed crosswalk from those 182 old HMACs to current Q16 document HMACs.
- **Semantic and source-family overlap:** untested; lexical M1/M2/M3 checks cannot establish it.
- **SFT all-user-turn overlap:** untested because no SFT membership set was supplied.
- **Final confirmation and lockbox membership:** no final run-assignment manifests were supplied. Stage A/B remain candidate panels, and the pinned locked fixtures identify evaluation items rather than final run membership. The exact screen and data selection must be supplied before these checks can run.
- **Stage A/B comparisons:** the earlier receipt reports zero under its enumerated rules; the reviewer checked that receipt but did not rerun those panel comparisons in the Lightning pass.

The current exclusion view is suitable for review and deterministic materialization, but it does not settle the old General-root crosswalk, semantic/source-family overlap, or final-panel membership. Keep the hold open until reviewer re-review and owner selection of the final screen.
