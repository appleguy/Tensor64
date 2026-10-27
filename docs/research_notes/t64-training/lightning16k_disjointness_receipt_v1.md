# Lightning 16K Q16 disjointness and leakage receipt

**Disposition: leakage hold OPEN; teacher comparison UNCLEAN.** This receipt records corpus identity, item-level lexical findings, and known gaps. Match candidates need review; this is not leakage clearance or a panel freeze.

## Inputs and membership

All SHA-256 values below pin the exact input or generated manifest. Local decoded text and raw document hashes remain in private scratch.

| Role / scope | Items and identity | SHA-256 / status |
|---|---|---|
| Q16 train source | 219,260 documents; 900,002,942 UTF-8 bytes; source export manifest | `8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f` |
| Q16 train source membership | `selected_doc_hashes.txt`, 219,260 hashes | `0419fcfd11d6816685f2060e7632f887b80b6ca8bc4be9f6f0491686dc69473c` |
| Lightning 16K train + selection re-encode | tokenizer `1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db`; re-encode manifest at `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q16_lightning16k_reencode_20261027/train_export/reencode_manifest.json` | manifest `206db2a19898166b1843d90fbd07b2091a9c46c1212f545dbfc3d83a3b2543f2` |
| Q16 train re-encode | 219,260 documents; 223,898,613 tokens including EOS; source and target round trips passed for every document | target decode was also checked against every source document SHA before scanning |
| Q16 selection candidate | tuning receipt binds it to the train export; 968 documents; 4,004,778 UTF-8 bytes; original selected-hash list | receipt `12e10379b3df1624b5ee0ef066b3d6d1d8cdf52524221a7fa4d68fd8b9cf11d3`; hashes `ad0c40aa1fc80ca94ee024bd2c6c980c6d3899e213f0925fa0ef92a345616352` |
| Lightning 16K selection re-encode | 968 documents; 1,004,098 target tokens including EOS | same re-encode manifest above; source and target round trips passed for every document |
| Stage A clean candidate panel | 499 documents; candidate selection panel, role not frozen | manifest `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee` |
| Stage B final candidate panel | 2,499 documents; candidate confirmation panel, role not frozen | manifest `0ffd757a2170dbe634921a34635517103ae0e7f3e853b240ba5e0946d569b360` |
| Locked evaluation fixtures | locked48, factual-likelihood 600, freeform 100 | `eval_english_facts_128_v1.jsonl`: `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`; `factual_likelihood_v1/items_v1.jsonl`: `870e92532de085e3c3cfe04e50d543b145b8e694194182363ff1033bbc12509a`; `factual_likelihood_v1/freeform_v1.jsonl`: `ab3f929af21f35dc6736cfe0a1c537d0996b833bcf7571889cc9a999fa97a288` |

The exact train-versus-selection document-hash intersection is zero. Stage A and Stage B are candidate panels, not owner-selected final roles. No final confirmation membership manifest or freeze-level lockbox membership manifest was supplied; the fixtures above pin item content, not the eventual run assignment. The exact screen and data selection therefore remain open.

The existing Q16 receipt at commit `0bcfaabd10fd63e2c1f9113705675cc29f1938ab` reports zero Q16-vs-Stage-A and Q16-vs-Stage-B matches under its enumerated exact-ID, raw-text-hash, normalized-text-hash, and 14×8 MinHash / exact-Jaccard ≥0.70 rules. It also reports zero Stage-A-vs-Stage-B matches. The Lightning re-encode preserves each source document hash and target-decode text hash, so those content-level findings apply to the same source membership; this receipt does not claim that the Stage-A/Stage-B comparison was rerun by the scan below. Near-duplicates below that MinHash threshold and semantic or source-family overlap remain untested.

## Leakage rerun on the Lightning-tokenized content

The rerun used `experiments/t64_quality/audit_contamination_independent_v1.py` from repaired commit `a1f5fff1c682a87f5f6026e6f028814bbf0ab6fe` (script SHA-256 `f40ad072099329e10c3d7a55c56d72c25011acd93a5c2ffcb4e1f8934fd16647`) and the local `leakage_v2.patch` SHA-256 `1de4b5ad6a1742fd7fe7c94e2ebe83b915fb667dd7e6a207ece2c8495ff7a70c`. The tail-inclusive 60-word window function was regression-tested. Train was scanned at `pretrain_frac=1.0` in three `nice 10` CPU partitions; selection was scanned at `1.0` in one partition. The scanner used exact whole-unit and 13-word matches (M1), and ≥0.8 content-word containment with the answer in the same window (M3). It does not run MinHash over pretraining windows (M2).

**HOST lexical candidates** (all train and selection documents were scanned; counts are unique document, evaluation-item, and document-item combinations after deduplicating repeated windows):

| Corpus | Method | Documents | Items | Document-item pairs |
|---|---|---:|---:|---:|
| Q16 train | M1 exact whole-unit | 11 | 10 | 15 |
| Q16 train | M1 exact 13-word subspan | 0 | 0 | 0 |
| Q16 train | M3 containment plus answer | 287 | 64 | 419 |
| Q16 selection candidate | M1 exact whole-unit or 13-word subspan | 0 | 0 | 0 |
| Q16 selection candidate | M3 containment plus answer | 2 | 2 | 2 |

M1 and M3 results are review candidates. The 287 train documents and 419 M3 pairs are not confirmed contamination. The output also reports 52 factual-likelihood items and 12 freeform items among train M3 findings. No SFT membership set was supplied, so the patched all-user-turn check was not run.

The sanitized item-level sidecar is [lightning16k_locked_overlap_hmac_v1.jsonl](lightning16k_locked_overlap_hmac_v1.jsonl), SHA-256 `33ed9a07c9c6fec94223e078d1db755bbed3277a52a9bc20f48da1030a136263`. It contains 436 unique document-method-item records with keyed document identifiers and evaluation IDs; it contains no text or raw document hashes. The 32-byte HMAC key is retained with mode 0600 at `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q16_lightning16k_reencode_20261027/hmac.key` for the independent rerun. Re-encoded token IDs, scan input JSONL, raw scanner flags, and snippets stay in that private local scratch tree. Its audit-input manifest SHA-256 is `ba72a6f2d70f470b95addc5735a9cd01672459865c94367f841fc865ad90fa36`.

## Previously confirmed General-root prompt hits

The earlier General-root scan flagged 178 training documents and four validation documents containing true raw locked-prompt text (182 documents / 189 occurrences across that run); none of the hits was a tokenizer-only artifact. The pinned General-root build-manifest SHA is `d2f24e774cca53513b853954a33a01d9be014fb5e5be310b2e6e0ce25d475930`; the HMAC hit sidecar SHA is `9641f221c90157c580ec956095e7b0c5cb91e13383870eba4378b5e2ad652866`. The Q16 source list has 218,841 of 219,260 hashes present in that General root. These are legacy-root findings; without the prior HMAC key/crosswalk, this receipt does not claim that all 178 rows are in the current Q16 train subset. Their disposition remains open.

The pre-existing Q16 lockbox scan separately found 11 Q16 documents matching 10 locked items by exact normalized whole-unit (15 pairs), plus 287 documents / 419 review-only containment-plus-answer pairs. The current independent Lightning-content scan reproduces those aggregate counts under its own implementation and adds two selection-candidate M3 pairs. Existing HMAC sidecars remain pinned at `q16_locked_eval_candidates_hmac.jsonl` SHA `8c474fe6c4b5d425a45e22b750caff045c2eff1ecd5154770528fba6e6d764e7` and `q16_locked_eval_overlap_hmac.tsv` SHA `d52a60e82d872fbd9b3f72af50ae209216a629e003eb067b9e0fc9d796c6cfcd`.

## Verification and reviewer rerun

Task-venv (`Python 3.12.16`, `tokenizers 0.23.3`, NumPy 2.5.4) checks passed: 19 tests across `test_leakage_regressions_v1.py`, `test_audit_contamination_independent_v1.py`, and `test_build_document_disjoint_corpus_v2.py`; plus seven tests in `test_extra_corpus_root_v1.py`. No tokenizers-version failure occurred in these corpus checks. The scan itself is HOST lexical evidence; no PHYS, EMU, SIM, model score, training, or GPU work was performed.

**Independent rerun requested from t64-reviewer:** verify the re-encode manifest and target tokenizer hashes; decode every target train and selection row and compare the pinned per-document SHA; rerun the repaired audit script at `pretrain_frac=1.0` over `train_00.jsonl`, `train_01.jsonl`, `train_02.jsonl`, and `selection_00.jsonl` under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q16_lightning16k_reencode_20261027/audit_inputs`; compare the per-item counts and HMAC sidecar using the retained local key; then check the prior Stage-A/Stage-B receipt and list any mismatches. Reviewer should preserve the separate General-root 178+4 findings and must not treat this receipt as a clearance or freeze verdict.
