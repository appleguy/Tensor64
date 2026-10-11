# Tensor64 Ultra dataset round 4: measured expansion, contamination and 150 independent fact anchors

Date: 2026-10-11
Repository: Tensor64 (main-only)
Execution: Mac Pro CPU-only; existing MPS training, Nintendo Power work and production tokenizer untouched
Status: New programs, tests and diagnostics; NO model training authorization or benchmark gold certification.

## Results at a glance

1. **Seed review**: \`training_material/seed_claim_evidence_v1.json\` records 4 primary-source corroborations, 3 source-specific secondary corroborations and 12 entries needing a claim-level review. All 19 revised seeds from round 3 remain \`eligible_for_training=false\`. Corroboration is for one or more specified claims, not comprehensive verification of the entire answer. There was no silent change to \`synthesize_retro_persona.py\`.
2. **Evaluation expansion**: \`training_material/build_retro_eval_v3.py\` derives 90 new, distinct numeric code-to-meaning assertions from exact dated primary RFCs: 24 RFC 1035 DNS type/QTYPE/class mappings, 41 RFC 2616 HTTP/1.1 status mappings, and 25 RFC 1459 IRC numeric replies/errors. For each it stores a human-review-required fact id, original RFC text SHA-256, source URL and original document line. The immutable v3 file has 300 cases: **150 independent factual assertions** (60 prior anchors + 90 new mappings), 90 derivatives/paraphrases (not additional facts), 30 multi-turn tests and 30 abstention tests. These 150 facts are concentrated in networking/technical standards and should not be represented as broad retro-gaming coverage or human-certified gold data.
3. **Contamination checking**: \`training_material/contamination_screen.py\` reports exact, trigram and domain/topic proxy matches separately. Against the full Pan Docs \`src\` tree (76 Markdown documents) and v3 evaluation, there were 7 topic review leads and no high-trigram or exact matches. This is **NOT** semantic proof of no leakage. An explicit conservative \`--block-eval-domain game_boy_hardware --block-eval-family pandocs_memory_map\` produces **48 enforced held-out cases**. New \`--strict\` exits nonzero if any lexical candidates or hard topic blocks are present.
4. **Full Pan Docs extract**: At pinned git revision \`0191af06ac49661587dcde3d57a241a626b8df75\`, 76 Markdown files summed to approximately 446,907 raw bytes. The protected private extraction yielded 75 nonempty sources, 321,564 cleaned UTF-8 bytes, 1,370 paragraph locators, 1,352 distinct paragraph SHA-256s and 18 repeated paragraph hashes. See \`docs/research_notes/2026-10-11_pandocs_full_extraction_summary.json\`. Original and cleaned text remain private. Pan Docs upstream README and LICENSE specify CC0 1.0; modern editorial content and benchmark overlap require content/temporal/contamination review.
5. **Historical prose tokenizer diagnostic**: Eight Project Gutenberg original texts were downloaded privately, with three other requests returning errors and no retries after the bounded attempt. A marker-based cleaner removed Gutenberg headers/footers, retaining 4,658,578 cleaned UTF-8 bytes. These are diagnostic-only; individual book/edition rights and Gutenberg distribution conditions have **not** been cleared as machine-learning training inputs. Six entire books provided 3,675,199 UTF-8 bytes for BPE training; two different entire books supplied 983,379 held-out bytes. No model tokenizer was changed.

### Measured matched BPE comparison

Results from \`docs/research_notes/2026-10-11_tokenizer_4mb_diagnostic.json\`, all byte-level BPE, same train/test texts:

| Tokenizer | Actual vocabulary | Held-out literary tokens | Literature bytes/token | Retro v1 tokens | Estimated factorized head b1_q14 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh 2K | 2048 | 327,876 | 2.9992 | 2147 | 166,400 |
| Fresh 4K | 4096 | 297,526 | 3.3052 | 1917 | 299,520 |
| Fresh 8K | 8192 | 274,767 | 3.5790 | 1719 | 565,760 |
| Existing 8K | 8192 | 290,181 | 3.3888 | **1510** | 565,760 |

The new 8K uses ~5.3% fewer tokens than the production 8K on literary heldout, but the existing 8K is more compact on short retro Q&A. Corpus mismatch/period literary style make this diagnostic, not justification for tokenizer replacement. Head numbers assume rank-128 factorization, d_model=512 and the proposed \`b1_q14\` packing. They are *not* actual RAM allocations or native N64 throughput.

### Full source & evidence provenance

- Pan Docs source checkout: \`/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_full_20261011/\`
- Pan Docs cleaned text: \`cc0_pandocs_full_20261011/cleaned_text/\` (private)
- RFC 1035, 1459, 2616 originals (only for benchmark evidence): \`/Volumes/NVM/Tensor64-Private/working/t64-corpus/rfc_eval_sources_20261011/\`
- Public RFC hash pin record: \`training_material/source_manifests/rfc_eval_snapshot_hashes.json\`
- Project Gutenberg diagnostic raw/clean: \`/Volumes/NVM/Tensor64-Private/working/t64-corpus/public_domain_literature_diagnostic_20261011/{raw,clean}/\`
- Public metadata-only inventory: \`docs/research_notes/2026-10-11_pd_literature_diagnostic_inventory.json\`
- Source-specific seed evidence: \`training_material/seed_claim_evidence_v1.json\`

No raw magazine, Usenet, copyright-uncertain text, private source blobs or model weights were committed. The pre-existing untracked Nintendo Power helper directory stays untouched.

### Reproduction and regression

\`\`\`sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
python3 -B -m unittest discover -s training_material -p 'test_retro_data_round4.py' -v
python3 -B -m unittest discover -s training_material -p 'test_retro_data_round3.py' -q
python3 -B -m unittest discover -s training_material -p 'test_corpus_program.py' -q
python3 -B -m unittest discover -s training_material -p 'test_audit_corpus_quality.py' -q

python3 -B training_material/build_retro_eval_v3.py \
  --source-dir /Volumes/NVM/Tensor64-Private/working/t64-corpus/rfc_eval_sources_20261011
python3 -B training_material/contamination_screen.py \
  --train-dir /Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_full_20261011/src \
  --block-eval-domain game_boy_hardware \
  --block-eval-family pandocs_memory_map \
  --strict
\`\`\`

The last command is expected to return exit status 2 because known topic holdouts exist. Its failure is the security/quality gate doing the right thing, not a test failure.

The larger tokenizer measurement was run with \`nice -n 10 /opt/anaconda3/bin/python3\`. It used CPU text tokenizers, no training model, no artifact mutation and no package install.

## Remaining risks

- Only 7 of the 19 seed answers have any source-specific corroboration; none have final claim-by-claim gold certification or training permission.
- RFC code mapping cases count as distinct factual assertions but give limited coverage of gameplay, general language, and period persona.
- The contamination detector is **lexical/topic**, not a calibrated neural semantic similarity system. Topic-level exclusions are mandatory and must follow exact downstream source relationships.
- Modern Pan Docs editorial text may mention discoveries unknown in September 2002; historical topic alone is not enough to certify historical knowledge.
- Project Gutenberg originals and derivative distribution need title-by-title rights review for training and model redistribution.
- Literature-heavy token fertility says little about actual interactive Ultra quality and no native N64 tokens-per-second result was measured.
- Benchmark v3 itself is candidate only and needs deliberate human adjudication and source-version archival before release-quality claims.

## Next eight increments, ordered by impact

1. **Gold adjudication**: inspect/cross-check all 19 seed rewrites and all 150 independent fact assertions; record corrected ground truth or retire ambiguous cases, preserving immutable v1-v3.
2. **Game breadth expansion**: source 100+ unique game/platform-specific facts from rights-reviewed structured sources (Wikidata CC0, official manuals/primary data) with platform/version discrimination and 2002 historical cutoff.
3. **True semantic leakage screening**: evaluate a *cached local CPU embedding model* against manually labeled positive and negative overlap pairs. Do not download large embeddings or use the MPS GPU while training runs are active. Report precision/recall and distinguish approximate semantic risk from exact duplication.
4. **Temporal quarantine**: extract dated Pan Docs claim spans and classify pre-2002 observations vs retrospective material; encode approvals at chunk level and reject unverified era claims.
5. **Approved conversational corpus**: build rights-audited era conversation sources rather than repeating synthetic templates; per-author rights and PII are first-class fields.
6. **Representative tokenizer trial**: construct byte- and topic-balanced train/test sets with retro dialogues, computing, science, literature; compare 2K/4K/8K BPE, and optimize N64 head footprint + tokenizer fertility jointly.
7. **End-to-end data adapter**: link immutable per-source hashes, paragraph references, approved splits and token bins to \`experiments/t64_quality/tokenizer_data.py\` behind a disabled feature flag. Fail closed when provenance/rights/holdout gates fail.
8. **Matched small pilot decision**: only after source admissibility, heldout isolation and resource approval, compare 8.8M and 20M models on E1-E4 with fixed compute/characters and evaluate accuracy, fluency and real N64 throughput.

Suggested next turn: implement #1-#5 as far as evidence/resources allow, test thoroughly, and commit only new clean code, manifests, and provenance.
