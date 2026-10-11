# Tensor64 Retro Corpus: Round 3 Implementation and Evidence

Date: 2026-10-11
Branch: main only
Scope: Five increments requested after commit \`90caa13\`. Status: Implemented, with explicit data-rights, factual-review and training-readiness gates.

## Overview and outputs

1. **Corrected seed drafts**: \`training_material/corrected_retro_seeds_v1.jsonl\` contains 19 answer rewrites corresponding exactly to the 19 existing generator seeds. It does not modify the original generator. All records remain \`eligible_for_training=false\` and \`review_status=draft_corrected_requires_independent_verification\`; this is not falsely presented as 19 gold-certified answers. Important fixes: original N64 Iron Boots controls, Doom/Doom II noclip code, 40/80-conductor IDE distinction, V.90 bits/s vs baud, noncategorical troubleshooting and era-qualified Pluto classification.
2. **Verified-text ingestion**: \`training_material/ingest_verified_text.py\` consumes an immutable \`corpus_manifest.py\` manifest and SHA-256 lock, a constrained root and exact source-ID-to-local-file map. It rejects nonapproved use rights, PII-review materials, mismatched hashes, traversal/symlinks, malformed source format and oversized inputs. It deduplicates exact normalized text and can count real unique tokens with a pinned tokenizer. No source bytes are committed by this procedure.
3. **Versioned evaluation**: \`training_material/build_retro_eval_v2.py\` produces \`retro_eval_210_v2.jsonl\` plus a SHA-256 lock, from the already-frozen v1 benchmark. There are 60 factual anchors, 90 derived paraphrase/surface tests, 30 multi-turn reference tests, 15 post-2002 product traps, and 15 underdetermined questions. **150 factual question surfaces do not mean 150 independent verified facts**. The independent factual anchors remain 60; the new 90 are derived. Temporal release dates and answers need independent adjudication. Neither the original v1 nor v2 benchmark may be used for tokenizer training or SFT.
4. **Tokenizer diagnostic**: \`training_material/tokenizer_fertility_diagnostic.py\` trains fresh byte-level BPE tokenizers in memory for 2,048, 4,096 and 8,192 targets, measures fixed v1 held-out text and compares against the existing production BPE. It does not replace/modify production tokenizer files. The diagnostic training text was selected from five local text/documents totalling 43,461 UTF-8 bytes, intentionally NOT claiming training-rights certification. Evaluation text was not part of the tokenizer training set. Results in \`docs/research_notes/2026-10-11_tokenizer_diagnostic.json\`.
5. **Four mixture dry-runs**: \`training_material/mixture_dry_run.py\` models E1 education-first, E2 balanced, E3 retro-heavy and E4 approximate existing proportions. It permits no hidden repetition: deficits are explicit in *unique UTF-8 bytes*, not guessed tokens. Source-family assignment must be explicitly declared. Manifest/lock/ingestion report must match, and evaluation families or validation/test families are excluded. Reports are planning diagnostics: \`docs/research_notes/2026-10-11_mixture_feasibility.json\` and \`docs/research_notes/2026-10-11_pandocs_pilot_mixture.json\`.

## First real approved-license source pilot

The original upstream Pan Docs repository states its content is CC0-1.0 (public domain dedication):
- https://github.com/gbdev/pandocs
- https://gbdev.io/pandocs/
- https://github.com/gbdev/pandocs/blob/0191af06ac49661587dcde3d57a241a626b8df75/LICENSE

At pinned upstream revision \`0191af06ac49661587dcde3d57a241a626b8df75\` (master at collection), the Mac Pro downloaded only three Markdown files plus the license into a new private working directory: \`/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_pilot_20261011/\`. The exact text and private manifest/lock remain out of Git and out of the N64 engineering reference repository. This acquisition did not touch Nintendo Power helpers or live model processes.

| Source | SHA-256 prefix | UTF-8 bytes | Tokens with existing 8192 BPE | Split |
| --- | --- | ---: | ---: | --- |
| Tile_Data.md | dcf22da84fd6498 | 4,111 | 1,833 | train |
| Palettes.md | 715479bd970dab1b | 6,725 | 2,430 | train |
| OAM.md | 3c43350be4c7044b | 6,464 | 2,369 | train |
| **Total** | | **17,300** | **6,632** | |

Tokenizer JSON SHA-256: \`1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66\`. Full source and count metadata are in \`2026-10-11_pandocs_pilot_tokenized.json\`. The raw snapshots and license were individually hashed on capture. Three source files correspond to three distinct source families and zero normalized exact duplicate whole-document examples. **This is not yet a general-purpose training mix** and no training was launched.

Caveats: the rights declaration was grounded in the public upstream CC0 license, but individual text may include modern commentary about era hardware. The provisional 2002-known-by classification needs editorial review before personality-era training. Related factual overlap with Game Boy evaluation questions is possible even without exact source-family collision; near-dedup and semantic evaluation contamination checks remain mandatory.

## Measured tokenizer sanity check

Held-out fixture: v1 prompts and short answers, 4,553 UTF-8 bytes and 784 words. Values are *diagnostic*, not controlled pretrained-model evaluation:

| Tokenizer | Actual vocab | Held-out tokens | Bytes/token | Tokens/word |
| --- | ---: | ---: | ---: | ---: |
| New BPE requested 2,048 | 2,048 | 1,822 | 2.4989 | 2.3240 |
| New BPE requested 4,096 | 2,770 | 1,640 | 2.7762 | 2.0918 |
| New BPE requested 8,192 | 2,770 | 1,640 | 2.7762 | 2.0918 |
| Existing BPE 8,192 | 8,192 | 1,510 | 3.0152 | 1.9260 |

The newly trained 4K/8K vocabularies topped out at 2,770 due to insufficient input diversity. The existing 8K tokenizer has the best compression in this sample but is NOT proved optimal; model head footprint and actual native decode should be co-evaluated on a much larger matched corpus. Never compare token-level perplexity across different tokenizers without normalizing to bytes.

## Mixture feasibility

A 10,000,000 unique-byte test target was used solely to exercise the planner. Real verified pilot capacity today is 17,300 unique bytes, all in the retro-explanatory group. E1-E4 are each correctly marked infeasible, with zero verified capacity assigned to educational, simple narrative and short dialogue categories. **No model training is approved** by the feasibility report.

## Verification

Unit tests:
\`\`\`sh
python3 -B -m unittest discover -s training_material -p 'test_retro_data_round3.py' -v
python3 -B -m unittest discover -s training_material -p 'test_corpus_program.py' -v
python3 -B -m unittest discover -s training_material -p 'test_audit_corpus_quality.py' -v
python3 -B training_material/build_retro_eval_v2.py
python3 -B training_material/check_retro_eval.py
./scripts/check_upstream_main_only.sh
\`\`\`
The tokenizer-specific runner needs \`/opt/anaconda3/bin/python3\` on the Mac Pro; system Python 3.14 lacks \`tokenizers\`. No packages were installed and no production tokenizer assets were overwritten.

## Next eight aggressive increments

1. Source claim-level adjudication: verify original 19 revisions and the 60 factual anchors using primary sources wherever possible, with version-specific confidence/citations and independent adjudication signoff.
2. Evaluation upgrade to 150 **independent** facts, not paraphrases, covering vintage OS, PC gaming, N64/PS1/Saturn, general knowledge and controlled out-of-era traps; preserve existing frozen fixtures.
3. Add semantic near-duplicate and topic-family contamination detection across *all* training and eval material; report false positives separately from confirmed leakage.
4. Improve text extraction for CC0/open-licensed docs with Markdown boilerplate stripping, content-bound line citations, exact tokenizer counts, and deliberate minimum document diversity.
5. Curate an approved, era-authentic conversational source pool instead of repeating 19 synthetic facts. Separate rights of archived magazines/Usenet/GeoCities from mere accessibility.
6. Conduct 2K/4K/8K BPE sweep using at least several MiB of unique approved text, frozen tokenizer inputs and independent cross-domain test bytes; profile model-head costs on N64 geometry.
7. Integrate family manifests, quality gates and token-weighted mixture scheduling with existing training loaders behind a feature gate; keep old default path intact, dry-run first.
8. Launch bounded matched-budget 8.8M and 20M training pilots *only after approval of resource use, rights and validation gates*, followed by quality, PII risk and real-N64 throughput analysis.

Retain the private corpus texts locally. Never commit scraped magazine content, user data, private artifacts, tokenizer replacements or training checkpoint writes as a side effect of corpus planning.
