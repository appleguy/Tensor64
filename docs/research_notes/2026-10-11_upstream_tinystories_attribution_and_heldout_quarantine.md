# Tensor64 / Ultra: verified upstream TinyStories collision and quarantined heldout preparation

October 11, 2026. Repository main only. Continuation from `4956365`. **No new model training was launched** and the existing Mac Pro, WRX80, N64, LTO-9, inference services, checkpoints and original tokenized data are untouched.

## 1. Primary result: upstream TinyStories train/validation duplicate records identified

The existing Tensor64 TinyStories train/validation `uint16` files have **50 identical whole EOS-delimited documents / 9,309 tokens**. These had already been found in the prior full-corpus document overlap audit.

This increment traced all 50 directly to the published Hugging Face TinyStories dataset viewer:
- Official repository: https://huggingface.co/datasets/roneneldan/TinyStories
- Published current HEAD observed before and after both source requests: `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`
- **Published validation row IDs 289–338**, 50 consecutive records.
- **Published train row IDs 199161–199210**, 50 consecutive records.
- Every corresponding pair has exactly the same original public story text; after encoding each source record using Tensor64's exact production 8,192 BPE tokenizer, all 50 token sequences reproduce the existing pinned Tensor64 **validation and train** binary spans byte for byte.
- Source text is not checked into Git or emitted to the provenance report. Only source row IDs, local document indices, offsets, token lengths and SHA-256 digests are retained.
- Current published repository revision reproducing both token binaries is strong evidence the duplicate region also exists upstream. **The revision actually used in the original Tensor64 acquisition was not recorded. This research does not retroactively assert it was the currently published revision.** No evidence supports a claim that the original HF files were clean and Tensor64 independently inserted the 50 documents.

Reproducible, hash-bound report: `docs/research_notes/2026-10-11_tinystories_upstream_row_attribution_50_v1.json`. Script: `experiments/t64_quality/trace_tinystories_upstream.py`. The script checks source revision stability, exact record indices, exact token sequence alignment, queue corpus SHA pins, EOS and fixed 9,309-token total. All network/source text data stay in volatile memory; tests use synthetic fictional strings.

Research caveat: the published viewer is a snapshot and source metadata can change. Historical acquisition IDs/revision and source-content license signoff remain unresolved.

## 2. Versioned isolation for prospective validation

Created ONLY NEW private files under:

`/Volumes/NVM/Tensor64-Private/working/t64q1/validation_candidates_20261011_v1/`

Original `data_nr/train_*.bin`, `val_*.bin`, tokenizer, existing checkpoints and evaluation JSON remain immutable. The candidate files have deliberately different names from the trainer's `val_*.bin` defaults, to prevent accidental substitution.

- TinyStories: filtered 50 exact whole-document duplicates; **950 EOS documents**, 194,121 tokens, 388,242 bytes. SHA-256 `3c4a66d07cb1e6d22d6c974ef733a2ba54196043edb6186552e0d4ac013e19ff`.
- Alpaca-cleaned instruct: filtered 1 exact whole-document duplicate; **6,512 checked EOS documents**, 1,272,455 tokens, 2,544,910 bytes. SHA-256 `36097136583eedcd79f12b0a89312993f4ef436cc5a65fc913c9e118cb7295b7`.
- Independent recomputation with `audit_eos_document_overlap.py` finds **zero whole EOS-document overlaps** in either candidate against the pinned train corpus.
- Follow-up sample check of 512 × 64-token windows **per candidate** finds TinyStories **0 matches in that sample** but instruct **1 partial match extended to 284 exact tokens** (candidate validation token 154,279; train token 2,856,140). Thus even the exact-whole-document-filtered instruction candidate has an **observed residual contamination**.
- **Neither candidate can be used as an independently verified heldout.** Zero sampled TinyStories matches does not prove whole-corpus near-duplicate, partial excerpt or source provenance independence. The instruction candidate demonstrably fails even sampled partial overlap.

Private create-only `candidate_manifest.json` contains hashes/exclusion IDs and explicitly `training_use_authorized=false`, `independent_validation_approved=false`, `source_rights_approved=false`. Public metadata-only comparison: `docs/research_notes/2026-10-11_quarantined_validation_followup_audit_v1.json`.

Generator with pin/symlink/document-count/exclusion checks: `experiments/t64_quality/prepare_quarantined_validation.py`. It fails if output exists, never mutates an existing source, and cannot be confused with approved evaluation preparation.

## 3. Source-rights review, evidence not admission

The current dataset pages still show unresolved training-use gates:

- TinyStories: repo metadata lists CDLA-Sharing-1.0; the authors' published dataset card describes GPT-3.5/GPT-4-generated stories. Upstream exact train/validation duplication is established at current published revision. https://huggingface.co/datasets/roneneldan/TinyStories
- Alpaca-cleaned: current README YAML front matter says **`license: cc-by-4.0`**, while the README's **Licensing Information** explicitly says **CC BY-NC 4.0**. A May 13, 2023 proposed change to front matter also specifies `cc-by-nc-4.0`: https://huggingface.co/datasets/yahma/alpaca-cleaned/discussions/1/files . The published PR does not demonstrate owner authorization, provenance of individual generated examples, compatibility of training use or retroactive chain-of-title. Treat this as **unresolved and at least potentially noncommercial** until an independent human rights review determines actual permitted uses.
- FineWeb-Edu: repo card metadata ODC-BY, subject to Common Crawl terms and original website rights. The local split scan found zero exact whole-document matches among 1,000 checked validation docs, not evidence of fully independent provenance.
- Legacy synthetic retro persona: no text migrated to the unapproved newer Ultra SFT. The existing frozen binary is different in historical cross-host runs; the v2 deterministic sampler fixes newly generated variants only, not old training snapshots.

Sources for official current public cards:
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
https://huggingface.co/datasets/roneneldan/TinyStories
https://huggingface.co/datasets/yahma/alpaca-cleaned

The previously committed source-rights gate `docs/research_notes/2026-10-11_matched_kv_rights_gate_v1.json` remains `launch_authorized=false`. **Do not bypass this gate**. Original acquisition revision and per-record provenance are still unknown; legal source-use signoff and PII review still missing.

## 4. Matched KV pilots

The earlier Mac A1 vs A2 10k training queue remains prepared, never launched. All tokenizer and training corpus hashes are pinned. The source generator `train_t64cs.py` only calls the legacy random retro-persona generator if the run directory lacks a preexisting `train_persona.bin`; a future admitted launcher must prepopulate the exact frozen persona bytes, verify SHA-256, use separate output directories, and prevent overwrite/regeneration.

No promotion of the private quarantined validation files to active trainer inputs. Both arms must use an **identical, truly source-disjoint validation dataset with explicit source/right approvals** before beginning the controlled experiment.

## 5. Next eight bounded increments

1. Fully determine why the **50 identical upstream train and validation stories** were included in both published partitions (authors' data engineering pipeline or upstream HF snapshot), using verifiable source history and identifiers. Avoid speculating about the original local acquisition revision.
2. Confirm the **remaining instruction 284-token partial overlap** at document level and investigate more partial/near duplicates, not just exact whole-document equality.
3. Build a versioned **new and independently sourced validation set** under a new private directory only when records have pinned raw source revisions, IDs, authorship/license provenance and train disjointness. Merely pruning known duplicates is insufficient.
4. Resolve Alpaca-cleaned licensing metadata/card disagreement with independent rights review, source-generation restrictions and attribution requirements; remove or replace it for future training if incompatible.
5. Check FineWeb-Edu train/val for partial and near duplicates with bounded, reproducible, hash-only procedures before claiming independence.
6. Generate new traceable source-ID manifests for all future training shards and ensure dataset record-level hashes and revision are frozen before tokenization; use opt-in deterministic retro generator only with factual and licensing approval.
7. After rights, validation and compute-resource admission, run shared vs unshared KV Mac Pro canaries and matched 10k pilots using identical training bytes. Do not replace the historical baseline or start a run because the GPU is merely idle.
8. Preserve Ultra's physical N64/she-her identity, 256-token resident KV, 64 MiB ROM budget, and E/F/G gamer/reviewer/hacker as **unselected persona hypotheses**. Existing 100 Ultra SFT rows remain unapproved; historical 120/40 evaluations are locked.

Continuation: the next one-word **Next** should tackle item 2 (exact surviving instruction partial-match provenance) followed by item 3 (new versioned validation sourcing), avoiding any model training until the rights and evaluation gates pass.
