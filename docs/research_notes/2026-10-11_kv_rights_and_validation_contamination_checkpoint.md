# Tensor64 / Ultra: Increment 2, rights lineage and TinyStories validation contamination

Date: 2026-10-11. Training coordinator continuation from `d8e4c37`. Main-only; all tests CPU/read-only. No GPU/MPS model training launched. No existing checkpoints, corpus binaries, tokenizer files, inference servers, physical N64 or production tape modified.

## Significant result: verified exact train/validation collision

The existing `data_nr` TinyStories train and validation uint16 files share a **contiguous 9,311-token exact sequence**, including **51 EOS markers**. This is not a short repeated phrase. It is compatible with repeated story text crossing 51 document boundaries in source order, but **does not identify the underlying cause**, original HF record IDs, or the fraction of the entire TinyStories validation corpus contaminated.

Read-only sampled verification:
- Input: `docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json`, with SHA-256 checked *before* each scan of the six pinned training/validation files.
- Tool: `experiments/t64_quality/audit_matched_kv_token_splits.py`, read-only `mmap`, checks 24 evenly spaced 64-token windows per source.
- Output: `docs/research_notes/2026-10-11_matched_kv_split_window_audit_v2.json` (create-only).
- FineWeb-Edu: 0 sampled exact matches / 24. Alpaca-cleaned instruct: 0/24. **These nonmatches do NOT prove independence.**
- TinyStories: 1 sampled match / 24. Maximal identical extension starts at train offset **39,997,873 tokens** and validation offset **65,448 tokens**; length **9,311 tokens**, **51 EOS markers**; extension did not hit the 100k-token safety bound.
- Tool now returns exit code 3 after writing the create-only report when sampled train/val collisions exist. No private story text, PII or copyright text is emitted into repo artifacts.

### Interpretation and policy

The original TinyStories validation NLLs from the 50,000-step baselines cannot be characterized as independent-generalization measurements without qualification. The **training checkpoints are not invalidated** and must remain immutable. The contaminated existing `val_tinystories.bin` must remain frozen for historical traceability and comparisons; new independent validation needs a **separate, versioned dataset and source-ID ledger**. The A1/A2 10k run is blocked until rights and evaluation integrity are addressed.

The repo's historical `tokenizer_data.py` defines source splits:
- FineWeb-Edu tokenizer samples initial source records; train begins after 60k source rows; validation after 50k.
- TinyStories train loads the Hugging Face train split skipping 30k; validation explicitly loads its validation split.
- Alpaca-cleaned instruct initially train first 45k / validation remaining records; `build_filtered_instruct.py` drops refusal-matching cases and may cycle retained train examples to target length.
These intended split rules do not substitute for checking actual binary content and original source revision/record IDs. **Do not claim HF official train and validation revisions were identical or that the builder mixed them** without source evidence. Validation generation may also be impacted by upstream content duplication, caching or unrecorded local processing.

## Verified upstream license evidence, not approval

The new `docs/research_notes/2026-10-11_matched_kv_source_rights_ledger_v1.json` maps all four training source families to *exact* queue SHA-256 and size pins:
1. FineWeb-Edu, `HuggingFaceFW/fineweb-edu`, `sample-10BT`: card metadata ODC-BY; card explicitly invokes Open Data Commons Attribution v1.0 **and Common Crawl Terms of Use**. Individual web author and source-URL rights, source revision, PII and attribution still pending. Primary card: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
2. TinyStories, `roneneldan/TinyStories`: card metadata CDLA-Sharing-1.0; unresolved exact source revision/permission and the now **confirmed binary-level validation overlap**. Primary card: https://huggingface.co/datasets/roneneldan/TinyStories
3. Alpaca-cleaned, `yahma/alpaca-cleaned`: **conflict** between repository metadata `cc-by-4.0` and dataset card body explicitly saying **CC BY-NC 4.0**; downstream use compatibility not yet decided. Card's automated sample PII report flags potentially identifying emails in approximately 0.1% of rows. Original synthetic-generation rights, source record revision, attribution and safety filtering still unverified. Primary card: https://huggingface.co/datasets/yahma/alpaca-cleaned
4. Frozen legacy retro synthetic persona `train_persona.bin`: copy-only from completed recurrent reference, **not** the unapproved Ultra SFT staging file. Historic generator has low distinct prompt content and a known N64 game-version factual error; independent content review pending.

`experiments/t64_quality/audit_matched_kv_source_rights.py` creates a **pending-only** manifest, binds it to a queue hash, validates exact binary pins and refuses trainability if any original acquisition revision, raw artifact hash/source row inventory, rights/license compatibility review, PII/takedown review, split-integrity review, attribution, named independent reviewer, timestamp, or owner admission is missing. It never authorizes a launch, even when fixture metadata claims all gates approved. Verify using:

```sh
PYTHONPATH=. /opt/anaconda3/bin/python3 -m experiments.t64_quality.audit_matched_kv_source_rights \
  --queue docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json \
  --ledger docs/research_notes/2026-10-11_matched_kv_source_rights_ledger_v1.json \
  --output /NEW_CREATE_ONLY_RIGHTS_AUDIT.json
```

Exit code 2 = rights blocked. See current checked-in audit `docs/research_notes/2026-10-11_matched_kv_rights_gate_v1.json`. This is a machine-readable research gate, not legal counsel's adjudication or a substitute for independently verifying claimed human decisions.

## Host and resource observation

Both Remote Desktop Commander hosts reachable. Mac Pro: no T64-CS training found; GLM 5.3 Flash and DeepSeek V4.1 Colibri model serving processes plus other agents remain active. WRX80: RTX 4090 observed approximately **10,420 MiB used / 13,723 MiB free**, 0% instantaneous GPU utilization, 26 C and 61 W; `llama-swap` and Qwen agent gateway services exist. Idle sampling is **not** a permission to interrupt live inference or assume durable GPU reservation. Production tape and N64 ownership not queried or changed.

## Evidence and next work

- No new GPU/MPS or fine-tuning runs launched. Original matched queue unchanged, original source data unchanged, initial 100 Ultra SFT cases still unapproved, 120/40 frozen eval locks untouched.
- Add source-family and original record IDs for `TinyStories`, with exact HF snapshot commit and per-record hashes. Determine whether the duplicated 51 stories are upstream shared records, repeated within raw files, or from a local pipeline/caching incident. Preserve original binaries; if warranted, construct **new** create-only source-disjoint validation files in an isolated directory and pin them with new IDs and hashes.
- Audit *all* training/validation splits for cross-family near duplicates and contamination rather than equating sampled nonmatches with proof. Make source disjointness and full rights review hard release criteria.
- For future training, retain 10k A1/A2 matched seed/mix/QAT settings and identical data stream, but switch both arms together to **verified independent heldouts**, preserving legacy scores as baseline-only contaminated references. If training data itself needs replacement, revise both arms' manifests, version bump, and recompute hashes rather than silently using the current queue.
- Independently review and resolve license/usage ambiguities for Alpaca; confirm raw acquisition revisions for all sources; provide clean approved alternative if permission cannot be established.
- Continue P0/P1/P2 SFT intake only after human approvals; E/F/G gamer/reviewer/hacker stay independent hypotheses. Protect safety meaning and source provenance.

## Next `Next` increment

Prioritize traceable TinyStories original-source split investigation, then implement full-corpus bounded dedup/record-boundary detection and source-manifest tooling. Keep all historical data/checkpoints immutable. If dataset revisions are not available, issue a reproducible explicit investigation blocker and prepare new-create-only validation materialization protocols without downloading/ingesting unapproved data. No full training until independent source-rights decisions, sample provenance and split correction have passed.
