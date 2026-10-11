# Retro SLM corpus program — implementation checkpoint

Date: 2026-10-11
Branch: main
Scope: Read-only acquisition inventory, source admission schema, seed factual triage, and a frozen 60-question starter evaluation set. No model training, downloads, GPU use, source publication, or existing artifact mutation.

## What exists now

| File | Purpose | Safety properties |
| --- | --- | --- |
| training_material/corpus_manifest.py | JSONL source metadata validation, source-family deterministic split, admission filtering and immutable SHA-256 lock | Rejects ambiguous rights/uses, malformed hashes/dates, cross-family duplicate artifact SHA, PII-review sources, and takedowns |
| training_material/inventory_local_sources.py | Bounded metadata-only inventory with safe symlink handling | Never opens source bytes; reports counts/categories without private filenames |
| docs/research_notes/2026-10-11_retro_source_inventory.json | Dated Mac Pro inspection snapshot | Not a rights verdict or unique-token estimate |
| training_material/seed_factual_review_2026-10-11.json | Individual triage of all 19 existing seed answers | All barred from training pending factual certification |
| training_material/retro_eval_60_v1.jsonl | Versioned short-answer factual questions with source URLs and locators | Evaluation only; not pretraining or SFT material |
| training_material/retro_eval_60_v1.lock.json | SHA-256 lock of fixture bytes | Any fixture edits invalidate lock |
| training_material/check_retro_eval.py | Evaluation integrity/contamination gate | Optionally blocks overlapping source families in training source manifest |
| training_material/test_corpus_program.py | Deterministic unit tests | Metadata-only, CPU-only, no external services |

The 60 questions deliberately emphasize *source-verifiable facts* first. Distribution: 12 Game Boy hardware, 12 NES hardware, 14 IRC/dial-up, 10 solar-system knowledge, 8 game/version facts, 4 PC hardware facts. The fixture is NOT a complete balanced personality, creativity, multi-turn, SFT, or general-intelligence benchmark; expand those separately.

### Verified local availability, not licensed token coverage

Inventory used metadata-only directory walking to depth 7, max 20,000 entries per root, no symlink following:

| Root label | Files | Total indexed bytes | Notes |
| --- | ---: | ---: | --- |
| n64_reference | 18,449 | 5,419,808,037 | Technical corpus, mixed artifact types and rights |
| private_acquisitions | 354 | 8,397,945 | Early Nintendo Power acquisition workspace; symlinks skipped |
| repo_sources | 4 | 18,137 | Source helper code/documentation |

The technical corpus includes archives, duplicated snapshots, code, PDF, images, and other binary items; these numbers are NOT extracted language text or unique tokens. Existing user-owned untracked Nintendo Power acquisition scripts were preserved in place and excluded from Git staging.

### Seed review, not yet corrected training data

Of 19 original Q&A seeds, 8 are flagged correction_required, 8 review_required, 2 partially_verified, and 1 period_qualified. The original generator remains unchanged.

High-priority factual defects:
- N64 Ocarina of Time: Iron Boots must be changed through the equipment menu, not C-buttons; 3DS controls differ.
- Doom 1993: IDSPISPOPD, not IDCLIP for the original game's clipping cheat.
- PATA/IDE: color-coded blue/black/gray cable conventions primarily identify 80-conductor cables, not all 40-conductor ribbons.
- V.90: 56,000 is a maximum downstream bit rate, not 56,000 baud; maximum specified upstream is 33,600 bit/s.
- Super Mario 64: the roof cannon unlocks with 120 stars; Bowser can be beaten with fewer than 120.
- Windows 2000 stability and Windows 98 BSOD advice: remove absolute claims and unsupported fixes.

Registry URLs establish first-pass reference leads; only specifically annotated claims were corroborated. Remaining claims need evidence-level review before correction or training.

### Source review and evaluation limitations

The fixture uses short original questions and concise answers with URLs/section locators to sources including Pan Docs, NESdev, RFC 1459, NASA, ITU V.90, and version-specific gaming references. It does not republish source passages. This first pass checked cited reference material and obvious contradictions but did not conduct two-person blinded factual adjudication, URL snapshotting, comprehensive license verification, or automated source-excerpt alignment.

**Important:** Treat \`review_status=first_pass_source_checked\` as a triage state, not gold-certified. Do NOT use benchmark answers for instruction tuning or retrieval training. Before using for a final performance claim, separately review every answer and record source-version hashes and review decisions. Historical features vs modern-source dates must be distinguished.

## Operational commands

\`\`\`bash
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh

# Fail closed when rights/manifest fields are malformed:
python3 -B training_material/corpus_manifest.py /path/to/verified-sources.jsonl --use pretrain
# Only once, for a verified new manifest; will not overwrite:
python3 -B training_material/corpus_manifest.py /path/to/verified-sources.jsonl --write-lock /path/to/manifest.lock.json
python3 -B training_material/corpus_manifest.py /path/to/verified-sources.jsonl --check-lock /path/to/manifest.lock.json

# Immutable test fixture plus optional family-overlap check:
python3 -B training_material/check_retro_eval.py
python3 -B training_material/check_retro_eval.py --training-manifest /path/to/verified-sources.jsonl

# Tests:
python3 -B -m unittest discover -s training_material -p 'test_corpus_program.py' -v
python3 -B -m unittest discover -s training_material -p 'test_audit_corpus_quality.py' -v
\`\`\`

Source manifest JSONL v1 requires: \`schema_version=t64-source-v1\`, source_id, source_family, source_url, revision, exact artifact_sha256, captured_at, publication_date (nullable), license_expression, license_url, rights_status, permitted_uses, pii_status, temporal_class, known_by_date (nullable), visibility, and takedown. See \`corpus_manifest.py\` for enums. Mark uncertain rights \`review_required\`, empty permitted_uses, and hold the source out of training. Never synthesize an artifact SHA or assert approved rights based on a directory or dataset-card license alone.

Family split is deterministic SHA-256 over family key, targeting 80/10/10 percent over *many* independent families. Small family sets will not produce balanced splits. Each source is held in one split across revisions. Equivalent bytes in multiple families are rejected; near-duplicate semantics still require later checks.

## What should happen in the next turn

1. Correct and independently verify the 19 seed answers using version-specific primary documentation or reliable contemporary evidence; export a separate corrected source-backed dataset, never overwrite the original.
2. Add ingestion adapters for one truly approved source at a time, including offline material hashing and immutable lock verification; quantify clean *unique* tokens by family, not file bytes.
3. Expand factual evaluation to 150+ reviewed cases, plus 30 short multi-turn conversations and 30 abstention/temporal traps, preserving new frozen version IDs.
4. Build tokenizer-comparison harness (2,048 / 4,096 / 8,192) on exactly matched approved local character content, reporting bytes/token, words/token, and full hardware memory estimates. Do not replace current tokenizer assets.
5. Materialize four dry-run mixture manifests E1–E4 with inclusion/exclusion proofs, weighted by *available unique tokens*, and verify no rights/PII/source-family leakage before authorizing GPU compute.

Then measure quality/cost across 8.8M, 20M and 48M parameter candidates only after data provenance gates and resource approval. Keep all active acquisition and training jobs undisturbed.
