# Ultra dataset acquisition: executed receipts, 2026-10-13

**Lane M: Model Quality / Data.** Mac Pro owns canonical `main`, acquisition and immutable source normalization. WRX80 E: owns the fast local raw/compiled cache. New *model training* is native Windows CUDA only, preserving unrelated training queues and the live hardware/tape/inference work.

## Completed, SHA-verified upstream acquisition

All files are stored privately under `/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/`. The create-only manifest `verified_source_inventory_v3.json` provides exact upstream URLs, immutable dataset revisions, LFS SHA-256 checksums, local checksums, bytes, family, and reported repository-level licenses.

| Source ID | Pinned upstream | Verified raw bytes | Repository-level license |
|---|---|---:|---|
| smoltalk_train0 | HuggingFaceTB/smol-smoltalk f73fe857 | 229,710,350 | Apache-2.0 |
| python_edu0 | HuggingFaceTB/smollm-corpus 3ba9d605 | 321,933,475 | ODC-BY |
| cosmopedia0 | HuggingFaceTB/smollm-corpus 3ba9d605 | 1,174,424,341 | ODC-BY |
| fineweb_dedup0 | HuggingFaceTB/smollm-corpus 3ba9d605 | 2,395,121,191 | ODC-BY |
| dclm_edu0 | HuggingFaceTB/dclm-edu dbad8ad7 | 2,905,491,151 | CC-BY-4.0 |
| wikipedia_en0 | wikimedia/wikipedia b04c8d1c | 420,296,449 | CC-BY-SA-3.0 / GFDL |
| finemath0 | HuggingFaceTB/finemath e92b25a6 | 507,607,173 | ODC-BY |
| ultrachat_sft0 | HuggingFaceH4/ultrachat_200k 8049631c | 243,999,189 | MIT |
| **Total** | | **8,198,583,319** | Private research; release rights not cleared |

**Critical finding:** the `python_edu0` file contains repository/blob metadata, **not program text**. It is quarantined, counted as raw acquired bytes only, and contributes **zero training documents/tokens**.

Two additional pinned GitHub archives are in `technical_reference_raw_v1/`: rust-lang/reference commit `5baa209fc1998b8425be2ea1e8a57b613fed52d2` (Apache-2.0; compressed archive SHA-256 `8a09d9b9feb58bd44da7138721a6addee607e9503417d167d2fa4d4a92606702`) and gbdev/pandocs commit `0191af06ac49661587dcde3d57a241a626b8df75` (CC0-1.0; archive SHA-256 `b92a3c8c6ad7557d75652cceb66b1f1e7a36a12cbc9f0b893976222afede8799`).

## Actual normalized data, not estimates

The SHA-pinned `normalize_quality_sources_v3.py` creates immutable JSONL, preserving the upstream revision, source license, original URL/source grouping, private-release status and chronology tags. It performs NFC normalization, quality filtering, global exact SHA dedup and conservative 64-bit SimHash screening **within each normalization batch**.

- `normalized_250k_v3/`: **865,057 accepted documents**, **4,472,509,235 normalized bytes** across SmolTalk (115,057), Cosmopedia (250,000), FineWeb-Dedup (250,000), and DCLM-Edu (250,000). Recorded 435 exact and 50 conservative near-duplicate exclusions; 1,407 structural/quality exclusions. Its reproducibility reference is the initial-five pinned raw receipt `verified_source_inventory_initial5_v3.json`.
- `normalized_reference_math_sft_v3/`: **367,879 accepted documents**, **2,088,742,979 normalized bytes** across Wikipedia (148,590), FineMath (150,000), and UltraChat (69,289). FineMath: 6,736 structural/quality exclusions, 40 conservative near-duplicate exclusions; Wikipedia: 7,698 structural/quality exclusions, 1 near duplicate.
- Together: **1,232,936 accepted source documents**, **6,561,252,214 normalized bytes**, **before combined cross-batch exact dedup**. This is **not** the final unique-token count.
- `normalized_open_technical_v1/`: 115 Rust and 69 Pan Docs documents, with archive SHA pins. Its `compiled_open_technical_v2/` measures **606,794 tokens** on frozen Ultra 8192 BPE.

## Measured, immutable v2 pilot and training cache

The original tokenizer JSON SHA-256 is `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`, exactly **8192 tokens**, with EOS ID 0. A *private metadata wrapper* supplies existing BOS/EOS/PAD mappings without retraining or changing vocabulary.

`compiled_pilot_10k_v2/` built from four 10,000-document source tranches:

- **48,513,272 actual tokens**, including general train **37,039,295**, general val **1,046,518**, dialogue train **10,121,401**, dialogue val **306,058**.
- Train 38,795 documents, validation 1,205 documents, and 32,573 deterministic source groups.
- `build_manifest.json` SHA-256 `dda2b8d7262e9a38e897ce669119a09aaa58469b4b411ffa29f090899d888f40`. All 12 constituent binary/mask/span files SHA verified on Windows E:.

`compiled_8source_smoke_1k_v2/`: seven usable sources, 1,000 docs each, **14,349,735 measured tokens**. This overlaps the pilot and is **not additive**. The token-preserving merge smoke `merged_v2_smoke_10k_plus_1k/` contains **46,255,701 measured non-dialogue tokens** after rejecting **3,000** overlapping exact documents. All output hashes verified.

Separate prior-agent, source-filtered existing SFT (do not duplicate or mix into pretraining) has **355,188 train docs / 351,162,998 train tokens** and **10,967 val docs / 10,868,134 val tokens**, in the original private T: path `T:\z-scratch\t64q1\data_existing_sft_8k_20261013_v1`. This corpus has been read-only copied and all six compiled files SHA verified at `E:\Tensor64\corpus-cache\compiled\sft_existing_filtered_20261013_v1`. The original workstream's external-test exact screening is its own receipt; neither SFT corpus is counted as new unique pretraining tokens.

## WRX80 E: fast cache

- `E:\Tensor64\corpus-cache\raw\`: all **seven usable pinned Hugging Face Parquet shards**, exactly **7,876,649,844 SHA-verified bytes**. E: copy manifest `verified_raw_cache_v3.json` maps the 7 files to their local paths and pins upstream revisions.
- `E:\Tensor64\corpus-cache\compiled\pilot_10k_v2\`: 48.5M compiled-token v2 pilot, **152,160,030 verified data bytes**.
- `E:\Tensor64\corpus-cache\compiled\sft_existing_filtered_20261013_v1\`: existing separately filtered 362M-token dialogue SFT. Read-only mirror.
- `E:\Tensor64\corpus-cache\compiled\open_technical_v2\`: 606,794 measured technical/retro tokens; both source archive SHAs verified.
- `E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\`: exact original 8K tokenizer with verified metadata.
- Secure file transfer is noninteractive OpenSSH/SCP from canonical Mac Pro; `sync_compiled_v2_to_wrx_e.py` validates every source and destination file SHA, refuses overwrite/corruption, and enforces a **40 GiB free-space floor on E:**. E: cached artifacts never replace the Mac master.

## Training-data and evaluation admission

- The v2 builder and sampler enforce document-bounded windows, preserve assistant-only loss masks for structured dialogue, provide per-document span SHA and offsets, and deterministically separate train and val at **source-group** granularity. The opt-in `--v2-corpus-root` trainer path is explicitly Windows CUDA only; the legacy trainer path is unchanged.
- The new pretrain merge `merge_document_corpora_v2.py` only accepts non-dialogue families and checks identical split salt, immutable source receipts and frozen tokenizer, with exact cross-input document dedup. It does **not** certify semantic or near-duplicate independence.
- The new v2 trainer refuses uncaught SFT from external sources unless separately screened and marked. Use the existing dedicated filtered SmolTalk assistant-SFT coordinator for genuine SFT.
- Locked 120-case style fixture SHA `e655e9593c5ff214bbed18aa1e592f322dd6a796a7ebace0548f0a45e952c47b` and locked 40-case embodiment fixture SHA `9143dc08402d94f89e89061d400ab4322039f9d35375cc3de5d3d7e2ec73ef9b` have not entered source manifests, corpus builders, or tokenizer training.
- Quality screening is **heuristic**: near duplicates across independently processed source batches, train/val semantic overlaps, and provider-level rights are **not yet certified eliminated**. This is a research-only corpus, not publicly releasable data.

## Current compiler state and next admission gates

`compiled_diverse_250k_v2/` and `compiled_reference_math_sft_v2/` are the two much larger corpus-builder destinations. **Do not count their tokens as complete until their final `build_manifest.json` exists and all SHA-256 checks pass.** They are CPU preprocessing on the Mac Pro, not neural-network training.

After both complete: (1) independently validate raw/source hashes, masks, source-group splits and binary span coverage; (2) merge the non-dialogue general, reasoning, technical and retro families using pinned receipts and exact global document SHA dedup; (3) transfer and SHA-verify the merged compiled pretraining dataset onto E: without breaking its free-space floor; (4) measure final real frozen-8K unique token counts by family and validation split; (5) construct **matched old-vs-new corpus** Windows-CUDA runs with identical architecture, token budget, frozen 8K vocabulary, QAT schedule, evaluation prompts, and **full 128-token continuations** across facts, instruction adherence, dialogue, reasoning, programming and persona. Persona tuning remains deferred until general assistant quality improves.

No new model training was launched during this acquisition task. Preserve existing v5 staging, the separate filtered-SFT/v8 coordinator, paused v6/v7 policies, hardware, inference and tape. The September 2002 role perspective is **not** a modern-knowledge cutoff.
