---
slice: OPR.99.0.1.2
candidate_sha: b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98
artifact_type: guard
verdict: PASS
money_evidence: No spend; local Mac CPU-only row extraction and serialization.
self_check: Inspected manifest and row-hashes receipt; all 16,382 exact
  embedding and head rows compare bit-identically to their pinned source rows,
  special rows are separately initialized, and the output SHA matches the
  manifest. This proof covers builder integrity only, not teacher quality or the
  canceled Dory proxy.
---

## Stage 2 builder integrity

`HOST` Mac CPU-only builder created a standalone BF16 safetensors shard for the Lightning-derived 16K tokenizer. Tokenizer SHA-256: `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`.

Private manifest: `/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage2_v1/global_mass_16k_v1/manifest.json`. Output: `lightning-16k-vocab-swap.safetensors`, 176,161,040 bytes, SHA-256 `4ff728d9afb7844247b720cbc756981dc25d6fd3cfe0904a8473f09fe80fdee9`. Exact row count: 16,382 per tensor; unmatched special IDs: 0 and 1, initialized from per-table FP32 exact-row means rounded to BF16 nearest-even. Row-hash sidecar has 32,768 rows, SHA-256 `394ed3871453a020632f1dcce8e147ca7c3ac96c1c8882c5443a6324fdb55253`.

This verifies serialized row integrity. No Dory run, GPU adaptation, training, or teacher-quality claim is included. Dataset comparisons remain `UNCLEAN / owner-accepted residual risk`.
