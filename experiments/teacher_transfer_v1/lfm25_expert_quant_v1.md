# Exact-Base teacher quant selection: professional published releases only

Owner correction, 2026-10-29 17:54 PDT: **Use professional quants instead of custom.**

The current pilot audits expert calibration coverage and compares whole published teacher checkpoints. It does not synthesize weights, create calibration quants, requantize, or apply tensor/expert dtype overrides. A publisher-provided mixed layout may be inspected but not modified. Publication alone is not proof of professional numerical quality; exact-source lineage and measured qualification still matter.

Existing issue and owner: SCO-265 / Source Worker A. GPU inference requires fresh WRX admission and the canonical atomic lease. No extra scheduler or new GPU owner is added. BF16 exact-Base reference format conversion remains a reference, not a quant candidate. The separate 16K adaptation task is not cancelled; custom quantization of its outputs is not authorized by this pilot.

## CPU-only entrypoints

`lfm25_expert_quant_v1.py extract`: read GGUF headers and imatrix per-expert counts/statistics. No inference or GPU operations. `--verify-model-hashes` additionally streams full model bytes to SHA-256.

`lfm25_expert_quant_v1.py select-published`: bind an exact Base inventory to immutable publisher revision/artifact SHA and report coverage caveats, observed tensor dtypes, missing published precision levels and unmeasured metrics.

`lfm25_expert_quant_v1.py compare-runs`: consume admitted measured GPU run receipts only; enforce matching source, backend, input, tokenizer/projection, temperature, valid-mask and timing contracts. Report KL, common-valid soft-label positions/sec and observed memory. Custom artifacts are rejected. Point-estimate dominance is not automatic promotion or evidence of student benefit.

Current Mac artifacts: `/Volumes/NVM/Paperclip/ops/expert-quant-v1/inventory_8b.json`, `candidate_provenance.json`, `published_selection_v1.json`, and `OWNER_POLICY.json`.

The pinned published 8B Base Q4 artifact is imatrix-assisted with a documented hole: block 9 expert 21 is unobserved in gate/up/down. All 66 expert-stack statistic entries exist (2,112 tensor/expert slots), but those three slots are unknown. Do not interpret zero observations as low sensitivity. Public Q5/Q6 exact-Base candidates have not yet been qualified in this inventory; do not manufacture missing levels or silently substitute post-trained LFM2.5.

## Measurement plan

Reuse the SCO-265 same-backend full-logp comparator and flushed projected-cache writer. Native teacher KL and projected-student KL are separate metrics. A fixed-BF16-routing expert subgroup is associative, not a causal precision ablation. Document peak-memory measurement type and validity denominator; target drops must not inflate the throughput win. Eventual student comparisons require identical initialization/data/order/token budget, tokenizer and objective, plus matched seeds and source-disjoint evaluation. GPU runs remain pending admission.

## Superseded local build

The earlier ChatGPT CPU-only custom coverage-guard build was cancelled at 2026-10-30T00:55:04Z. It is ineligible for scoring or promotion. Its partial output/logs and OWNER_CANCELLED_CUSTOM_QUANT.json remain on WRX for audit; build entrypoints fail immediately. Historical code/recipes live as inert references in `/Volumes/NVM/Paperclip/ops/expert-quant-v1/retired_custom_owner_correction_20261030T0055Z/`.

Tests: `python3 -m unittest discover -s experiments/teacher_transfer_v1/tests -p test_lfm25_expert_quant_v1.py -v` (11 model-free contract tests). No teacher performance or student-quality result is claimed by these tests.
