# Pre-outcome synthetic LFM2-MoE miniature full-model suffix/shape experiment

Date: 2026-11-02, CPU only, no teacher model weights or source text. Use pinned installed Transformers model class and standard BF16 CPU PyTorch. No GPU, no inference model slot, no C1/student training. Random weights and token IDs.

**Hypothesis:** The complete 24-block LFM2-MoE topology may show token-length-dependent BF16 numerical differences absent in an isolated causal SDPA primitive because expert dispatch, causal conv and attention masking depend on batch shape. This test can identify candidate modules to investigate, not validate real Q8 or HF teacher output.

- Preserve actual 24-layer **layer_types pattern** (6 full attention, 18 short causal convolution) from source-pinned LFM2.5 config; scale hidden dimensions to 128 and vocabulary to 1024, heads 8, KV heads 2, MoE 8 experts, top 4, 2 dense layers, conv kernel 3. This tests the architecture, not checkpoint fidelity.
- For deterministic random seeds 37/38/39, original full sequence length 48, scoring position index 20, same exact 21-token prefix. Re-evaluate full vs exact prefix and full vs *same-length changed token content after index20*, under `eager` and `sdpa`; no caching. Record probability L1 and maximum logp difference, and per-layer hidden-state maximum target difference for 24 layers.
- Within each backend rerun identical full input, require exactly equal probabilities as repeatability control. Change the *scored input token* as a positive control, require a measurable change. CPU physical available RAM must remain >=64 GiB; all source data synthetic. Check actual model implementation and package versions, no network access and no use of local cached checkpoints.
- Report an observed same-suffix-content effect or shape difference without interpreting approximate numerical differences as causal data leakage or a proof of model-level correctness. Track attention vs convolution and expert routing spans, separate from earlier real two-case BF16 CPU findings.
- Create-only receipts, source SHA, stdout small, retain through November 30, 2026. No production change or student promotion.
