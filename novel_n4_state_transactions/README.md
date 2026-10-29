# N4 decoder transaction differential fixture

**HOST / ANALYTIC, synthetic, UNCLEAN.** See `ABI.md` for the frozen numerical,
state, eviction and transaction contract. `report.md` records decisions and limits.
Canonical source is imported read-only; all output belongs in this directory.
Requires an existing CPU PyTorch + NumPy environment. From the Tensor64 Paperclip
workspace, the environment used for the recorded run is `.sco140-venv/bin/python`.

```sh
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/run_fixtures.py
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/run_fixtures.py --profiles arch_width --output novel_n4_state_transactions/arch-width-results.json
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/reset_checks.py
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/canonical_state_checks.py
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/memory_analysis.py
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/verify_delivery.py
```

Minimal negative controls (each reports a detected mismatch, rather than passing
the broken implementation):

```sh
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/reproduce.py --fault metadata_only_rollback_M2_zero_accept
```

Other `--fault` choices: `early_forget`, `engram_forget`, `rope_rebase`,
`group_alias`, `cropped_prefix_is_different_semantics`. Each has a saved
`repro-<fault>.json` receipt. The first four are broken-state mutations; cropping
is a deliberately different finite-context model, never a reference oracle.

`results.json` and `arch-width-results.json` contain every case's target/draft
state digests, candidate-position digests, next serial output digests and copy
accounting. `reset-results.json` covers all-width resets and canonical checks
after commit. `canonical-state-results.json` compares independently captured
canonical K/V, early carry, final hidden and logits before eviction.
`memory-analysis.json` separates measured HOST payload from representation
hypotheses. `verification.json` is the read-only integrity/count receipt.

Residuals: synthetic weights/IDs; reduced Engram table dimensions; no quality or
trained-model evidence; FP32 row reference kernels rather than packed Q6/INT8
runtime; no DMA/cache coherence, whole-model fit, N64 timing or clean-data claim.
