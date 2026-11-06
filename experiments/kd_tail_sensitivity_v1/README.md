# kd_tail_sensitivity_v1 (T-73)

CPU-only experiment quantifying what the historical LFM2.5 top32+tail KD cache does and
does not determine: per-chunk cache statistics (HOST), synthetic same-top32/different-tail
student distributions (ANALYTIC), and an independent reference comparison of the pinned
bucket loss and its gradient. No training, no model scoring, no KD-quality claims.

## Files
- `kd_tail_ref.py` — independent float64 numpy reference for the pinned
  `experiments/t64_quality/kd_loss_v1.py::kd_term` objective (different algorithm:
  explicit softmax + log(tau) vs torch complement logsumexp), analytic gradient
  (verified against central finite differences), and true-CE helpers.
- `cache_sample_stats.py` — read-only HOST pass over the four pinned attempt02 chunks:
  re-hashes every npz/meta against the manifest pins, per-chunk top32-mass / tail-mass /
  33-way bucket-entropy quantiles over all rows, closure check `sum(vals)+tail vs 1`,
  and a bounded deterministic sample (seed 20261106, 2,500 rows/chunk, 10,000 stored rows
  with coordinates) written to the private dir.
- `sensitivity_experiments.py` — deterministic ANALYTIC synthetic cases: same cached mass
  with different within-tail student allocations, fixed student with different teacher tail
  completions, limiting cases (t=0, large tail, concentrated missing token), reference vs
  pinned torch comparison.
- `test_kd_tail_sensitivity.py` — the single acceptance test module.
- `report.md` — brief report (HOST / ANALYTIC / unmeasured sections, UNCLEAN residuals).

## Acceptance (single CPU command, from the repo root)
```
/opt/homebrew/bin/python3.11 -m unittest experiments.kd_tail_sensitivity_v1.test_kd_tail_sensitivity -v
```

## Outputs (private, not in repo)
`/Volumes/NVM/Tensor64-Private/working/kd_tail_sensitivity_v1/T-73/`
- `cache_stats_T-73.json`, `sampled_rows_T-73.json` (HOST)
- `sensitivity_results_T-73.json` (ANALYTIC)
- `RECEIPT_T-73.json` (pins, counts, tolerances, residuals)

All results are labelled UNCLEAN; see `report.md` residuals. `mass` is provenance, never
an objective weight. The lockbox was never read.
