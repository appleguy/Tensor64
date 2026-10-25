# Tensor64 paired CE/KD analysis and power simulation: RESULT

**Date:** 2026-10-24. **Status:** code complete, CPU verification passes; full teacher-transfer suite blocked by existing missing dependencies. Synthetic sensitivity ONLY, zero real KD or N64 data.

## Decision

- **Pilot: 3 paired training seeds** for effect/variance estimation, **no significance verdict** (exact one-sided p >= 0.125). Confirm with predeclared **5 -> 8 paired seeds** and alpha spending 0.03125 / 0.01875; if five passes, stop. With multiple equal-step confirmatory KD candidates, five seeds cannot attain adjusted p thresholds, so use one primary contrast.
- **Minimum practically meaningful gain:** tentative 0.010 BPB improvement (v3 §10, must be frozen using pre-outcome utility/CE seed evidence). Statistical PASS requires BOTH a lower crossed-bootstrap one-sided bound >0.010 and exact sign-flip p <= alpha at that look, before behavior and physical N64 gates.
- **Seed recommendation:** eight for the confirmation budget, not because eight guarantees power; gain 0.015 is weakly powered. Under the high-seed-variance sensitivity, more seeds, not more documents, is the likely lever. Estimate >=25 seeds for ~80% power at a true 0.020 gain with a 0.010 threshold from a rough single-look Gaussian bound under sigma_seed=0.020 (not a simulation result).

## Power simulation (cumulative probability of meaningful-gain declaration)

**Working sensitivity:** sigma_seed=0.008 BPB; shared-document SD=0.075 BPB; seed-by-document SD=0.075 BPB. All are assumptions, NOT measured CE/KD effects. 3,000 Monte Carlo trials per cell, 400 resamples per trial. Rounded probabilities.

| True gain BPB | Held-out docs | 3 seeds | 5 seeds | 8 seeds |
|---:|---:|---:|---:|---:|
| 0.002 | 1,024 | 0.0% | 0.0% | 0.0% |
| 0.002 | 2,500 | 0.0% | 0.0% | 0.0% |
| 0.005 | 1,024 | 0.0% | 0.2% | 0.2% |
| 0.005 | 2,500 | 0.0% | 0.0% | 0.1% |
| 0.010 | 1,024 | 0.0% | 4.0% | 5.1% |
| 0.010 | 2,500 | 0.0% | 2.9% | 4.1% |
| 0.015 | 1,024 | 0.0% | 18.8% | 27.5% |
| 0.015 | 2,500 | 0.0% | 19.4% | 29.6% |
| 0.020 | 1,024 | 0.0% | 52.7% | 72.0% |
| 0.020 | 2,500 | 0.0% | 55.4% | 78.1% |

**High training-seed noise sensitivity:** identical document variance, but sigma_seed=0.020 BPB (3,000 trials).

| True gain BPB | Docs | 5 seeds | 8 seeds |
|---:|---:|---:|---:|
| 0.015 | 1,024 | 6.7% | 9.9% |
| 0.015 | 2,500 | 7.2% | 10.4% |
| 0.020 | 1,024 | 16.6% | 23.8% |
| 0.020 | 2,500 | 15.4% | 22.8% |

**Null simulation:** with true gain exactly the 0.010 BPB minimum (the least-favorable practical null), 1,024 docs, 5,000 trials, cumulative eight-seed false practical declaration 4.76% (Monte Carlo 95% half-width 0.59 percentage points). No rejection is permitted at n=3. This empirical check is near the nominal 5% level; it is not a theorem for shared-document population uncertainty.

## Variance provenance and uncertainty

- **Measured older same-recipe seed comparison, not KD effect:** L255 seeds 1996/2027: fixed-val BPB 0.92546 vs 0.92582 (absolute 0.00036) and G1 BPB 1.32200 vs 1.31175 (absolute 0.01026). Source: `docs/research_notes/ULTRA_DECISION_LEDGER.md`, 2026-10-20 entries. With exactly one pair, rough training-seed standard deviations are 0.00025 / 0.00725, respectively, **view dependent**; neither justifies a definitive CE/KD SD.
- **Earlier A2 s1996/s1997 comparisons:** the ledger shows replicated effects on fixed-set general NLL (e.g. L241-L240 vs L253-L252), but these are nats/token and not matched BPB CE/KD differences. The older KD recipe ±0.0079 band from trainer rev 4aae878c is also fixed-set NLL, not BPB variance. Do not convert it to BPB without matched bytes/token.
- **Teacher 48-window variance:** teacher-selection v3 §4 cites preliminary paired SD roughly 0.106 BPB on 48 windows of teacher-vs-teacher likelihood. It is neither a student per-document treatment-effect SD nor a robust population estimate. Split equally by variance to yield 0.075 shared and 0.075 unique document-component SD solely for sensitivity (sqrt(0.075² + 0.075²) ≈0.106).

## Files delivered

- `experiments/teacher_transfer_v1/paired_kd_analysis.py`: frozen-config SHA, no-peek seed prefix, exact paired sign-flip, crossed document/seed bootstrap, stratified original-byte BPB, measured-GPU-hour family, paid-once cache accounting, exploratory KD-KD comparisons, stage-specific verdict.
- `experiments/teacher_transfer_v1/paired_kd_power.py` and `paired_kd_power_SENSITIVITY.json`: hierarchical synthetic power and least-favorable-null simulation.
- `experiments/teacher_transfer_v1/paired_kd_config.EXAMPLE.json`, `PAIRED_KD_ANALYSIS_README.md`, and `tests/test_paired_kd_analysis.py`.

## Verification / remaining

- New synthetic tests: **9 passed**, includes known gain, null false-positive tolerance, reproducibility, exact config-hash rejection via CLI, equal-hour and doc-ID guards, multi-teacher differences, sequential early stop.
- CPU-only previous tests + new tests: **23 passed**, no pre-existing tests edited.
- Whole `experiments/teacher_transfer_v1/tests` collection: **14 pre-existing import/dependency errors**, including absent `torch` in available `.venv` and existing `teacher_sp_p1_map.py` relative import under top-level import. No downloads/reinstall or shared environment changes attempted.
- **UNKNOWN / gate:** no actual held-out student CE/KD per-document runs, variance components unmeasured for KD, cache throughput/cost not measured, fresh target-domain test panel needs disjointness; Q16 canonical exact-once scorer currently hard-codes two seeds and is read-only by this task. Separate t64-training frozen scorer/manifest extension needed before a 3/5/8 experiment can be scored.
- **Repo policy wrinkle:** provided worktree is locked, clean, detached HEAD. The repo `scripts/check_upstream_main_only.sh` refuses detached worktrees without a named leased `agent/*` branch. Owner explicitly required detached HEAD and no branch/tag, so the check could not pass; no canonical changes or push were performed.

**Handoff:** t64-codesign reviews and integrates this detached-worktree diff; t64-training freezes fresh v3 manifest, scorer and per-document receipt bridge after owner permission and GPU admission. Do not treat this as permission to restart paused KD.

## Follow-up hardening (turn 3)

- Eight-seed analyses now **fail closed** before computing eight-seed effect estimates when the frozen five-seed primary contrast already passed. The prior five-seed data are tested first; an early-stop outcome is not silently treated as a post-hoc eight-seed result.
- Every analysis result now includes the canonical SHA256 of its frozen config and the exact canonical score-input JSON, allowing offline receipts to bind results to input content.
- **Selected CPU suite: 23 passed in 3.51 s** (includes existing `test_marginalization_fixture.py`); `py_compile` succeeded. Full teacher-transfer suite collection still exits 2 with 14 dependency/import errors (missing host `torch`, existing unrelated adapter import). Existing tests remain unchanged.
- No real CE/KD data, teacher/GPU/WRX run, N64 access, download, canonical checkout change, branch, or push.

## Follow-up hardening (turn 4)

- Added descriptive **per-domain CE-minus-KD estimates**, paired-seed gains, original-byte totals and crossed-bootstrap 95% intervals. Synthetic fixture shows an assistant-domain regression even when the pooled result improves. These domain intervals have no confirmation alpha and cannot independently declare wins.
- Analyzer CLI now refuses to overwrite existing results or to write over its immutable frozen config or score input. The same test proves old config SHA enforcement still rejects changed config when writing to a fresh output path.
- Selected CPU regressions: **24 passed in 7.69 seconds** (10 new paired-analysis tests); all three new Python files pass `py_compile`; repository worktree tests left unchanged.
- Full teacher-transfer suite `--collect-only` remains **blocked by 14 existing dependency/import errors**, including the local Python environment missing PyTorch, not observed failures in the new CPU analysis.
- No real held-out CE/KD scores, independent v3 confirmation panel or 3/5/8-seed scorer authorization exists in this task; no hardware or GPU work attempted.

## Follow-up: paired-run receipt identity and power provenance (turn 5)

- Every analysis now **requires frozen SHA256s** for the student architecture, student tokenizer, optimizer schedule and exact scorer policy in both the preregistration and every arm/seed receipt. Every KD arm must match CE **within its family and seed** on initial-student weights and training-stream identity; absence or drift fails closed. These validate supplied receipt consistency only; external audit must verify that the trainer actually loaded the assets.
- The sensitivity power JSON is regenerated from the updated illustrative config and embeds that config's canonical SHA256; the CPU simulator refuses to overwrite a previous receipt or its config. Simulation statistics did not change (least-favorable gain=0.010 false declaration 4.76% over 5,000 synthetic trials).
- **Selected CPU suite: 32 passed in 6.33 s**, comprising **18 new paired-analysis tests** and 14 existing CPU-only tests; Python compile and git diff checks pass, all existing tests unchanged.
- **Whole teacher-transfer collection: exit 2 / 14 existing environment and import errors**, including unavailable PyTorch in available local Python. No dependency installs, downloads, GPU training, console work or canonical checkout edits.
- Remaining before confirmation: real independent/disjoint held-out test set and exact-once score receipts, extension or replacement of older two-seed scorer, frozen trainer provenance pinned independently of reported hashes, cache/GPU-hour measurements, behavior and physical N64 gates, t64-codesign integration.

## Alpha-spending and simulator assumption lock (turn 6)

- The config validator now **requires the exact frozen 3/5/8 spending 0 / 0.03125 / 0.01875**. It rejects alternative allocations totaling 0.05, non-finite values, or spending at the three-seed pilot. This closes a flexibility loophole in preregistration validation.
- The sensitivity power simulator now **rejects multiple/partially weighted confirmatory arms** because its null and power estimates model exactly one contrast receiving all look-specific alpha. A multi-arm design needs a separate multiplicity-aware simulation; old single-contrast numbers cannot be reused.
- **37 CPU regression tests passed in 7.42 s** (23 paired-analysis tests and 14 existing CPU tests), `py_compile` and `git diff --check` passed. Full teacher-transfer collection still exits 2 on **14 pre-existing dependency/import errors** (including PyTorch absent in the available Python environment).
- No new real CE/KD data or authorization to train, run GPUs, touch the physical N64, or modify canonical workspaces. Await fresh trial scorer/manifests, real paired measurements, and t64-codesign review before claiming a production decision.

## Numeric preregistration validation (turn 7)

- Frozen confirmation weights now must be strictly positive, finite numeric values; NaN/Infinity and nonnumeric strings are rejected instead of escaping the sum-to-one check. Bootstrap seed and draw count must be bounded explicit integers, not truncated floats or booleans. Training step counts also reject booleans.
- **Selected CPU suite: 50 passed in 6.07 s**, including 36 paired-analysis regression cases; Python compilation and diff whitespace checks passed.
- **Full teacher-transfer test collection remains blocked: exit 2, 14 dependency/import errors** (including absent PyTorch and existing adapter import problems); no dependencies were downloaded/installed, and no unrelated tests changed.
- Pending for genuine DONE: frozen independent v3 train/score manifests, authenticated exact-once per-document CE/KD receipts for 3/5/8 seeds, measured variance/GPU cache economics, restored full-suite dependencies, behavior/ROM/physical-N64 acceptance and integration review. No GPU, WRX80, or console work performed.

## Public library API validation guard (turn 8)

- Public Python `analyze(cfg, data)` and `simulate(cfg, ...)` now validate the frozen preregistration on every call, not only through the CLI. This prevents library use from bypassing the exact alpha schedule, non-finite weight checks, bootstrap settings and scorer-policy SHA controls. The internal already-validated five-seed subset path still handles the binding early-stop check without treating an intentionally partial internal config as a complete trial manifest.
- **Selected CPU suite: 55 passed in 5.52 seconds**, comprising 41 paired-analysis tests and 14 existing CPU tests; compile and diff checks passed. Full teacher-transfer test collection still returns **14 dependency/import errors** (including missing local PyTorch and existing mapping imports); no downloads or environment modification.
- Remaining: real frozen v3 independent CE/KD runs, extended exact-once seed scorer, measured paired-document variance and costs, behavior/ROM/N64 validation, full-suite environment restoration and t64-codesign integration. Synthetic sensitivity power remains illustrative, not measured efficacy.

## Strict per-document receipt identity (turn 9)

- Reject non-string or blank document IDs and domains instead of silently stringifying them (e.g., integer 1 and text "1" would collide). Document byte counts must be positive integers exactly representable in float64 (<= 2**53), avoiding silently rounded original-byte denominators.
- **Selected CPU suite: 65 passed in 6.56 s**, with 51 paired-analysis tests and 14 existing CPU tests; `py_compile` and `git diff --check` passed.
- **Full teacher-transfer collection: exit 2, 14 pre-existing dependency/import errors** including absent PyTorch and import-path limitations. No dependency installs or shared changes.
- Remaining: frozen independent v3 manifest and untouched heldout panel, authenticated 3/5/8 exact-once CE/KD receipts, measured teacher-cache/GPU costs and student variance, full-suite environment restoration, t64-codesign integration, behavior/ROM/physical-N64 gates. No real runs have been initiated.

## Numeric GPU-hour/cache receipt consistency (turn 10)

- GPU-hour receipts now reject numeric strings, booleans, NaNs, infinities and negatives; cache IDs must be nonblank strings or null. The analyzer **rejects overflow in accumulated per-seed and total GPU-hours**, rather than reporting false finite/economic parity.
- The equal-GPU-hour tolerance is validated in the frozen config before result hashing; its numeric type, finiteness and allowed range are checked. Added synthetic tests for invalid hours, cache identifiers, overflowing sums, and tolerance inputs.
- **Selected CPU suite: 77 passed in 6.65 seconds**, comprising 63 paired-analysis tests and 14 existing CPU tests. Python compilation and staged diff checks passed. Whole teacher-transfer collection still exits **2 with 14 dependency/import errors**, including PyTorch unavailable in the provided local environment.
- Remaining for genuine completion: fresh frozen independent v3 train/eval manifests, authenticated exact-once per-document 3/5/8-seed CE/KD receipts, measured training/cache economics, full suite in compatible environment, t64-codesign review/integration, behavior/ROM/physical-N64 gates. No GPU/WRX/console work or canonical edits.

## Strict BPB score receipts and overflow diagnostics (turn 11)

- Per-document BPB now rejects coercible strings, booleans, negatives and nonfinite scores; the frozen meaningful-gain BPB threshold must likewise be genuinely numeric. Run seed IDs reject booleans that could alias integer seeds. Native Python and finite NumPy numeric scalars remain supported.
- Nonfinite pooled CE/KD and exploratory KD/KD aggregate scores fail closed. Crossed-bootstrap weights are normalized before multiplying to reduce avoidable overflow; remaining nonfinite aggregates produce explicit validation failures instead of a malformed statistical result.
- **Selected CPU suite: 89 passed in 5.77 s**, including 75 paired-analysis cases and 14 existing CPU tests; Python compilation and diff whitespace checks passed.
- **Full teacher-transfer collection still exits 2 with 14 existing dependency/import errors**, including missing local PyTorch. No installs, downloads or unrelated test modifications.
- **Remaining for DONE:** compatible full-suite environment; independent frozen v3 train and held-out eval manifests; real authenticated 3/5/8-seed CE/KD exact-once score receipts; measured student variance and GPU/cache costs; behavior, ROM and physical-N64 gates; t64-codesign integration. No GPU, WRX80, or console work performed.

## Numerically stable weighted BPB and permutation parity (turn 12)

- The pooled CE/KD contrast, per-domain means and exploratory teacher comparisons now **normalize exact original-byte weights before multiplication**, preventing finite true weighted means from overflowing merely because the raw byte numerator is large. Crossed bootstrap already followed this approach. Nonfinite results still fail closed.
- Added a synthetic large finite BPB case that previously overflowed the raw dot product, plus batched-versus-scalar exact seed sign-flip parity for 3, 5 and 8 seeds, including ties at the minimum-meaningful gain.
- **Selected CPU regression suite: 90 passed in 7.27 seconds**, comprising 76 paired-analysis tests and 14 existing CPU tests; py_compile and git diff whitespace validation passed.
- **Entire teacher-transfer test collection: exit 2, 14 pre-existing dependency/import errors**, including missing PyTorch in the available Mac venv and pre-existing adapter imports. No dependency installs or unrelated changes attempted.
- Remaining: independent frozen training and fresh heldout scoring manifests, authenticated exact-once student CE/KD receipts for 3/5/8 seeds, actual treatment variance and GPU/cache costs, full-suite validation with compatible dependencies, behavior/ROM/physical-N64 acceptance and t64-codesign review. This is synthetic analysis tooling, not a measured KD win.

STATUS: CONTINUE
