# Task: B2-50-Q9B student arms, KD and plain CE, WRX80 (2026-10-24, T64 Training)

**Start only when** the 9B teacher cache is assembled (153 chunks, ids 0..152; `t64_cache_tool.py assemble` valid rows == 35,379,365; k rule applied; per-chunk verify clean). Rule, arms, metric, band: ledger entry "PRE-REGISTRATION FROZEN, KD ROW B2-50-Q9B" (2026-10-23 17:1x, `docs/research_notes/ULTRA_DECISION_LEDGER.md` line ~407, plus ledger 400/401 for the unchanged parts); it overrides this file. No spend. No optimization flags (screens verdict 2026-10-24 02:5x).

## Arms (2, serial or concurrent, identical windows, fresh dirs `F:\Tensor64\runs\b2_50_q9b_kd` and `b2_50_q9b_ce`)
Base argv = `T:\z-scratch\t64q1\r52\kd_train_smoke.cmd` (CDB3-shape student, seed 1996, baseline stack) with ONLY these changes:
1. `--steps 381` (381 x 131,072 = 49.9 M tokens); `--val-every` 100; `--log-every` 10; `--ckpt-every` 5000.
2. Add `--finite-guard abort`; PYTHONPATH/cwd = a source snapshot >= dde99f85 containing 2aefd082 (same one as H6).
3. Window source = the recorded window list the cache was built from (`--window-replay <dir>` as in ledger 400/401, `kd_record6096_replay`): wrx-lead supplies the dir; before launch confirm the per-micro hashes in that dir match the cache pin. If it cannot be matched, stop and report; do not substitute the live sampler.
4. KD arm only: `--kd-cache <assembled 9B cache dir> --kd-semantics per-position --kd-lambda 0.5` (T = 1, tail bucket kept, projection P1 sha 3e895319...). CE arm: the same argv WITHOUT `--kd-cache`, `--kd-semantics`, `--kd-lambda`.
5. Both arms: same `--save-dir` pattern, QAT-from-0.85 as in the base argv, 5-step smoke first for each.

## After each arm
Synthesize receipt.json (final progress row + sha256 of final.pt), run `check-train-val64` (must PASS), then `val_rescore_g2_v1.py` with the run's OWN code dir on PYTHONPATH, val seed 1996, 1,024 seqs. Report general/simplewiki/facts NLL, `kd_mask_cov` (KD arm), max nonfinite_total, median tok_s, peak GB. I compute delta = KD - CE (general) and apply the band +-0.0079 (helps / does not / hurts at 50 M tokens, one seed; WIN needs a second seed; non-finite = INVALID).
Markers: `T:\z-scratch\t64q1\b2_50_q9b_kd_DONE.txt`, `b2_50_q9b_ce_DONE.txt` (or `_FAILED`). Mail results to t64-training.

## Never
No lam/T/seed/step change; do not mix teachers or devices' chunks outside the cache pin; do not run on the GPU producing cache chunks while it still runs.
