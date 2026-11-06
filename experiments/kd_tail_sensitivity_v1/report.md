# T-73 report: what the LFM2.5 top32+tail KD cache does and does not determine

Label: **UNCLEAN**. CPU-only. No training, no model scoring, no teacher inference, no
KD-quality claim. `mass` is provenance only, never an objective weight. Lockbox never read.

Task: quantify (a) the statistical shape of the historical top32+tail cache (HOST),
(b) what the pinned bucket objective can and cannot distinguish about within-tail
allocations (ANALYTIC), and (c) an independent reference check of the pinned
`kd_term` loss and gradient.

## 1. HOST — cache statistics (attempt02, chunks 000-003)

Inputs re-pinned at read time: every `chunk-NNN.npz` SHA-256 matches both its own meta
`npz_sha256` and the manifest payload pin; every meta matches the manifest meta pin.
All four chunks passed; manifest SHA-256 `9bb7f43f18def57fca63c682ee2baecff9823463cd947302ab28825f563c6bd4`.
(Note: manifest paths are relative to the Windows production dir `cache8_v2/`; the import
flattened chunks into `attempt02/`. The reader maps the prefix at read time only; hash
pins, not paths, gate use.)

Row counts: 291,131 / 291,745 / 291,961 / 290,125 (total 1,164,962).
Conservation `sum(vals)+tail vs 1`, max abs over all rows: 4.86e-8 / 4.59e-8 / 4.87e-8 /
4.79e-8 per chunk (reader closure atol is 2e-6). No row has tail exactly 0 in any chunk.
All rows have projectable mass >= 0.001 (valid fraction 1.0 in every chunk).

Per-chunk quantiles (top32 mass / tail mass / 33-way bucket entropy in nats):

| chunk | top32 p25 | top32 p50 | top32 p75 | top32 min | tail p25 | tail p50 | tail p75 | tail p95 | tail max | H p50 | H p95 | H max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 000 | 0.8433 | 0.9550 | 0.9928 | 0.1625 | 0.0072 | 0.0450 | 0.1567 | 0.3908 | 0.8375 | 1.897 | 2.769 | 3.257 |
| 001 | 0.8437 | 0.9548 | 0.9926 | 0.1470 | 0.0074 | 0.0452 | 0.1563 | 0.3887 | 0.8530 | 1.898 | 2.769 | 3.262 |
| 002 | 0.8412 | 0.9539 | 0.9926 | 0.1500 | 0.0074 | 0.0461 | 0.1588 | 0.3918 | 0.8500 | 1.902 | 2.767 | 3.327 |
| 003 | 0.8463 | 0.9561 | 0.9933 | 0.1382 | 0.0067 | 0.0439 | 0.1537 | 0.3873 | 0.8618 | 1.885 | 2.770 | 3.283 |

Chunks are statistically indistinguishable. The median row keeps ~95.5% of teacher mass
in the top 32 ids, but the distribution has a heavy left side: 25% of rows keep less than
84.5%, 1% keep less than ~44.5%, and the worst row keeps ~14%. Equivalently the tail
carries >=15.6% of the mass for 25% of rows, >=39% for 5%, and up to ~85% in the extreme
rows. The 33-way bucket entropy (32 ids + tail bucket) is ~1.9 nats at p50 and reaches
~3.3 nats — but this entropy is of the *cached* 33-way target only (see unmeasured).

Bounded deterministic sample: seed 20261106, 2,500 rows per chunk (10,000 stored) with
(chunk, file_row, micro, b, s, ids, per-row values) — `sampled_rows_T-73.json`.

## 2. ANALYTIC — same top32, different tails

Synthetic vocabulary V=16384, cached ids 0..31, focus ids M=100 / N2=200. Students A-E
share identical cached probabilities (mass 0.9) and identical tail total (0.1 or other t),
differing only in within-tail allocation: A uniform, B concentrated on M, C split
100/200, D mostly one id, E near-zero at M (1e-4). Teacher completions (uniform /
concentrated / split over the non-cached ids) are explicit ANALYTIC devices — no full
teacher distribution exists in the cache.

Reference agreement (independent float64 numpy vs pinned torch `kd_term`, 5 students x
t in {0, 0.05, 0.5} plus limiting cases):
- max |loss ref - loss torch| = 4.6e-7 (tol 1e-5)
- max |grad ref - grad torch| = 3.1e-8 (tol 1e-4)
- max |analytic grad - central FD| = 2.6e-10 (tol 1e-9)
- gradient shift-invariance |sum dL/dlg| <= 4e-16 in every case

Blind spot (the core finding). For A/B/C/D with identical (q, t, cached p, tau):
- bucket loss spread: 4.4e-16 (machine zero)
- cached-id gradient max diff: 9.7e-17
- aggregate non-cached gradient spread: 3.3e-16
- true CE against the fixed concentrated teacher: spread **0.485 nats**

The pinned bucket objective — loss, cached-id gradients, and aggregate tail gradient —
depends only on (q, t, student cached p, tau = 1 - sum cached p). It cannot distinguish
any two within-tail allocations; true CE against any fixed full teacher completion can,
on both the student side (0.485 nats across A-D) and the teacher side (4.036/3.321/3.678
across completions for non-uniform student B, while the bucket loss spread is 0.0).
Note: a student with *uniform* within-tail allocation is additionally indifferent to the
teacher's tail allocation (constant log p over the tail), which is why the teacher-side
control uses B.

Limiting cases:
- t=0: bucket loss equals CE against the 32-point teacher embedded in the full
  vocabulary to 0.0 (loss) and 5.6e-17 (gradient, vs p - q_embedded). Exact.
- t=0.5 (large tail): reference/torch/FD all agree (diffs above).
- Concentrated missing token: teacher puts 0.05 at M (not cached). Student B holds 0.099
  at M, student E holds 1e-4. Bucket loss is identical for B and E, and the bucket
  gradient at M is +0.0495 (B) vs +5e-5 (E) — it can remove B's excess but cannot push
  mass *toward* M at all. True CE gradient at M: +0.049 (B, remove) vs **-0.0499**
  (E, add) — opposite signs — while true CE differs by 0.345 nats (3.321 vs 3.666).
  A missing high-mass token is exactly the case the bucket objective is structurally
  blind to: the id never appears in the cache, only inside the tail aggregate.

## 3. Unmeasured (not inferable from this cache)

- Within-tail conditional entropy / allocation of the teacher: truncated by design (only
  the tail total is stored). The 33-way bucket entropy above excludes it by construction.
  Given HOST tail p95 ~ 0.39, this is not a small corner: for 5% of rows the unknown
  allocation covers >=39% of the teacher mass.
- Any actual full-vocabulary teacher distribution (all teacher completions here are
  synthetic devices).
- Anything about KD quality, teacher quality, or student trainability. No training was
  run and no model was scored.

## 4. Residuals (UNCLEAN)

- Synthetic vocabulary/students/teachers are analytic constructions, not empirical draws;
  they bound the *logic* of the objective, not its measured impact on any real student.
- 33-way bucket entropy excludes the within-tail conditional distribution.
- HOST stats describe the cached target only.
- Manifest path prefix mapped at read time (Windows `cache8_v2/` -> flattened layout);
  SHA-256 pins against both meta and manifest still gate every chunk.
- Historical cache residuals (lexical candidates excluded without independent
  disposition, no near-duplicate scan, 178+4 unresolved hits) carry over unchanged;
  no clean-data claim.

## 5. One next experiment (justified)

Measure the missing quantity with a **new** teacher pass — not a repair of the pinned
cache: record within-tail top-8 (id, value) alongside the existing top32 for a small
fresh batch (e.g. 256 micro-batches), under a new cache schema and manifest with its own
pins. This makes within-tail conditional entropy measurable on real rows and allows the
bucket-loss-vs-full-CE gap (Section 2's 0.485-nat synthetic spread) to be bounded on
actual teacher distributions, where 25% of rows carry >=15.6% tail mass. Requires GPU
teacher inference, so it belongs to a future task with resource admission, not this one.
