# D640 seq512: collision zero was not a measurement

Read-only audit for b-913l.9.1. Inputs under
`wrx80:/srv/wNVM/AI_Agent_Runtime/t64-d640-run/`:

| File | Bytes | SHA-256 |
|---|---:|---|
| progress.jsonl | 956599 | b820913eda1a7db894aaa94f99aed75376bac94e1161d4a91d0ceb2563d0556d |
| progress.json | 8761 | cca592f152bd1dee524749045eb0f462580ea1c2057204ed1a8134f2bdf85fc0 |
| run_meta.json | 11083 | 5a21d9f5f337a22da8210206fdbf0c22d43ccabdd35a5e2262555e4536ed6dc6 |

The log combines phases. Select rows with `moe_expert_counts` rather than
mixing them with the older schema or checkpoint-only rows. All 61 selected
rows are steps 44,000–50,000 inclusive (stride 100). Every row has 20
group/layer/pass cells; each count vector has 10 entries that sum to
8,192. This is the logged microbatch (16 × 512 × top-1), not the entire
optimization step. Mass vectors and dead fractions have the same cell
coverage.

| Steps | o2/o3 newly touched | o2/o3 cumulative | Four collision fractions |
|---|---|---|---|
| 43,900 (old schema) | 1.0 each | absent | 1.0 each; old estimators |
| 44,000 | 1.0 each | 1.0 each | 0.0 each |
| 44,100–50,000 | 0.0 each | 1.0 each | 0.0 each |

Later zeros in newly touched rows are consistent with saturated occupancy
at the log's precision; not a final-window-only reset. The first reported
1.0 is not proof every row was first seen after resume. The archived
flags include `engram_vector_hash`, `defer_telemetry`, and
`s2_no_sync`. Before this fix, optimization dispatch replaced the
reference forward with `engram_v2_forward_fast`, which updated the
persistent touched masks and gate histogram but never primed the resumed
window baseline or incremented the collision counters. Its reader emitted
0.0 for zero samples. Historical new-schema collision fields must be
treated as missing, not as an estimate for recipe selection.

The two forwards now share row accounting. The vectorized hash derives the
same 15-bit pre-modulo fingerprints only on collection-enabled training
forwards, without rehashing or changing forward row IDs. The log carries
`engram_v2_collision_lookups_oN` (head lookups) and
`engram_v2_collision_positions_oN` (n-gram positions). A zero
denominator makes the corresponding fraction unavailable; positive counts
say how much was sampled, not how much was processed over the entire log
interval. These are within-process fingerprint estimates; inherited owners,
first-batch within-row competition, and exact distinct n-gram identity are
not established by them. No checkpoint schema change.

Local CPU fixtures exercise the D640 trainer with the optimized flag path,
and compare scalar/vector optimized telemetry against the reference after a
strict load of already-touched tables, including a deliberately unsampled
window and nonzero sampled collisions. This does not backfill the old run
or validate GPU overhead, compiled execution, or a production-run collision
rate. Check the denominators on the next independently admitted run;
no GPU restart or reclaim needed for this fix.
