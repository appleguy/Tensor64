# Engram-v2 added SD-path prediction preregistration

**Registered:** {{dt}}
**Scope:** predict one token's added Engram-v2 SD service for eight independently addressed INT4 rows, using sector-bounded row packing. This prediction is registered before reopening the three cited physical research notes and before any new simulation/calculation. It is informed by the already-reviewed champion source and existing Tick SD8 calibration; it is not an independent blind forecast.

## Shape and mapping under evaluation

- Two orders × four heads = 8 row lookups per token.
- One INT4 row is 64×4/8 + 2 = 34 B, including one FP16 scale.
- Rows are placed in 15-row sectors: `sector = floor(row_index/15)`, `offset = (row_index mod 15)×34`; 15×34 = 510 B, leaving 2 unused bytes. Each row stays in one 512 B sector.
- Expected useful data is 8×34 = 272 B/token; physical SD traffic is 8×512 = 4,096 B/token if each lookup is a distinct sector read.

## Numerical prediction

For an uncached, non-BRAM-contended eight-read bundle, I predict **7.0 ms median, 7.8 ms p95, and 9.3 ms p99 added SD service per token**. The expected distribution should meet the proposed **≤8,000 μs p95 / ≤10,000 μs p99** pass line. I predict **zero wrong rows** with the stated sector mapping.

For a controlled overlap comparison, I predict weight-DMA service changes by **≤0.5%** when this SD bundle is added without the CDB3 BRAM integration path. That is a separate contention outcome from the SD service duration. If BRAM is shared or synchronously held, I predict this bound may fail and the wall-time increase must be reported separately; it must not be relabeled as the SD read's service time.

## Comparison protocol and falsifiers

Measure paired token windows with identical model/weight DMA schedule, with and without the eight reads. Report SD service p50/p95/p99, weight-DMA service delta, total token-wall delta, and row-integrity errors separately. A p95 above 8 ms, p99 above 10 ms, any wrong row, or weight-DMA service delta above 0.5% falsifies the corresponding prediction. The cited CDB3 BRAM integration result is a known contention falsifier to inspect, not a reason to mix integrated wall time into the standalone SD-service prediction.
