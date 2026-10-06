# Physical PI Research Synthesis — 2026-10-05

This document translates the first physical schema-18 PI research runs into
conservative guidance for Tensor64's benchmark ladder and co-design model.

It is deliberately expressed in **raw CP0 Count ticks**. The current
46,875,000 ticks/s constant remains nominal until an external schema-19 Count
calibration is physically run and passes its quality gate. Do not derive
high-confidence seconds, MB/s, or bandwidth claims from this document yet.

## Physical evidence set

All runs below used the qualified SummerCart64 PI profile **5/7/15/1**, a
physical N64 with Expansion Pak, exact ROM/ELF capture, checksum/byte
correctness checks, guard regions where applicable, and raw Count endpoints.

| Revision | Question | Physical rows | Correctness |
| --- | --- | ---: | --- |
| schema-18 rev2 | RDRAM `0x800` destination edge + transaction size/alignment | 79 | all passed |
| schema-18 rev3 | SC64 2 KiB source-row placement | 45 | all passed |
| schema-18 rev4 | SC64 64 KiB source-decode crossing | 48 | all passed |

Canonical bundles:

- `benchmarks/n64/results/physical-sc64/20261005-161215--0700-pi-research-rev2-pi5-7-15-1`
- `benchmarks/n64/results/physical-sc64/20261005-171910--0700-pi-research-rev3-pi5-7-15-1`
- `benchmarks/n64/results/physical-sc64/20261005-180615--0700-pi-research-rev4-pi5-7-15-1`

The raw telemetry and normalized JSONL records in those bundles are canonical.
Any equations or deltas below are descriptive summaries only.

## 1. Baseline transaction model supported by rev2

Across the rev2 transaction-size medians from 8 through 1,024 bytes, a simple
linear fit in raw Count ticks is:

```text
issue_to_completion_ticks ≈ 48 + 3.926 * bytes
```

The fit has `R^2 ≈ 0.99998`. Restricting the fit to 64 bytes and larger yields
approximately:

```text
issue_to_completion_ticks ≈ 42 + 3.934 * bytes
```

with `R^2 ≈ 0.999998`.

This is strong evidence for a material fixed transaction/setup cost followed by
an approximately linear byte cost **inside the measured range and physical
profile**.

### Safe use

Use this fit as:

- a compact descriptive model for interpolation over the measured 8–1,024-byte regime;
- a hypothesis generator for choosing additional physical sample sizes;
- a comparison baseline when testing source-placement effects.

Do **not** use it yet as:

- evidence for a 221 KiB Falcon slab fetch;
- an unconstrained extrapolation model;
- a seconds/MB/s conversion before accepted Count calibration;
- a substitute for correctness probes at boundary-sensitive addresses.

The co-design scheduler should reject or explicitly mark out-of-range uses
rather than silently extrapolate far beyond the calibrated feature domain.

## 2. RDRAM destination `0x800` edge

All 24 rev2 destination-edge cases passed byte-for-byte comparison, CRC, and
guard checks over the tested 32–1,024-byte sizes.

Current conclusion:

> No physical corruption was observed at the tested RDRAM `0x800` destination
> placements under PI 5/7/15/1.

This is a correctness result, not proof that every destination placement or PI
profile is safe. Keep the destination-edge canaries in PI-frontier candidate
qualification so future more-aggressive profiles cannot regress this property.

There is currently no evidence supporting a separate timing term for this
destination edge.

## 3. SC64 2 KiB source-row placement

Rev3 keeps the destination fixed while moving the cartridge source around the
source-derived 2 KiB SC64 row boundary.

At matched sizes:

| Bytes | End at row edge vs within | Cross by 8 B vs within | Half-cross vs within |
| ---: | ---: | ---: | ---: |
| 64 | +1 tick | +1 tick | **+17 ticks** |
| 256 | 0 ticks | 0 ticks | **+17 ticks** |
| 1,024 | +12 ticks | +2 ticks | **+16 ticks** |

All 45 cases were correct. Multi-row 2/4/8 KiB transfers also remained correct
and approximately linear.

The most interesting signal is the repeated ~16–17-tick half-cross increment at
64, 256, and 1,024 bytes. Merely touching the next row by eight bytes is
effectively neutral.

### Current modeling decision

Do **not** yet add a universal "2 KiB row crossing" term.

Instead:

1. retain `cross_half` as a physical replication target;
2. keep source-row canaries in PI-frontier qualification;
3. if replication remains stable, model the effect using a placement-aware condition rather than "number of row boundaries crossed" alone;
4. prefer a small bounded correction over a large row-cliff assumption.

The current evidence is consistent with a modest transition/setup effect, not a
large 2 KiB bandwidth cliff.

## 4. SC64 64 KiB source-decode crossing

Rev4 deliberately avoids a self-referential correctness oracle. Each measured
single DMA that crosses the 64 KiB source-address boundary is compared against
expected bytes assembled from independently issued reads that stay inside their
respective 64 KiB windows.

All 48 physical cases passed byte/CRC/guard verification.

Cross-half medians relative to the mean of the before/after controls:

| Bytes | Cross-half delta |
| ---: | ---: |
| 64 | +21 ticks |
| 256 | +18 ticks |
| 1,024 | -2 ticks |
| 4,096 | -0.5 ticks |

Current conclusion:

> No 64 KiB correctness cliff was observed, and the 1/4-KiB data do not support
> a distinct large-transfer 64 KiB decode penalty.

The +21/+18-tick small-transfer values are of similar scale to fixed setup/row
effects and do not persist at larger sizes. Do not create a separate scheduler
penalty term for the 64 KiB decode boundary from this evidence.

Keep the 64 KiB correctness canary because a future PI profile, SC64 firmware,
or FPGA revision could behave differently.

## 5. Alignment anomaly: unresolved until rev5

The original rev2 alignment matrix had one 32-byte observation at
`source_mod_8=6,dst_mod_16=0` of 220 raw Count ticks versus about 183 ticks for
most neighboring cells.

Because rev2 had only one observation per alignment cell, that point is not
evidence of a stable alignment penalty.

Schema-18 rev5 therefore measures:

- all 8 combinations of source mod-8 `{0,2,4,6}` and destination mod-16 `{0,8}`;
- 7 samples per cell;
- rotated cell ordering each round.

Until the physical rev5 run is complete, the correct model is:

```text
alignment_penalty = unproven
```

not 37 ticks.

## 6. PI frontier implications

A PI timing candidate should no longer qualify solely on ordinary bulk
transfers. Candidate qualification should include correctness canaries derived
from the physical research:

- RDRAM destination crossing near `0x800`;
- source `cross_8` at the SC64 2 KiB row;
- source `cross_half` at the SC64 2 KiB row;
- ordinary fixed-placement controls.

The constrained frontier should still record raw PI register values and raw
Count endpoints. If any canary fails, the candidate is invalid regardless of
its apparent throughput.

The 64 KiB decode test should remain a separately labeled regression/correctness
suite rather than being conflated with the 2 KiB row canary.

## 7. Co-design/simulator guidance

The physical evidence currently supports the following hierarchy:

1. **Strong:** an approximately linear transaction cost with a meaningful fixed overhead over 8–1,024 bytes at PI 5/7/15/1.
2. **Strong correctness:** tested RDRAM `0x800` destination placements are clean.
3. **Moderate, replication required:** a small ~16–17 raw-tick half-row source placement effect.
4. **Negative evidence:** no distinct large-transfer 64 KiB decode-boundary penalty observed.
5. **Unresolved:** the single rev2 32-byte alignment anomaly, pending rev5.
6. **Not yet calibrated:** conversion from raw Count ticks to physical seconds.

The simulator should prefer the smallest model justified by physical evidence.
Do not add architectural penalty terms simply because RTL/source structure
suggests they might exist.

## Immediate next physical experiments

1. Run schema-18 rev5 to resolve the 32-byte alignment anomaly.
2. Run the schema-19 idle Count calibration control and accept the rate only if the host calibration quality gate passes.
3. Run the research-constrained PI frontier with the new correctness canaries.
4. Repeat the rev3 half-cross cases under at least one repeated-session run before promoting the ~16–17-tick effect into scheduler calibration.
5. Obtain the clean schema-15 Stage-4 38/38 physical completion.
6. Expand direct PI cost-primitive measurements toward sizes relevant to real planned Falcon slab events instead of extrapolating from 1–2 KiB primitives.
