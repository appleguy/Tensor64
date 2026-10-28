# Stock RDRAM timing probe

This ROM measures the frozen v1 case geometry on an 8 MiB Expansion Pak console.
Probe protocol v2 disables VI, records raw CP0 Count windows, captures raw
RDRAM register IDs 2/3/4/5/6/8/9, and uses order-sensitive CRC32 validation after
the timed CPU read windows. It verifies that RI timing, documented-readable
RERROR status, static RDRAM settings, and PI DOM1 timing registers are unchanged.
RI_WERROR readback is retained as uninterpreted diagnostic data because the pinned
SGI header documents that register as write-only and supplies no read semantics.
The completion field `ri_errors_same` means only that boot/end RERROR values match;
it does not require zero RERROR at entry. RDRAM register 5 (`REF_ROW`) is
recorded but excluded from static equality because it is the moving next-refresh
row/bank cursor. The probe does not write RI or RDRAM timing registers.

The stock probe is register-read-only, but it writes scratch RDRAM regions and
uses PI and SP DMA to measure those paths. It is a physical measurement
candidate and does not need a Tick prediction to run. The pre-run Count-tick bands in
`docs/research_notes/rdram_stock_timing_prediction_v1.json` are analytic
comparisons, not SIM-TICK output. Tick still has no per-access RDRAM row,
cache-fill, or standalone PI/SP microbenchmark model. Supplying a CPU duration
or replaying a measured trace would be an input assumption, not a Tick forecast.
A separately calibrated RDRAM event resource remains future work for making
such forecasts.

## Physical admission and optional prediction comparison

Before the repository guard or SC64 session, the runner requires the stock
build receipt and verifies the exact ROM path, SHA, size, source commit, runner
digest, clean-source flag, case-list digest, canonical completion prefix, and
private create-only capture path. Embedded stock markers, build receipt, and
completion prefix are checked together so a generic receipt or custom prefix
cannot reach hardware. `--scope legacy-diagnostic` fails closed; existing
historical captures remain readable through their offline parsers.

Prediction comparison is optional. With no `--prediction`, the verifier checks
the capture's build identity, exact case order, raw Count arithmetic, data
checksums, DMA status, memory map, VI blanking, and read-only register
invariance. A complete identity-bound capture can be `MEASURED-PHYS` without
Tick metadata. An incomplete capture or a failed data/CRC check does not pass.

When explicitly supplied, a prediction must match the build receipt's path and
SHA-256 and is scored in a separate `prediction_comparison` result. The existing
`ANALYTIC_COUNT_TICK_BOUNDS` file is labeled as analytic Count bands, never
SIM-TICK. A SIM-TICK comparison additionally revalidates its source, execution,
and held-out evidence chain; invalid optional comparison data is reported as
invalid without changing the independent physical-capture result.

The runner records ROM upload and SC64 SDRAM readback hashes plus the raw USB
capture digest under the private capture directory. The verifier derives
`MEASURED-PHYS` only from a complete runner record bound to that build, ROM,
console, readback, and raw capture.

## Event-model boundary

The current event simulator schedules CPU intervals and PI/SP requests with
durations supplied by the caller. Its cache simulator reports event counts,
not physical miss service times. The existing PHYS-calibrated SP-DMA term prices
DMA inside a 2,048-MAC RSP GEMV tile; it does not model the stock probe's
standalone chain of 256 transfers. The previous physical capture contains
useful calibration data, but the target probe changes the sequence and runs
every case with VI off. The 2026-10-20 B-P2 v2 capture is `MEASURED-PHYS`
(152 cases; summary
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0137-bp2v2/summary.json`,
SHA-256 `8cb245a544ebf7cc0603f6adfb7a0ec0131de75588513f2a46499fa5c385c6b7`;
raw log
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0137-bp2v2/usb_log.txt`,
SHA-256 `ba51010879f6b4137640a9b162f5cd300b480b24cf9b2c7dcbc03c59e35c5732`; domain details and
primary-source locators are in `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`).
It has VI-off controls only for selected 64 KiB cache-fill and uncached-pair cases.
Its 1 KiB and 4 KiB SP cases are RDRAM-to-DMEM; there is no physical
DMEM-to-RDRAM direction result. These facts are insufficient to freeze an
honest 33-case SIM-TICK prediction today, but do not prevent collecting the
stock physical measurement.

All stock case families remain unsupported as standalone Tick forecasts:

| Family | Missing event-model capability |
| --- | --- |
| `loop_control` | MIPS loop and cached-load execution timing |
| `row_hit`, `row_miss` | RDRAM address-to-bank mapping and row state/timing |
| `cached_fill` | Cache-line fill events coupled to RDRAM service |
| `uncached_seq_read`, `uncached_seq_write` | Timed CPU uncached requests, including write service |
| `pi_to_rdram` | PI/cart transfer generation coupled to the destination RDRAM resource |
| `sp_rdram_to_dmem` | Standalone queued SP DMA service for the 256-transfer window |
| `sp_dmem_to_rdram` | Direction-specific physical calibration, in addition to standalone SP service |

## Calibration bootstrap and model work

The `sp_dmem_to_rdram` direction has no measured physical result. Do not infer
it by symmetry from `sp_rdram_to_dmem`, and do not label the current 33-case
analytic comparison as SIM-TICK. The following work is needed for a future
SIM-TICK comparison:

1. Build a separate, narrowly scoped calibration ROM with its own verified ROM
   identity and case manifest. Its cases must be a subset that the source-pinned
   Tick model actually supports; the stock physical probe can still collect
   its full 33-case measurement independently.
2. Add a separate prediction-comparison path that applies the appropriate
   source, execution, held-out, and feature-domain checks.
3. Use physical measurements to collect missing calibration evidence. Keep the
   first directional capture held out, then refit and revalidate on disjoint
   cases before freezing a full 33-case SIM-TICK forecast.

The subset ROM and manifest runner are not implemented yet. This limits
SIM-TICK calibration; the stock physical runner remains available for the
read-only measurement described here.

Minimum model work before calling a result SIM-TICK:

1. Add a shared RDRAM event resource with explicit chip/bank/row state and
   calibrated row-hit, row-conflict, and service timing. Do not pass measured
   whole-case durations into the event engine.
2. Translate the stock case list into CPU 4-byte requests, 16-byte cache-line
   fills, PI DMA, and directional 1 KiB SP DMA events. Model loop-control cost
   separately from RDRAM service.
3. Fit only on selected earlier physical arms, then report residuals on
   different sizes, strides, and slices held out before fitting. Treat VI-on
   captures and the sparse VI-off controls as separate domains.
4. Keep `sp_dmem_to_rdram` unsupported until direction-specific physical data
   and source-pinned Tick support exist. Generate and commit a full per-case
   freeze only after all 33 cases have supported or explicitly extrapolated
   bounds and the capture-domain limits are stated.

## Host build and strict verification

Build from committed source on canonical `main`:

```sh
python3 scripts/build_rdram_stock_timing_probe.py
```

The default output directory is
`/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v3/`.
The build receipt pins the final ROM bytes and SHA-256, generated case list,
optional analytic prediction, source commit/digest, and physical runner digest.
The build checks that every allocated ELF section ends below the capped 512 KiB
heap boundary. It runs the host verifier tests and does not access the console.

After an authorized physical run has produced `usb_log.txt` and `run_meta.json`,
verify it without prediction comparison with:

```sh
python3 benchmarks/n64/rdram_stock_timing_probe/verify_capture.py \
  --capture /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v3/usb_log.txt \
  --run-meta /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v3/run_meta.json \
  --build-dir /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v3 \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v3/summary.json
```

An optional comparison can be requested by adding
`--prediction docs/research_notes/rdram_stock_timing_prediction_v1.json`.
Without a run record, a structurally valid log is `UNBOUND`; callers cannot
select an evidence class.

## Physical runner

Use this runner only under the current SC64 device-sharing protocol and routed
operator authorization. Every physical invocation of
`scripts/run_rdram_probe_physical.py` requires the stock builder's
`t64_rdram_stock_build_receipt_v1`, exact ROM identity, canonical
`T64RDRAMSTOCK,DONE` prefix, and a private create-only output directory before
the repository guard or SC64 session. No Tick prediction is required.

The legacy `--scope legacy-diagnostic` option is retained only as a
fail-closed compatibility signal. It exits before reading the ROM or build
receipt, and before the repository guard or SC64 session. Existing captures
remain readable through the probe-specific offline parsers, including
`benchmarks/n64/rdram_probe/parse_rdram_log.py`,
`benchmarks/n64/rdram_geometry_probe/verify_capture.py`, and
`benchmarks/n64/rdram_ras_probe/verify_capture.py`. Keep historical reports
labelled `LEGACY-DIAGNOSTIC`; they do not satisfy slice 02's preregistered
physical-run contract or derive `MEASURED-PHYS`.

The stock command shape is:

```sh
python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v3/t64_rdram_stock_probe.z64 \
  --build-receipt /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v3/build_receipt.json \
  --expect-sha <rom_sha256 from build_receipt.json> \
  --done-prefix 'T64RDRAMSTOCK,DONE' \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v3 \
  --wait-lock 300 --session-limit 600
```

The ROM never requests a console reset or lock itself. The runner owns the SC64
session and capture teardown protocol. After capture, it dumps the uploaded ROM
from SC64 SDRAM offset 0 under the same lock and compares its SHA-256 before
writing `run_meta.json`.
