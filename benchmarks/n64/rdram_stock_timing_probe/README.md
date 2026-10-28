# Stock RDRAM timing probe

This ROM measures the frozen v1 case geometry on an 8 MiB Expansion Pak console.
Probe protocol v2 disables VI, records raw CP0 Count windows, captures raw
RDRAM register IDs 2/3/4/5/6/8/9, and uses order-sensitive CRC32 validation after
the timed CPU read windows. It verifies that RI, RDRAM, and PI DOM1 timing
registers are unchanged. It does not write RI or RDRAM timing registers.

The pre-run Count-tick bands are frozen in
`docs/research_notes/rdram_stock_timing_prediction_v1.json`. That file marks the
standalone cases as outside the token-level Tick simulator's supported input
domain. The analytic Count bands are not SIM-TICK. **Do not run this candidate
on the console yet.** Tick has no per-access RDRAM row, cache-fill, or standalone
PI/SP microbenchmark model. Supplying a CPU duration or replaying a measured
trace would be an input assumption, not a Tick forecast. The recommended boundary
is a separately calibrated RDRAM event resource with CPU cache-state and PI/SP
request events, followed by held-out physical validation and a frozen prediction.

## Stock-probe Tick preflight

For `T64RDRAMSTOCK,DONE`, the physical runner fails before `sc64_session` unless
the build receipt pins a committed, clean prediction whose latest commit is an
ancestor of the build commit and current `HEAD`. It also checks the prediction
hash, the adjacent `case_list.json` hash, and exact per-case coverage. A usable
freeze has `prediction_class: SIM-TICK-PHYS-CALIBRATED`,
`sim_tick.status: frozen`, the matching `case_list_sha256`, and a `case_predictions`
object keyed by all 33 case names. Each row names its family and slice, the
scored metric, and ordered positive `low`, `median`, and `high` values. The
strict verifier scores these case-specific bands after capture. The current
analytic v2 prediction has none of this Tick evidence and is intentionally
rejected. The host-only regression test verifies rejection before either the
live guard or SC64 session is reached.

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
honest 33-case SIM-TICK prediction today.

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

Minimum model work before preregistration:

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
   exists; symmetry from the read direction is only an analytic hypothesis.
   Generate and commit a per-case freeze only after all 33 cases have supported
   bounds and the capture-domain limits are stated.

## Host build and strict verification

Build from committed source on canonical `main`:

```sh
python3 scripts/build_rdram_stock_timing_probe.py
```

The default output directory is
`/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v2/`.
The build receipt pins the final ROM bytes and SHA-256, generated case list,
analytic prediction, source commit/digest, and physical runner digest. The build
checks that every allocated ELF section ends below the capped 512 KiB heap
boundary. It runs the host verifier tests and does not access the console.

After a future authorized physical run has produced `usb_log.txt` and
`run_meta.json`, verify it with:

```sh
python3 benchmarks/n64/rdram_stock_timing_probe/verify_capture.py \
  --capture /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v2/usb_log.txt \
  --run-meta /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v2/run_meta.json \
  --build-dir /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v2 \
  --prediction docs/research_notes/rdram_stock_timing_prediction_v1.json \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v2/summary.json
```

The verifier derives `MEASURED-PHYS` only from a complete runner record whose
candidate source commit, runner digest, build-receipt path/hash, final ROM hash
and size, upload log, SC64 SDRAM readback, and capture-log hash all match.
Without a run record, a structurally valid log is `UNBOUND`; callers cannot
select an evidence class.

## Physical runner

Only `t64.n64-runner` should invoke the physical runner. The command shape is:

```sh
python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v2/t64_rdram_stock_probe.z64 \
  --build-receipt /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v2/build_receipt.json \
  --expect-sha <rom_sha256 from build_receipt.json> \
  --done-prefix 'T64RDRAMSTOCK,DONE' \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v2 \
  --wait-lock 300 --session-limit 600
```

The ROM never requests a console reset or lock itself. The runner owns the SC64
session and capture teardown protocol. After capture, it dumps the uploaded ROM
from SC64 SDRAM offset 0 under the same lock and compares its SHA-256 before
writing `run_meta.json`. Slice 02 still forbids this physical run until a real
Tick prediction is committed before it.
