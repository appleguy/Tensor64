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
