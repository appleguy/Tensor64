# Stock RDRAM timing probe

This ROM measures the frozen v1 case set on an 8 MiB Expansion Pak console. It
disables VI, records raw CP0 Count windows and checksums, and verifies that the
captured RI, RDRAM, and PI DOM1 timing registers are unchanged. It does not write
RI or RDRAM timing registers.

The pre-run Count-tick bands are frozen in
`docs/research_notes/rdram_stock_timing_prediction_v1.json`. That file marks the
standalone cases as outside the token-level Tick simulator's supported input
domain. The verifier reports forecast misses separately from capture validity.

## Host build and strict verification

Build from committed source on canonical `main`:

```sh
python3 scripts/build_rdram_stock_timing_probe.py
```

The default output directory is
`/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1/`.
The build receipt pins the ROM, generated case list, prediction file, source
commit, and source digest. The build also checks that every allocated ELF
section ends below the capped 512 KiB heap boundary. It runs the host verifier
tests and does not access the console.

After the authorized physical runner has produced `usb_log.txt`, verify it with:

```sh
python3 benchmarks/n64/rdram_stock_timing_probe/verify_capture.py \
  --capture /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1/usb_log.txt \
  --build-dir /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1 \
  --prediction docs/research_notes/rdram_stock_timing_prediction_v1.json \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1/summary.json \
  --evidence-class MEASURED-PHYS
```

## Physical runner

Only `t64.n64-runner` should invoke the physical runner. The command shape is:

```sh
python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1/t64_rdram_stock_probe.z64 \
  --expect-sha <rom_sha256 from build_receipt.json> \
  --done-prefix 'T64RDRAMSTOCK,DONE' \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1 \
  --wait-lock 300 --session-limit 600
```

The ROM never requests a console reset or lock itself. The runner owns the SC64
session and capture teardown protocol.
