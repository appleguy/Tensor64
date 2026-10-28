# Stock RDRAM probe host build

## Candidate

- Prediction freeze: `24c7e05f` (`docs/research_notes/rdram_stock_timing_prediction_v1.json`). It records prior physical evidence separately from new analytic Count-tick bands and marks standalone Tick simulation as not applicable.
- Probe implementation: `a1a13346`.
- Build ID: `a1a133469-5ee3404485c2`.
- ROM: `/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1/t64_rdram_stock_probe.z64`.
- ROM SHA-256: `334097882fc23be15bc46c800b6dc2dc22145c0067b510e303c2a97791d5a719`.
- Build receipt: `/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1/build_receipt.json`.
- The NVM private path resolves to `/Volumes/Vault/Agentic/Tensor64` on this host; the receipt records that resolved path for the same ROM hash.

The build contains 33 deterministic shuffled cases with seven repetitions: row hit/miss, cached fill, uncached sequential read/write, PI-to-RDRAM, SP RDRAM-to-DMEM, SP DMEM-to-RDRAM, and one cached hot-loop control. All four 2 MiB slices map to selectors 0/2/4/6 and expected decoded IDs 0/2/4/4. Runtime checks cap the heap below physical `0x80000`, require the stack in the top 128 KiB, and the ELF check found the highest allocated section end at `0x26470`, below the 512 KiB heap limit.

The ROM blanks VI before the first timed case and checks it before every case. It records raw CP0 Count start/end/delta, bytes, checksums and status. It reads RI, per-slice RDRAM timing registers and PI DOM1 before/after; any timing change, new RI error status, DMA timeout, map mismatch, or VI readback failure fails the run. The firmware does not write RI or RDRAM timing registers. No console or SC64 lock was used for this build.

## Host evidence

- `python3 -m unittest -v benchmarks/n64/rdram_stock_timing_probe/test_verify_capture.py` — six verifier tests passed, including synthetic acceptance and rejection of altered checksums, registers, RI error status, VI checks, and DONE CRC.
- `python3 scripts/build_rdram_stock_timing_probe.py` — exit 0; clean committed source, 33 cases, seven repetitions, ELF layout check passed. The build receipt records `dirty_sources=false` and `physical_run_performed=false`.
- Strict CLI integration accepted a synthetic 33-case capture against this receipt, ROM hash, case-list digest, and PI payload. That result is `SYNTHETIC`, not physical evidence.

The verifier reports Count ticks and bytes as primary measurements. Nominal MB/s is labeled uncalibrated. The token-level Tick simulator does not support these standalone microbenchmarks; its v1 result is explicitly not applicable.

## Next physical command

Only the authorized N64 runner should run this command under the SC64 session manager:

```sh
python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1/t64_rdram_stock_probe.z64 \
  --expect-sha 334097882fc23be15bc46c800b6dc2dc22145c0067b510e303c2a97791d5a719 \
  --done-prefix 'T64RDRAMSTOCK,DONE' \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1 \
  --wait-lock 300 --session-limit 600 \
  --purpose 'H stock RDRAM VI-off baseline'
```

The runner writes `usb_log.txt`; validate it with:

```sh
python3 benchmarks/n64/rdram_stock_timing_probe/verify_capture.py \
  --capture /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1/usb_log.txt \
  --build-dir /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v1 \
  --prediction docs/research_notes/rdram_stock_timing_prediction_v1.json \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/captures/v1/summary.json \
  --evidence-class MEASURED-PHYS
```

## Capability still needed

The host-preparation outcome is complete. A physical console run by `t64-n64-runner` is still pending. No new physical timing result or external Count-time calibration exists yet, and the standalone Tick simulator cannot forecast these case shapes.
