# SC64 profiler console run

Only t64-probe-console runs this. **The old 4d450c6e867a bitstream is NOT summary-capable**, and the physical 4 KiB test on it produced records=5/loss=5. This branch requests schema 2 (control=5) for mode 0, so it requires the revised gateware, with owner/lead-authorized flash separately. **Do not flash, deploy or run this ROM against old gateware while assessing summary correctness.** Other modes retain the original raw-record behavior. From the Tensor64 worktree, build with `make -C benchmarks/n64/sc64_profiler_probe` when the new image is approved. All RTL tests are host-only. Ares cannot model this profiler; the host test is not console validation.

```
python3 benchmarks/n64/sc64_profiler_probe/capture.py --mode 4k --out /Volumes/NVM/Tensor64-Private/working/profiler-4k-NEW
python3 benchmarks/n64/sc64_profiler_probe/capture.py --mode 64k --out /Volumes/NVM/Tensor64-Private/working/profiler-64k-NEW
python3 benchmarks/n64/sc64_profiler_probe/capture.py --mode small --out /Volumes/NVM/Tensor64-Private/working/profiler-small-NEW
```

Use a fresh directory per run. The runner acquires the SC64 lock, uploads the selected equal-length ROM, saves its SHA-256, upload and raw USB logs, decodes JSONL, and parks via session teardown. `4k` is the default; `64k` is one 65536-byte DMA; `small` is eight 64-byte DMAs. Parameters are patched at ROM offset 0x200000 outside the boot checksum area; all three files are 0x220000 bytes. The payload begins at cart address 0x10210000. The profiler is armed only around the DMA(s); logging occurs after freeze.

Success requires `T64PROF,DONE`, at least one decoded read record in the payload address range, nonzero even byte count, ordered plausible timestamps and no failure flag. Tick units are 10 ns, and observed timestamps are shifted one tick by the registered tap. A PI DMA can split into several observed windows: each record is one window, not necessarily the full DMA. Four records maximum; check `loss`, `waits`, `failures`, byte totals and raw log. Loss means the four recorded windows do not describe the whole transfer; do not claim complete coverage. Status/arm errors, empty records, or incomplete logs are failures requiring investigation, not timing evidence. Decoder can be rerun as `python3 benchmarks/n64/sc64_profiler_probe/decode.py <guest_usb.log> > records.jsonl`.
