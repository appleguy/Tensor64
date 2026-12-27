# Image C SD completion in the chip bench

This optional simulation observes the list controller from a request to the register value visible to software. It uses the Image C variant of [SummerCart64](https://github.com/Polprzewodnikowy/SummerCart64), its existing SystemVerilog chip bench, card emulator, SDRAM checker and PI pin tasks. A stock upstream checkout lacks the project list controller and recorder. The input directory must contain the matching `rtl-e` and `sim/chip` sources. There is no cartridge access.

The generator uses [Verilator's input filter](https://verilator.org/guide/latest/exe_verilator.html#cmdoption-pipe-filter) to insert the observation task into the bench, expose the behavioral card busy duration, and name six equivalent modport expressions. Source files stay unchanged. The extension runs only with `+SDTAIL`. Use a build directory on persistent storage. Tested with Verilator 5.054.

```sh
python3 -B build.py "$FPGA" "$BUILD"
python3 -B calibrate.py "$SCAN_JSON"
(cd "$BUILD" && sh "$SOURCE/sweep.sh")
python3 -B analyze.py "$BUILD" "$SCAN_JSON" "$RETIRE_JSON" "$GATED_WATCH_JSON" > "$RESULT_JSON"
```

`SOURCE` is the absolute directory containing this README. For a split build, pass `--generate-only` and run `make -f Vtb_chip.mk -j4` on the execution host in the same build directory with the matching Verilator headers. The stock chip model may warn about missing `cic.mem` when the build directory is outside its original tree. The test starts its PI master directly and does not simulate console authentication or game boot.

The three JSON inputs are decoded observations from the same SD verifier. Use the 11-job scan as the only source of fitted timing. Set `SD_LAT` and `SD_NCR` to the emitted card clock counts if different from the sweep defaults. The dense terminal probes supply bounds. The two-window gated watch supplies a separate test for generalization. All three use 102 sectors, eight runs of 256 sectors, 230 sectors and 68 sectors per window.

## Interpreting the intervals

* Internal times are 100 MHz rising-edge indices, sampled on the falling edge. The recorder is armed for SD only, read through PI and checked against those edges up to a common time origin. A Type 5 change observes DAT, raw DMA and stopped clock state. It cannot independently time the collector, CMD12 response or HEAD.
* Wait for both DAT and raw DMA. Only the part of the collector drain after their maximum extends the critical path. Multi-block jobs also wait for the slower of the stop response and card release. The card model starts its busy counter when decoding CMD12. Adding the entire busy interval to the response would double-count time. A one-block CMD17 has no stop.
* The next two system clocks advance the internal head and then register status. A later CPU observation includes the delay to a legal poll. The hardware comparison uses 46.875 MHz Count and preserves each upper bound.
* The direct, shared and continuously reading PI arms check correct SDRAM and PI bytes. The PI stress arm reads a separate region. The 22-job control publishes a contiguous list into disjoint destinations. This isolates controller behavior from CPU work, delayed publication, reuse of one destination, and guest eligibility. The physical residuals include these differences. The fitted latency is an effective service parameter, insufficient to identify card internals.
* Run `python3 -B -m unittest codesign.event_sim.sc64_tail.test_analyze` from the repository root. Synthetic tests cover invalid completion, partial traces, timing alignment, the command overlap and the effective delay estimate.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.149
