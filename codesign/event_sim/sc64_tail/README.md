# Image C SD completion in the chip bench

This optional simulation observes the list controller from a request to the register value visible to software. It uses the Image C variant of [SummerCart64](https://github.com/Polprzewodnikowy/SummerCart64), its existing SystemVerilog chip bench, card emulator, SDRAM checker and PI pin tasks. A stock upstream checkout lacks the project list controller and recorder. The input directory must contain the matching `rtl-e` and `sim/chip` sources. There is no cartridge access.

The generator uses [Verilator's input filter](https://verilator.org/guide/latest/exe_verilator.html#cmdoption-pipe-filter) to insert the observation task into the bench, expose the behavioral card busy duration, and name six equivalent modport expressions. Source files stay unchanged. Select the retirement sweep with `+SDTAIL` or the guest with `+GUEST=profile.txt`. Use a build directory on persistent storage. Tested with Verilator 5.054.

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

## Single-slot PI master

Use the same executable for this sweep. The inputs are the two-window gated control, a serial versus lookahead run on two active windows, and optional Type 5 captures. Only the control supplies simulated CPU spans. In the two active scenarios the second control window supplies service for both experts. The analysis reads the actual active-window cases only for scoring.

```sh
python3 -B profile_guest.py "$GATED_JSON" > "$BUILD/gated.txt"
python3 -B profile_guest.py "$GATED_JSON" --repeat-second > "$BUILD/both.txt"
(cd "$BUILD" && sh "$SOURCE/guest.sh")
python3 -B analyze_guest.py "$BUILD" "$GATED_JSON" "$ACTIVE_JSON" \
  --watch "$GATED_WATCH_JSON" --active-watch "$ACTIVE_WATCH_JSON" > "$GUEST_RESULT"
python3 -B -m unittest codesign.event_sim.sc64_tail.test_guest
```

Run the final unit test from the repository root. The other commands run here. Set `TMPDIR` to a persistent build location before compiling. Log the decoded comparison with the shared console tracking entry point.

1. The master writes actual descriptors and advances TAIL through the PI pins. It reads the list status at legal poll points, including idle polls. It consumes only released bands. It checks every PI halfword against the behavioral card and verifies the final second-window SDRAM contents. The decoder independently checks the observation intervals against the chip's registered status times.
2. The master launches at most one next-band fragment at a time, within a 128 KiB page. A poll follows the later of the current compute deadline and the PI end. The new expert starts after the current one drains. The master publishes B's first six jobs after observed HEAD 9 and 1,382 sectors acknowledged, then the remaining five after all of A is acknowledged. `+TAIL_AT` adds a lower bound on that last publication in 10 ns ticks relative to the first descriptor setup. An outer dispatch can occur later.
3. The card, list, collector, SDRAM, register path, PI transactions and recorder run concurrently. The chip bench models the external card and SDRAM. It does not execute MIPS or RSP instructions. Independent elapsed service replaces CPU and RSP work, a fixed PI pause replaces scanout, and scheduling overhead is parameterized. A delay or gap sweep measures sensitivity to those assumptions. A shift in the observed HEAD can come entirely from the next legal poll.
4. The seven runs cover the original gated profile, the two active-window policies, two delayed publications and two PI pause controls. The reported elapsed time ends at the last compute deadline. Simulated time after the terminal for trace dumping or final verification is excluded. The prior `+SDTAIL` controls still require the original full set of arms.

## Delayed publication

Use a separate build directory for the active pair. Estimate idle turn, active dispatch and poll costs from the undelayed paired watch. Use the median observed DAT interval at each of the 22 positions to set an optional per-command card delay. The two profiles exercise a common card delay and a position-dependent delay, respectively. Both keep the original guest and idle poll rules. The late arm tests whether effective service transfers to a restart after idle.

```sh
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" --prepare
(cd "$BUILD" && sh "$SOURCE/publication.sh")
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" > "$FORECAST_JSON"
```

The experiment uses 0, 3,750,000 and 4,218,750 Count as lower bounds for the final five descriptors. A later eligible dispatch determines the actual publication. The indexed input is valid for this particular extent order. It cannot identify SD internals or extrapolate to arbitrary sectors. The fitter never reads the delayed comparison. Both suites leave the original controller and the physical card untouched.

## Carry across the expert boundary

Prepare two independent profiles from the active watch and the undelayed arms of the tail experiment. Run this in a fresh chip build directory with the same master.

```sh
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" --bridge "$TAIL_JSON" --prepare
(cd "$BUILD" && sh "$SOURCE/bridge.sh")
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" --bridge "$TAIL_JSON" > "$FORECAST_JSON"
python3 -B publication.py "$FORECAST_JSON" "$BUILD" --score "$MEASURED_JSON"
```

With `+BRIDGE` the master may launch B's first 52,224 bytes over A's last compute when every A byte has been acknowledged and observed HEAD has reached 12. The B loop then skips that fill. The same poll follows the join. If HEAD is still 11, B follows the normal path. The model uses a measured fixed compute window and has no RDRAM contention model. Check the time to B readiness separately from the complete pair, since moving a poll may also move later launches.

The score command works with either study. It returns hardware minus prediction, with separate differences relative to the matching control. Each observed HEAD and each raw close interval remain available for diagnosis.

## One extra release check during compute

When the ordinary band 33 launch decision sees HEAD below 15, `+MID_TILE=6` advances the card while the CPU consumes six of 24 tiles. The guest pauses that compute for a single status read and launches band 34 only on success. The next regular poll follows the join. The decoder charges the observation once inside the CPU span and hides PI only under the work remaining after the read.

```sh
python3 -B publication.py "$BRIDGE_JSON" "$BUILD" --mid "$TAIL_JSON" --prepare
(cd "$BUILD" && sh "$SOURCE/mid.sh")
python3 -B publication.py "$BRIDGE_JSON" "$BUILD" --mid "$TAIL_JSON" > "$MID_FORECAST"
python3 -B publication.py "$MID_FORECAST" "$BUILD" --score "$MID_MEASURED"
```

Use the two earlier bridge cases for the primary profile and the two early-publication cases as a sensitivity. Both replay the same cross-expert policy. Tile 0 is the unmodified control. Only tile 6 is compared to the measured intervention. Tiles 1, 3, 9, 12 and 18 illustrate the trade between checking before release and leaving a transfer outstanding after the last tile. The model divides compute uniformly among tiles and adds only the pin read and normal poll cost. Additional branch, cache and contention costs remain unpriced.

## Four cold experts on one staging window

`+QUAD` repeats the two input windows, CPU spans and card service vector. A single ring publishes 44 jobs. Each subsequent expert can replace the first 1,382 sectors once the previous expert has acknowledged those PI bytes and reached local HEAD 9. The final five jobs require all 2,448 sectors acknowledged. `+BARRIER` holds the third expert until band 56 and posts its eleven jobs together. Neither schedule carries PI across an expert boundary.

```sh
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" --quad "$TAIL_JSON" --prepare
(cd "$BUILD" && sh "$SOURCE/quad.sh")
python3 -B publication.py "$ACTIVE_WATCH_JSON" "$BUILD" --quad "$TAIL_JSON" > "$QUAD_FORECAST"
python3 -B publication.py "$QUAD_FORECAST" "$BUILD" --score "$QUAD_MEASURED"
```

The primary profile uses the earlier paired recorder study. The early-release profile is a sensitivity. The guest leaves the recorder off for these longer spans. Internal simulated DAT, DMA and status edges allow the decoder to compare the gap before expert C with the end of D. Only guest timestamps can be compared directly to a recorder-off hardware run. Repeating two service vectors cannot predict card variation or the effects of placing four different payloads in RDRAM.

For the full recorder experiment, prepare a separate build with the same input command. Run `SLOW_TRACE=1 sh "$SOURCE/quad.sh"` in that build and use the same quad analysis. This selects Image C control 0x0b. The prescaler divides elapsed time by 32 while the capture logic continues to compare the SD state every system clock. The analyzer pairs each ordered change with its internal clock, including changes sharing a timestamp. One common phase must fit the entire trace. A gap or duration reported by the console has up to one 320 ns bin of uncertainty before guest marker alignment.

Use the same `--score` command with a saved slow prediction and the corresponding eight-case capture. It pairs the recorded runs within each block and reports raw closure, guest observation and shifted inter-job gaps. A positive advance means the chain got there earlier. The recorder-off arms measure intrusion separately.

## Adjacent CMD18 experiment

Use a separate build directory for the optional controller changes. The normal simulation and installed Image C have no continuation bit. The third JSON input is the matched 256/128/64-sector center experiment with ordinary stage, post and poll costs excluded from the DAT comparison.

```sh
python3 -B build.py --continuation "$FPGA" "$BUILD"
python3 -B continuation.py "$ACTIVE_WATCH_JSON" "$TAIL_JSON" "$RESTART_JSON" "$BUILD" --prepare
(cd "$BUILD" && sh "$SOURCE/follow.sh")
python3 -B continuation.py "$ACTIVE_WATCH_JSON" "$TAIL_JSON" "$RESTART_JSON" "$BUILD" > "$RESULT"
```

The simulation filter enables a hint in SD_DAT bit 12. During S_WAIT the idle ring read port checks a published multi-sector successor and compares the full 33-bit end LBA. A match can hold the clock at the block boundary. The old job still drains the DMA and collector, checks errors and retires before the new destination is enabled. The next job continues without CMD12 or a new CMD18. An unpublished, late, wrapped, single-block or nonadjacent successor takes the normal stop path. The directed tests exercise zero-gap starts, a bad CRC in each position, reset, NMI and a missing data block. The model assumes block-addressed media and well-formed list entries from this guest.

Mode 0 keeps ordinary stops. Mode 1 joins pairs of consecutive 256-sector descriptors. Mode 2 joins the eight middle descriptors. Mode 3 permits every in-window join. No mode continues across expert boundaries. Retain 0%, 50% or 100% of each original fitted delay after a continuation. The extra `split` mode 2 result subtracts the measured extra DAT time per added command when two 128s replace one 256, bounded by each descriptor's available delay. It extrapolates beyond the longest measured command. Neither the card's long-stream timing nor physical timing closure is established by this bench. Price wall from the replayed schedule with its new HEAD reads and PI launches.

For the placement experiment add `--address-plane` to the `build.py --continuation` invocation. This computes SDRAM address inputs alongside the command logic and drives the original output registers on the same clock. The Verilator bench checks bank and address pins against the command decoder on every non-reset clock, including no-ops and precharge. The default build leaves Image C unchanged. The simulation cannot establish placement, timing closure or external setup and hold.

### Four independently timed expert windows

The optional full-chain sweep uses all 44 service intervals from the recorded chain controls, all 112 consumer spans and four gate spans from each unrecorded serial and tiled schedule, and the same split-command measurements. Run it in its own continuation build directory.

```sh
python3 -B build.py --continuation --address-plane "$FPGA" "$BUILD"
python3 -B continuation.py "$CHAIN_WATCH_JSON" "$CHAIN_TILE_JSON" "$RESTART_JSON" "$BUILD" --full-chain --prepare
(cd "$BUILD" && sh "$SOURCE/follow.sh" --full-chain)
python3 -B continuation.py "$CHAIN_WATCH_JSON" "$CHAIN_TILE_JSON" "$RESTART_JSON" "$BUILD" --full-chain --compare-trace "$CHAIN_TILE_WATCH_JSON" > "$RESULT"
```

Both profiles overlap the first eligible PI fragment with the current band. Serial and tile describe the SP launch order inside that band. Only the card, cart and bus logic determines simulated transfer and retirement times. The unrecorded measurements supply CPU work, dispatch and poll costs. Their residuals describe calibration quality. The optional recorder file enters only when scoring the ordinary-stop baseline, and its on and off cases stay separate. Positive residuals mean the console observed a later event or longer interval. Each final raw interval includes the uncertainty in aligning PI markers to the guest clock.

The continuation results are conditional. Changing an SD gap can change the next eligible PI launch. The model holds each measured CPU span fixed, including any contention in that observation. It cannot infer the behavior of a particular card during an unmeasured continuous read. The original paired-profile invocation continues to repeat its two measured windows.

## Concurrent independent SD and dense output reads

Use the ordinary Image C build. Supply the four-window chain trace and the separate lean, retimed 64-band dense control. The first three observed SD windows supply effective card service. Both retimed passes supply per-band CPU spans and checkpoint times. The pin master recomputes every PI duration, hit, join, status read and recorder edge. The first blocking wait is replaced by the actual pin duration plus a 20 Count ACK estimate.

```sh
python3 -B mixed.py "$CHAIN_WATCH_JSON" "$PERIOD_LEAN_JSON" "$BUILD" --prepare
(cd "$BUILD" && sh "$SOURCE/mixed.sh")
python3 -B mixed.py "$CHAIN_WATCH_JSON" "$PERIOD_LEAN_JSON" "$BUILD" > "$RESULT_JSON"
python3 -B -m unittest codesign.event_sim.sc64_tail.test_mixed
```

For separate hosts, pass `-` as the last argument in place of the build directory and stream serial then overlap logs at 450, 350 and 650 ns, in order. These are fixed pauses after every 128 bytes. The modeled N64 drives AD and RD independently of the cartridge. A missed pin deadline is a data error. The model does not predict a console-side slowdown from display or SP contention. The reference clocks issue 33 jobs in one publication and use three separate scratch destinations. Serial polls until the last job finishes before starting PI. Overlap starts PI immediately after publication and issues no status reads until all dense work completes. The output head does not consume the SD payload. Any elapsed time saved demonstrates the opportunity for independent work only.

To score a frozen run and diagnose host timing, take the two serial controls from the same binary. Only those controls supply the new dense costs and SD service intervals. The overlap arms enter at scoring time. The diagnostic uses the original 450 ns pause and keeps its output separate from the forecast.

```sh
python3 -B mixed.py "$CHAIN_WATCH_JSON" "$PERIOD_LEAN_JSON" "$BUILD" --serial-control "$MIXED_JSON" --prepare
(cd "$BUILD" && ./Vtb_chip +MIXED=controls.txt +LIMIT=50000000 +PI_GAP=450 +DIGEST=control_diagnostic.digest >control_diagnostic.log)
python3 -B mixed.py "$CHAIN_WATCH_JSON" "$PERIOD_LEAN_JSON" "$BUILD" --serial-control "$MIXED_JSON" --score "$RESULT_JSON"
```

### Does bank placement help the shared bus?

Use the **same** mixed profile and pin-driven PI master. This optional Verilator filter counts the actual SDRAM commands. It has no path to synthesis or to a cartridge. Its control uses Image C as installed in the study. The `park` alternate retains rows indexed by bank, selects a single bank on SD precharge, and preserves the original all-bank refresh and PI conflict handling. [LiteDRAM's bank machines](https://github.com/enjoy-digital/litedram/blob/master/litedram/core/bankmachine.py) illustrate the more general approach. Here there is still only one bidirectional data bus. The filter never schedules a poll or a PI read from a hidden chip signal.

```sh
python3 -B build.py "$FPGA" "$BUILD" --generate-only --row-study
(cd "$BUILD" && make -f Vtb_chip.mk -j4)
for ns in 0 350 450 650; do
    (cd "$BUILD" && POLICIES="stock park" sh "$SOURCE/rows.sh" "$PROFILE" "$ns" separate same)
done
(cd "$BUILD" && POLICIES="stock park" sh "$SOURCE/rows.sh" "$PROFILE" 450 shifted)
python3 -B row_report.py "$BUILD"
```

Set `PROFILE` to the absolute path of `controls.txt` from the serial-control command above. The gap is a pause in ns between 128-byte PI groups. Zero is stress only. The 64 bands begin at cart offset 0x80000. The first SD destination is 0x02000000 for separate banks, 0x00800000 in the same bank, and 0x02000200 for a one-sector shift. PI payload and SD writes stay disjoint in all three.

Try `POLICIES="wide both"` only as a **negative test**. These variants use all 16 halfwords in the existing collector for one 32-byte visit and keep the 12-word PI grant threshold. The original experiment failed the PI data check for both on the first fragment at 450 ns. The shell returns failure and retains the logs. The report assigns no elapsed time to a data failure.

The 450 ns control and the separate-bank open-row variant both took 16,616,684 clocks despite 409,420 vs 43,729 activations. The 1,024-byte SD receive FIFO peaked at 52 vs 49 bytes. The PI master imposes the external read cadence, so a missed deadline produces incorrect data. Only an exposed delay, such as card backpressure or later observation, can increase valid wall time here. This is a timing sensitivity in a behavioral chip bench. It does not establish device timing margin, available FPGA gates, or application speedup.

## Interruption and stock access

Use a continuation build with the address plane enabled. With separate generation and compile hosts, exclude the generation host's Verilator dependency list from Make on the compile host. The C++ dependencies there still apply.

```sh
(cd "$BUILD" && ./Vtb_chip +SAFE_TEST +FOLLOW=4 +LIMIT=16000000 +DIGEST=safe.digest >safe.log)
(cd "$BUILD" && ./Vtb_chip +FOLLOW_TEST +FOLLOW=4 +FOLLOW_TIMEOUT +LIMIT=60000000 +DIGEST=directed.digest >directed.log)
cat "$BUILD/safe.log" "$BUILD/directed.log" | python3 -B recovery.py
```

The bench asserts reset, NMI or the configuration lock while the card clock pauses. It also holds reset low for 1 ms with the cartridge running. After each intervention it verifies a firmware CMD17, the bootloader mapping selected by NMI, a stock PI SDRAM read and a separate explicit rearm. The simulated reset pin cannot test analog rail decay or a failure of the USB or configuration hardware.

## Four-expert SD command boundaries

Build the normal Image C bench. Use the recorded serial/tile comparison as the control and the six-arm hybrid/compact/aligned comparison as the second input. The two alternatives have ten descriptors per window. They differ at the first 204-sector band boundary. Each layout keeps the same 2,448 sectors, host profile and PI cuts.

```sh
python3 -B partition.py "$BUILD" "$CHAIN_TILE_WATCH_JSON" "$PARTITION_JSON" --prepare
(cd "$BUILD" && sh -s) < partition.sh
python3 -B partition.py "$BUILD" "$CHAIN_TILE_WATCH_JSON" "$PARTITION_JSON" > "$RESULT"
```

The shared runs spread each hybrid descriptor's payload time uniformly and charge 14,500 Count per command. Forward runs use each layout's first-pass DAT durations. Both score against the reverse passes. The PI master reads actual simulated HEAD and enforces prefix and full-window acknowledgement before overwriting cart data. With separate hosts, use `--stream` for six complete logs in shell execution order. These comparisons test timing transfer on repeated source bytes. They do not predict the service of arbitrary cards or file locations.

## Predicting fixed-size interior reads

The first descriptor has K sectors. The eight middle descriptors each have 256 sectors, and the last one has 400−K. For the four-expert schedule the first six descriptors of a new window require at least K+1,280 sectors retired in the previous one. K204 here differs from the historical aligned case with 255-sector reads.

```sh
python3 -B phase_chain.py "$BUILD" "$CHAIN_TILE_WATCH_JSON" "$PARTITION_JSON" "$ISOLATED_PHASE_JSON" --prepare
(cd "$BUILD" && sh -s) < phase_chain.sh
python3 -B phase_chain.py "$BUILD" "$CHAIN_TILE_WATCH_JSON" "$PARTITION_JSON" "$ISOLATED_PHASE_JSON" > "$RESULT"
```

The default model adds each isolated change relative to K144 to the recorded active K144 service for the matching descriptor. The optional `--direct` argument on all three calls uses absolute isolated service. These forecasts need no four-expert K160, K176 or K204 observations. A PI read is the simulated CPU's only source of list progress.

After the measured sweep, run `python3 -B phase_chain.py --score "$SHIFT_FORECAST" "$DIRECT_FORECAST" "$CHAIN_PHASE_JSON"`. The score uses measured minus predicted Count. It keeps both marker limits for raw close, reverses those limits for post-close observation lag and lists the added and missed prefix IDs in each repeat. A zero count error can still conceal a different launch set.

## Continuing reads at compact boundaries

With the `--continuation` build, compare K144 and K160 while retaining the same logical ten-job windows. The source of service timings is the recorded 40-job case for each K. These are conditional chip replays. The physical card has only been measured through 256 sectors per command.

```sh
python3 -B phase_follow.py "$BUILD" "$CHAIN_PHASE_JSON" --prepare
(cd "$BUILD" && sh "$SOURCE/phase_follow.sh")
python3 -B phase_follow.py "$BUILD" "$CHAIN_PHASE_JSON"
python3 -B phase_follow.py "$BUILD" "$CHAIN_PHASE_JSON" --split "$SPLIT_JSON" --prepare
(cd "$BUILD" && sh "$SOURCE/phase_follow.sh" --split)
python3 -B phase_follow.py "$BUILD" "$CHAIN_PHASE_JSON" --split "$SPLIT_JSON"
```

Policy 0 issues a command per job. Policy 1 pairs interior jobs, 2 carries the middle eight, and 3 attempts every internal handoff. The second pass uses the excess of two matched DAT spans over one 256-sector span to price the incoming interior job. Zero is the minimum modeled startup latency. The score reports clipping by position. The chip still supplies all stop and retirement costs. This extrapolation does not measure service beyond 256 sectors.

During a carried read, a Type 5 trace includes a clock hold. In the SD-only bench the earliest next record follows two 16-bit requests and their acknowledgements. A one-tick transition can be delayed while those writes finish. The decoder checks the captured level order and shared prescaler phase separately from the underlying pin times. This model assumes no conflicting BRAM traffic during the transition.

## Prior compute transfer to the compact guest

In a continuation-enabled bench build, use three independent receipts. The recorded K144 arm supplies card service per descriptor, the unrecorded K144 arm supplies the host schedule, and the 64-band dense resident test supplies a per-tile cost difference and one 1,536-byte upload. The 1,024-byte down upload uses two thirds of that cost. This assumes proportional cost and leaves existing input writebacks inside measured work. A sensitivity halves only the per-tile benefit.

```sh
python3 -B resident_chain.py BUILD CARD.json BALANCE.json DENSE.json --prepare
(cd BUILD && sh /path/to/resident_chain.sh)
python3 -B resident_chain.py BUILD CARD.json BALANCE.json DENSE.json
```

For separate simulation and analysis hosts use `--stream` with the three complete logs in tile, half, resident order. The chip uses ordinary command boundaries in each case. Consumer and gate times are inputs. Publication, polls, overlapping PI, card completion and actual launch decisions are simulated. No future guest timestamps enter the forecast.

Score against an unrecorded K144 ABBA capture. Keep the prior card, polling and dispatch parameters, replacing only 112 local consumer and four gate durations for the diagnostic replay. Each preload is already in a parent duration.

```sh
python3 -B resident_score.py BUILD FORECAST.json OBSERVED.json --prepare
(cd BUILD && sh /path/to/resident_chain.sh --score)
python3 -B resident_score.py BUILD FORECAST.json OBSERVED.json
```

Score residuals are hardware minus chip. Paired residuals are the error in the saving, control minus resident. Positive means that hardware saved more. The observed final HEAD includes poll delay. Only the simulated side has raw card times here.

### Transfer from six isolated file regions

Use the same continuation-capable chip with ordinary stops. The isolated sweep supplies ten DAT pulse lengths per source and partition. The controller, guest master and PI pins generate the publications, gaps, polls and transfers. Reuse the unrecorded consumer profile for the two ABAB runs and its tiled profile for both CDEF runs. Actual CDEF compute cost is unknown at prediction time.

```sh
python3 -B window_service.py "$BUILD" "$PRIOR" "$ISOLATED" "$COMPUTE" --prepare
(cd "$BUILD" && sh /path/to/resident_chain.sh --windows)
python3 -B window_service.py "$BUILD" "$PRIOR" "$ISOLATED" "$COMPUTE" > "$FORECAST"
python3 -B window_service.py "$BUILD" "$PRIOR" "$ISOLATED" "$COMPUTE" --score "$FORECAST" "$WATCH" abab --control "$BUILD"
python3 -B window_service.py "$BUILD" "$PRIOR" "$ISOLATED" "$COMPUTE" --score "$FORECAST" "$DISTINCT" cdef
```

Use the resident chain forecast for PRIOR, the six-window phase capture for ISOLATED, and the unrecorded K144 tile/resident comparison for COMPUTE. WATCH is its paired recorder capture and DISTINCT is the CDEF chain. For ABAB, the optional control reads the older observed-tile and observed-resident logs from the preceding comparison. This keeps compute fixed when measuring the effect of substituting a new service table. ABAB is diagnostic. Save the forecast before consuming any CDEF result. Preserve raw clock bounds separately from guest read delay.

## Distinct-window diagnostic

After scoring the forecast, exchange just the observed DAT durations, just the 112 consumer and four gate intervals, then both. The model still chooses every poll, transfer and publication. For K160 the first read after the preceding band's last transfer controls whether the next fragment can overlap. Compare its interval with the raw close bracket. The read after the consumer cannot authorize a launch in that consumer.

```sh
python3 -B window_diagnostics.py "$BUILD" "$FORECAST" "$COMPUTE" "$DISTINCT" --prepare
(cd "$BUILD" && sh /path/to/resident_chain.sh --distinct)
python3 -B window_diagnostics.py "$BUILD" "$FORECAST" "$COMPUTE" "$DISTINCT"
```

## Transfer of a previous compute profile

Use the preceding six-window forecast for FORECAST and the earlier recorded A/B run with the same reducer address for PHASE. This retrospective comparison tests a matched partition, a pooled K144/K160 mean and a fixed K144 profile. Only consumer and gate durations enter the simulated processor. Those intervals can already include contention. The controller still decides when work is ready. Keep the resulting prediction separate from the target trace until scoring.

```sh
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --prepare
(cd "$BUILD" && sh /path/to/resident_chain.sh --transfer)
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" > "$PREDICTION"
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --score "$PREDICTION" "$DISTINCT"
```

For a second retrospective test, calibrate K160 with K144 on the same C/D/E/F inputs and vice versa. Replace only activation gate times, only consumer occupancy or both. Every other duration and the execution policy stay fixed. The two predictions share calibration data with the opposite outcomes, so the resulting contrast is diagnostic.

```sh
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --opposite "$DISTINCT" --prepare
(cd "$BUILD" && sh /path/to/resident_chain.sh --opposite)
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --opposite "$DISTINCT" > "$CROSS"
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --score "$CROSS" "$DISTINCT"
```

The late-gate sensitivity varies only the activation after band 99. Four symmetric increments and the signed A/B mean shift apply to the opposite-partition controls above. The response reports the wall change and the remaining change after subtracting the direct gate increment once.

```sh
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --opposite "$DISTINCT" --gate-sweep --prepare
(cd "$BUILD" && sh /path/to/resident_chain.sh --late-gate)
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --opposite "$DISTINCT" --gate-sweep > "$GATES"
python3 -B window_compute.py "$BUILD" "$FORECAST" "$PHASE" --score "$GATES" "$DISTINCT" --baseline "$CROSS"
```

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.149, .166, .173, .177, .181, .185, .189, .195, .208, .229, .237, .239, .248, .259, .266, .283, .311, .314, .316 and .317
