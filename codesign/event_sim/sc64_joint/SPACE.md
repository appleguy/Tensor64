# Image C resource and register-read experiments

These options are offline transforms of the original eight-word design. They do not change a source tree in place. `stock` leaves it alone, `short` retires offsets 0x3000–0x37FF and stops the recorder at 2,048 events, and `quiet` returns zero trace status while leaving list disarm intact. `quiet-short` combines the two. `decode` selects MCU read data using a registered one-hot address. `decode-short` combines that with the shorter buffer. For a dedicated profile without the trace writer, `quiet-decode` and `quiet-decode-short` add the same predecode to the 14 and 12 KiB recorder-free transforms. Add `--dq-pads` independently on both the PAR and model builds.

Use the project PAR-only worker and a fresh result tag. Run from this directory with `FIT` set to the workspace's Image C `fit-continuation.py`. The worker uses the pinned design and release inputs read-only, creates changed inputs and runs only through PAR. The start argument accepts 33 or 1. Either search has 32 entries, including skipped designs.

```sh
python3 -B capacity.py "$FIT" decode-short "$TAG" --start 33
```

On the build host use `python3 -IB - impl1` with `space_evidence.py` on standard input in the generated project directory. The result includes the selected placement, completed and skipped attempts, hierarchy and scored PI delay endpoints. Use the workspace's `read-route.py` for total resources and scored violations and `compare-route-io.py` for the unconstrained endpoint comparison against the release build. All three read reports. A successful route process can still yield negative slack.

## Chip models

Set `FPGA` to the project area containing `rtl-e` and `sim/chip`. Use a new native build directory for each variant and generate on the workstation as in [the standard run](README.md). Run the generated makefile and simulation on the build machine. Configure the tool scratch directory inside each build. The example assumes a version with recording enabled. Omit `+TRACE=1` in the two quiet variants. Capture the four outputs as `readback.log`, `recovery.log`, `both64.log` and `cancel.log` respectively.

```sh
TMPDIR="$BUILD" python3 -B build.py "$FPGA" "$BUILD" --generate-only --capacity decode-short
# In the generated build directory on the native build machine
TMPDIR="$PWD" make -f Vtb_chip.mk -j4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +READBACK
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +PAGES=300 +BUF=1 +TRACE=1
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +JOINT +MODE=3
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +SDL
```

For the quiet variants, run the recovery command with `+TRACE=0` and retain `+BUF=1`. The mock then tries to arm the absent recorder, confirms the zero response and tests that a former trace location remains writable. Use `+TRACE=1` for builds with a recorder.

Use `python3 -B space_evidence.py "$PARENT" --mock short decode-short --spi short decode-short` on sibling build directories. The reader checks completion and explicit success records, compares register samples including wrap and the pin digest, and uses the shared joint decoder. It emits JSON for the console tracking entry point. Report timing qualification independently of whether a data collection run finished.

The model uses mock MCU transactions and generated data. A model update is a sequence of transactions against simulated configuration memory. The bench does not supply the deployed CIC image or run actual MCU firmware. No hardware, package generator or programmer participates.

## SDRAM direction control

Add `--dq-pads` to the PAR and simulator invocations for the same option. This replaces the single registered SDRAM data-bus output enable with sixteen identically clocked bits and a separate tri-state expression per pad. It is independent of `--follow`. The no-continuation comparison uses `--capacity decode-short --dq-pads --replay` in the simulator and `decode-short "$TAG" --dq-pads --start 33` in the PAR command. The continuation comparison adds `--follow --list25` to both, plus `--return-study` in the simulator.

The register logic preserves active-high polarity, clock and the existing WRITE test. The simulator checks all bits against the registered SDRAM command on each falling core edge after startup. It cannot establish relative edge timing at the pads. Repeat the [variable traffic](TRAFFIC.md) and [live seam](CONTINUATION.md) studies for the respective controller. A Verilator pass does not show where the FPGA placed those registers.

Run [sdram_pins.py](sdram_pins.py) on the native build host, passing `name=path/to/impl1` arguments. The script reads only the existing MAP and TRACE reports. Inspect `dq_io` for all 16 pins and `groups` for the read, control and DQ output deadlines. Each group retains its scored count and errors along with the ten reported worst paths. Only the listed paths can be individually attributed. The single worst path for a DQ group can switch from enable to data across builds. Compare the group margins and the route details together.

## SD status and markers with PI detail disabled

The `state-decode` and `state-decode-short` profiles retain timestamp, explicit marker and SD status events. Control bit 1 selects the original 320 ns time unit. The joint-service guest uses [0x540b0000](../../../benchmarks/n64/sc64_joint_service/guest.c). A request to arm with bit 4 or 2 set requires PI detail. This profile rejects it by leaving capture off and setting lost. A `0x5400` control clears the rejection. Firmware must check status before using the buffer. The short build still retires the upper 2 KiB. An unsupported capture has no valid PI data.

Use `--capacity state-decode --dq-pads --replay` or the short equivalent on a fresh model. For recovery select `+PAGES=300 +BUF=1 +TRACE=1`. The [shared transform](capacity.py) uses the native rejected-arm checks, a short marker and elapsed-time capture, then a marker saturation test instead of the removed PI event storm. [space_evidence.py](space_evidence.py) verifies the active, full and index bits independently of the lost bit on saturation.

Build an unmodified reference with `--capacity stock --replay`. After all three models are built, set `JOINT` to the physical comparison input used by [TRAFFIC.md](TRAFFIC.md). Set `STOCK`, `FULL`, `SHORT` to the three absolute native build paths and `OUT` to a fresh results directory. From the repository root run the following.

```sh
P=codesign.event_sim.sc64_joint.state_trace
python3 -B -m "$P" "$JOINT" "$OUT" "$STOCK" "$FULL" "$SHORT" --run
python3 -B -m "$P" "$JOINT" "$OUT" "$STOCK" "$FULL" "$SHORT"
```

[state_trace.py](state_trace.py) pairs `+RAM_TRACE=0` with `+RAM_TRACE=11`. Both arms send the same number of control writes before TAIL. After the last PI and observed SD HEAD they close with the same marker, read status, disable capture and read back the recorded pairs of halfwords using PI. The recorder's SD nibble reports DAT error, stopped clock, DAT busy and receive DMA busy from high bit to low. Preserve zero-delta events when two edges fit in one timestamp interval. Each trace must match the reference. The off and on arms must also match on scored bus events before the readback. This is a model of the register protocol under synthetic data, without a guest CPU or a physical card.

### Q4-only b01 layer windows

Add `--ledger` to all three `--replay` builds above. Use the isolated A12 results under `ROOT/early/folded/slots/prep/carry/activation`. Set `ROOT` to the resource-limits directory. Run from the repository root.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.window_trace" "$ROOT" "$STOCK" "$FULL" "$SHORT"
python3 -B -m "$P.window_trace_score" "$ROOT" "$STOCK" "$FULL" "$SHORT" "$OUT"
```

The [window runner](window_trace.py) replays each of twelve layers independently after ring alignment. The fixture disarms and reads through PI after the last joined bytes. [Window scoring](window_trace_score.py) checks all bus events against the matched recorder-off control and every trace word against the release capture. Keep simultaneous DAT and DMA falls and zero-delta samples. In the joined estimate, retain the active windows exactly and substitute scheduled quiet gaps for repeated initializations. Assume a single initial marker, two per layer and a final step marker. The slow 320 ns time-only pad threshold is 8,176 ticks. The combined projection does not observe a continuously armed device.

### Continuous recording without rearming the ring

Use `--capacity stock --replay --ledger` and, in a second build, `--capacity state-window-decode-short --dq-pads --replay --ledger`. The latter is an offline option with the same short buffer, SD-only recorder, predecode and DQ selection. It changes the recorder start only on the exact control `0x544b`. That control reserves offsets 0x0800–0x2fff until the records are read. It conflicts with any CPU, MCU or USB user of those bytes. The ordinary `0x540b` still starts at 0x1000. End the trace with `0x5400` after reading the count and flags. Check the origin before accepting an extended capture. The release ignores this new mode bit.

Run [frame.py](frame.py) from the repository root using the same resource-limits root as the earlier Q4-only windows and two distinct absolute model paths. The test uses markers and a synthetic, static resident data set. It loads all of that data once before any TAIL, rejects overlapping writer and resident ranges and advances the live modulo-64 list. The card's effective service start is indexed by absolute stop count. No DUT state is reset between layers. The only resets between layers are local test counters.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.frame" "$ROOT" "$STOCK" "$WINDOW"
python3 -B -m "$P.frame_score" "$ROOT" "$STOCK" "$WINDOW" "$OUT"
```

[frame_score.py](frame_score.py) checks completed descriptor visibility, contiguous ACK and every simulated read against the generated source. It requires identical data-path observations in four runs and checks the complete capture against the ordered SD pin-state inputs. A full short capture must match the exact leading records. The final marker and full flag are independent of the lost flag. The capture interval spans returned status after arming through the last marker. Its per-layer markers add cycles. Unmodeled CPU and attention intervals between windows are represented as idle card and PI time. The bench does not execute the actual guest, load the deployed CIC image or exercise real USB.

### SD indication and service timing

```sh
python3 -B -m codesign.event_sim.sc64_joint.state_edges "$WINDOWS" "$FRAME" "$TAILS" "$OUT"
```

Use results from the independent Q4 layers, the unbroken Q4 frame and [paired attention frames](CONTINUATION.md). The [decoder](state_edges.py) uses fast-mode final-block edges, no continuation and no stopped clock. It consumes time-only entries between recorded states. A true same-cycle fall of both busy flags is a single change. Separate changes can share a 320 ns timestamp. Full frames also check the exact recorded sequence against the monitored input. The independent layers lack that monitor and use the original receive and collection strobes to infer the terminal edge. Lag fields are 100 MHz clocks after the last busy indication falls.

### Long SD timestamps in the upper 8 KiB

Use `state-time-decode-short --dq-pads` with PAR start 1 and the same capacity option and pads on the `--replay --ledger` build. Exercise the ordinary mock, cancel, recovery and joint modes as above. Then supply the two complete release controls from [frame.py](frame.py) and [landing_frame.py](landing_frame.py) as directories Q4 and LANDING.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.time_frame" "$ROOT" "$BUILD"
python3 -B -m "$P.time_frame" "$ROOT" "$BUILD" --score "$Q4" "$LANDING" "$OUT"
```

[time_frame.py](time_frame.py) checks both 0x540B and 0x548B against the corresponding release PI, list and SDRAM events. The latter uses 15-bit elapsed times in units of 320 ns and starts at byte 0x1004. The initial zero marker must return status 0x8804. On the 16-bit header, bit 15 tags a marker with unrestricted value. When clear, the value is either the low four SD bits or 0x0010 for time only. Add the low 15 header bits for both. A time pad becomes due at 32752 ticks. A full or lost indication invalidates claims past the last captured record. Read the final index and flags before disarming. Do not free or change any captured buffer bytes before reading the records. An older recorder ignores this selection bit and must be recognized by its different initial index.

### Signed readout and the first A12 step in one short buffer

Use `state-pack-decode-short --dq-pads` at PAR start 1. Select the same capacity and pad options on the `--replay --ledger --strips` build. Supply the unchanged [signed-handoff](TRAFFIC.md) build as `PRIOR`, including its native input files and unmarked controls. The isolated test and six full replays use the existing native build directory. The test compiles only the generated recorder and its [fixture](trace_pack_tb.sv).

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.pack_levels" "$FPGA" "$BUILD"
python3 -B -m "$P.pack_trace" "$ROOT" "$BUILD" "$PRIOR"
python3 -B -m "$P.pack_trace_score" "$ROOT" "$BUILD" "$PRIOR" "$OUT"
```

[The reducer](pack_trace_score.py) checks the bus with identical marker writes and recording off, ordinary and packed. It compares both the complete prefix and the ordered input states, then replays the returned demand statuses through the guest decision model. The unmarked controls quantify the change in elapsed time, including any shift in refresh phase. Use the first readout origin and FRETURN at the last closing layer marker as endpoints. The terminal marker, disarm and trace readback lie outside this interval.

* Request 0x54CB0000 including the initial zero marker. Require 0x8806. The ordinary 0x540B mode on this variant retains the paired layout and 0x8802 reply. Read final status before disarming with 0x5400. Verify 0x0800 after disarm. Keep the recording space reserved until readout finishes.
* Read halfwords from index 0x0804 to the saved 13-bit next index, exclusive. An odd count is valid. Full can assert at 0x17FF or 0x1800. Reserve two halfwords before starting a record to avoid a torn final pair. Treat full, lost, an incomplete marker sequence or a partial pair as invalid for a complete trace.
* Accumulate the low 13 bits of each header in 320 ns units. Preserve records with zero delta. Header bits 15 through 13 hold SD levels 0 through 3 directly. Type 4 uses the next halfword as a full marker and type 5 uses it as SD level 4 through 15. Type 6 has no payload and pads a silence of at least 8,176 ticks. Reject type 7.
* No PI or gap detail is available. The SD input is sampled as a level and can change more than once while the writer is busy. The lost bit alone cannot certify completeness. The replay uses a separate monitor. Keep MCU scratch, updates and other cart RAM writers out of the trace area.

### Loss indication around a short SD state

`state-pack-loss-decode-short` uses the same 0x54CB format. The pending marker still wins arbitration. If the SD level changes again before the previous state could be recorded, the opt-in mode sets bit 14. The same indication covers an overwritten pending marker or a timer wrap with a blocked writer. The mechanism reports dropped observations. It cannot reconstruct their timing or detect excursions shorter than a sampling clock. Full is independent. On a lost capture, lock or reset disables recording but may leave bit 14 set. Explicitly disarm with 0x5400 or start a fresh capture to clear it.

Use the packed procedure with the new capacity option. Repeat the level fixture with `--loss` to inject a collision and interrupt it by lock and reset. Compare the clean `events.json` to the first packed replay. The following isolated test compares the stock, packed and loss-aware writers using the original profiler source. It runs in a native simulator build directory and drives only the four-bit status input and simulated control and memory ports.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.pack_levels" "$FPGA" "$BUILD" --loss
python3 -B -m "$P.trace_pulse" "$FPGA" "$BUILD" > "$PULSE/pulses.json"
python3 -B -m "$P.sd_marker_timing" "$PULSE" "$PACKED" "$EDGES" > "$PROFILE/summary.json"
python3 -B -m "$P.sd_marker_bus" "$PROFILE" "$PACKED" "$FRAME" "$TAILS" > "$OUT/summary.json"
```

Supply the directories containing the [signed packed replay](pack_trace_score.py), [independent and continuous edge results](state_edges.py), Q4 frame and paired attention tails. [The timing join](sd_marker_timing.py) compares the two falling orders to the synthetic marker offsets. [PI occupancy](sd_marker_bus.py) checks whether a single serialized read already occupies every potentially conflicting marker strobe from the measured interval, with a clock on each side. An unresolved span only means the payload test was inconclusive. The fixture's deliberately aligned cases do not estimate a failure rate.

### First byte and list retirement

Select `state-phase-decode-short --dq-pads --address-plane` on the 100 MHz W8 list. Use both switches on PAR (start 1) and the simulator, adding `--replay --ledger --strips` on the simulator. Omit `--address-plane` on both for the conventional address control. [The address transform](../sc64_tail/address.svh) selects row and column inputs in parallel with command decode and keeps the output registers. It also compares all 15 address and bank bits against the original in simulation. Neither build enables continuation. It keeps 0x540B and 0x54CB. See [sd_phases.py](sd_phases.py) for the two read-only probes. The following commands use the folders from the signed handoff and packed tests. `REFERENCE` is the loss-aware six-run event directory. Use separate result folders for the short paired experiment and the complete signed interval.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.phase_levels" "$FPGA" "$BUILD"
python3 -B -m "$P.phase_trace" "$ROOT" "$BUILD" "$PRIOR"
python3 -B -m "$P.phase_trace" "$ROOT" "$BUILD" "$PRIOR" --part defer
python3 -B -m "$P.phase_trace_score" "$ROOT" "$BUILD" "$PAIR" --defer "$BUILD"
python3 -B -m "$P.phase_trace_score" "$ROOT" "$BUILD" "$OUT" --full "$PRIOR" "$REFERENCE"
python3 -B -m "$P.sd_phase_reader" --trial "$ROOT" "$PAIR" "$OUT"
```

Use the same executable for both short cases with the current generator. The historical delayed case used a separate generated build with the extra bench switch. The FPGA transform is identical. The base control uses `card.gap=4`. The intervention moves 16 card clocks from the initial delay to each later boundary and selects gap 20. Compare each command's DAT rise and fall, final SDRAM commit, HEAD, PI transfer timing, byte ACK and buffer minimum. A changed buffer minimum alone can occur with identical bus transactions.

| Arm including zero marker | Unit | Starting byte | Required first status |
|---|---:|---:|---:|
| 0x54E90000 | 10 ns | 0x1010 | 0x880A |
| 0x54EB0000 | 320 ns | 0x100C | 0x8808 |

Decode the existing packed types with two extensions. For type 7, bit 12 selects first byte (0) or retirement (1). The low 12 bits hold the delta. At 4,096 or more ticks, type 5 carries a 13-bit delta and a second word of 16 for first byte or 17 for retirement. Loss, full, markers, termination and buffer ownership follow 0x54CB. Refuse an unknown arm response. The scheme is designed for independent reads with no continuation. Arm during idle. A cancelled operation can have a first byte and no retirement.

[The decoder](phase_trace_score.py) uses the first RX FIFO write after DAT starts. In the fast four-bit receive model the accepted token precedes that write by four core clocks. This is conditional on the receive mode, clean FIFO and no stopped clocks. The retirement event is a change of the low HEAD bit in the registered status after an active list state, with the list still on. This recognizes 63 → 0. It excludes idle reinitialization and a disabled list. The decoder checks every record against direct taps at the corresponding FIFO write and internal HEAD. It also compares with each returned status and consumer transfer. Neither event substitutes for guest ownership checks.

[The standalone reader](sd_phase_reader.py) needs only a JSON object with integer `mode` (233 or 235), `initial_status` after arming with marker zero, `status` sampled before disarm, `raw` halfwords starting at the indicated byte, `sectors` in issue order and `markers` including zero and the final marker. Run `python3 -B -m codesign.event_sim.sc64_joint.sd_phase_reader --read "$CAPTURE"`. The trial option above uses actual program lengths, then compares recovered times against held-out internal events. Full or lost, clock stop, data error, an incomplete marker or a missing retirement invalidates this reduction. It assumes clean independent fast four-bit reads and markers only between commands.

All returned times use 100 MHz clocks. State 2 asserts DAT busy. State 3 adds DMA. From the first registered byte subtract four clocks to locate the accepted token. Subtract the DAT rise time from this point for `before`. Subtract the token time and `2 × (1042 × sectors − 1)` from DAT fall for `inside`. Subtract the later of the DAT and DMA falls from list retirement for `tail`. The first interval includes controller setup. The second aggregates all gaps and cannot locate a single stall. The last includes any outstanding collector work. The three quantities exclude polling time.

## Keeping the complete 14 KiB buffer while changing embedded RAM geometry

Both options begin at `decode`. The default SDRAM address and enables provide the control. The second placement for each uses `--address-plane --dq-pads` together on PAR and the model. Start PAR at 33. Keep the independent 8-word engine, complete PI recorder and default clock. Build the four mock logs as at the top of this file. Name the reference directory `full-mcu`. Put new builds alongside that directory and give each a distinct name.

`stage-decode` uses [a 512 × 16 shared staging RAM](stage.svh) with a single read and a single write per core clock. SPI and the memory DMA can access different words during the same command. The fixture drives conflicts directly with an independent halfword scoreboard. SPI reads take precedence over bus launch. Bus commits take precedence over a conflicting SPI write. Global reset discards an incomplete operation. Host software still needs exclusive access to each word it actively modifies.

`word-decode` keeps the original staging array. It uses [a full-word update](word_ram.svh) in the 512-word CPU memory. The first request clock reads the prior word, the registered ACK clock stores the selected byte lanes merged with the unchanged bytes. This relies on a stable request through ACK and the absence of an overlapping instruction fetch. The fixture drives all address and mask combinations and then runs the actual SERV core with a small fabricated program. Its instructions do not access peripheral registers.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.stage_test" "$FPGA" "$STAGE_BUILD"
python3 -B -m "$P.word_test" "$FPGA" "$WORD_BUILD"
python3 -B -m "$P.stage_test" "$FPGA" "$BUILD" --compare
# On the native PAR host
python3 -IB word_init.py "$IMPL" "$ORIGINAL_LOCAL_MEM"
```

Supply each model build as `BUILD` in turn. The compare step reads the four completed logs on the build filesystem and excludes the simulator footer. For `word-decode` also supply the native impl1 directory and the unmodified local memory input to [the initialization reader](word_init.py). It compares the synthesized 18-bit and 14-bit fields and the output connections with the source words and unused tail. It emits counts only. The whole-chip simulation does not load the deployed program. The initialization counts depend on the mapping and differ from the release's expected layout. Keep release qualification and firmware unchanged.

### Moving the PI flash reservation

`word-window-decode` is the full 14 KiB `word-decode` profile with [four flash window registers](pi_window.py). It keeps the original SDRAM address and DQ logic. The ALE_H edge still reserves flash for the cart. One register per decoded window and an OR at the arbiter replace the reduction ahead of the single register. Check all 65,536 upper addresses with the 16 combinations of the enable bits. The [fixture](pi_window_tb.sv) also holds and clears the reservation. Run on an existing model build with the same source directory as above.

```sh
python3 -B -m "$P.pi_window_test" "$FPGA" "$WINDOW_BUILD"
```

### Smaller buffer with the original PI and SD event types

`word-decode-short` adds only the full-width store to `decode-short`. `word-stage-decode-short` also shares the MCU staging block. Use `--dq-pads` on the model and native PAR, with no parallel address option for the initial comparison. Both profiles remove offsets 0x3000–0x37FF and keep 2,048 general event records. Use a directory name ending in `-short` beside the reference build named `dq-only-short` so the four-log comparison uses matching limits. Check the mapped initialization of every design that changes CPU memory, including those that fail timing.

### Checking actual signed transfers with a different memory layout

Use [the original signed readout and first decode](TRAFFIC.md) as `PRIOR`. Point `LIMITS` at the same resource-limits workspace. Keep the original generated inputs and unmarked logs there. Select the matching memory profile and pad flags on the new model. The following example checks the 14 KiB profile with parallel address selection and per-pin data enables. Use the project's build host to compile the generated makefile as above before invoking the replay.

```sh
TMPDIR="$BUILD" python3 -B build.py "$FPGA" "$BUILD" --generate-only \
    --capacity word-decode --address-plane --dq-pads --replay --ledger --strips
# After native compilation, from the repository root
python3 -B -m "$P.memory_replay" "$LIMITS" "$BUILD" "$PRIOR" "$OUT/replay.json"
```

The [runner](memory_replay.py) checks the original input text against the current signed schedule, reads those inputs in place and compares all output lines through `HANDOFF_OK`. Only the simulator footer is excluded. It invokes the signed handoff scorer again for both service profiles, with and without permanent fills. This tests the surrounding live PI, SD, list and memory logic. The trace stays disarmed. The synthetic local-CPU test and the native initialization check cover different parts of the system. None establishes a physical boot.

There are two distinct controls. Omit `+CAPTURE` entirely for the unmarked schedule above. Supplying `+CAPTURE=0` leaves the recorder off but performs the guest arm sequence and layer marker writes. Measure that separately with `--marked "$PACKED_BUILD"` after the output path, where `PACKED_BUILD` contains the earlier `pack_resident1_0.log` and `pack_resident6_0.log`. The [scorer](memory_replay.py) matches original SD descriptors and PI requests, prices the markers, and compares both filled runs against those marked controls. It keeps the two families of native logs separate.

### Avoiding read-output hold registers

At a CPU RAM store there is no simultaneous instruction fetch. On the acknowledgment edge the consumed write has no read response. In `word-adjacent-decode`, the unused output is allowed to change. Only on that edge, the read index flips bit zero so the RAM never reads and writes the same word. The merge still uses the first request's old word. The stored value and the next acknowledged load are checked independently. Run `word_test` with `--option word-adjacent-decode`. Supply the earlier `word-decode` implementation directory as an optional third argument to `word_init.py` to report its read-hold register count alongside the new count.

`word-bytes-decode` instead keeps the reference write enables on both edges. The unused read port is steered away on both. Use the same `word_test` option form. This fixture compares memory immediately after the first request as well as after ACK. The [MachXO2 memory guide, Table 7.8](https://www.latticesemi.com/api/document/download?id=39082#page=46) specifies independent read and write addresses and a high/low swap for 18-bit read data. The number of physical blocks depends on mapper inference. Compare both experiments at full buffer depth with `--address-plane --dq-pads` and PAR start 33. These are independent offline profiles. Neither changes the installed memory image.

### What happens at an interrupted store

[The reset bench](word_reset_tb.sv) runs the existing SERV controller with a generated five-instruction program and an original-array reference. Assert the core reset on the first sampled store request, the acknowledgment edge or the following edge, with all seven store masks used by the core. An instruction restart and data preservation are separate checks. These tests keep the system clock running. They do not model a physical PLL excursion, an N64 console reset or power loss.

The `word-pending-decode` option registers address, mask and write data when the local memory sees a fresh request. [The pending write](word_pending.svh) survives synchronous core reset and drains on the next clock. A simultaneous first fetch is held until the normal instruction address reaches the read port. Test the long pulse and one-clock pulse separately. For one-clock pulses, also store into the first word of the generated program and check the returning fetch. The fixture stops that case at the fetch, before executing the replaced word.

```sh
python3 -B -m "$P.word_reset" "$FPGA" "$BUILD"
python3 -B -m "$P.word_reset" "$FPGA" "$BUILD" --pending
python3 -B -m "$P.word_test" "$FPGA" "$BUILD" --option word-pending-decode
```

The first command exercises the two ACK-only variants and the original-edge byte control. The other two commands cover the common pending implementation. Build `word-pending-decode` with `--address-plane --dq-pads` at 14 KiB, and `word-pending-decode-short` with `--dq-pads` at 12 KiB. Both native searches start at 33. Include `--replay --ledger --strips` for the bench and run both the four standard controls and the unmarked signed comparison on the resulting executable. The initialization reader understands the two full-word blocks and the four byte blocks. Its output counts cannot replace release qualification.

### Byte writes with two explicit local RAMs

[The paired primitives](word_pair.py) map the 512 × 32 CPU memory onto two PDPW8KC blocks in 18-bit mode. Each enabled 9-bit lane carries one byte. The write port uses the original bus enables and timing. The unused read port selects an adjacent word during the write. This option uses neither the ACK-only merge nor the saved-request register. On a native build the worker translates the existing local program into 64 INITVAL parameters before mapping. [The checker](word_init.py) examines the resulting native netlist, including all connected output and byte-input lanes and program padding. The different property count is incompatible with the current package checker. Use native PAR and behavioral simulation only.

Use separate native directories for the CPU tests, PAR and each chip model. Run these commands from the repository root with the variables in the preceding sections.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.word_reset" "$FPGA" "$CPU_BUILD" --pair
python3 -B -m "$P.word_test" "$FPGA" "$CPU_BUILD" --option word-pair-decode
python3 -B -m "$P.build" "$FPGA" "$BUILD" --generate-only \
    --capacity word-pair-decode --address-plane --dq-pads --replay --ledger --strips

# After the chip build and four standard chip controls
python3 -B -m "$P.stage_test" "$FPGA" "$BUILD" --compare --pair
python3 -B -m "$P.memory_replay" "$LIMITS" "$BUILD" "$PRIOR" "$OUT/replay.json" --pair
```

For 12 KiB substitute `word-pair-decode-short`, with a build directory ending in `-short`. The 14 and 12 KiB references are the existing `full-mcu` and `dq-only-short` siblings. Native PAR takes the same option and routing flags as the chip build. For the original address selection leave out `--address-plane`. Omitting `--dq-pads` keeps the original shared output enable. Run `word_init.py` with the native implementation directory, original program file and hold-register reference implementation as its three arguments.

A mock chip comparison with `--pair` requires exactly the known missing-program warning on the first line of the control. The model with explicit primitives does not load a local program file. Every remaining line up to the simulator footer must match. The reset tests use synthetic local instructions, and the native initialization check is separate. No simulation here runs the release CIC program.

### Independent primitive check

```sh
python3 -B -m codesign.event_sim.sc64_joint.word_vendor "$CPU_BUILD"
```

[The vendor test](word_vendor.py) feeds the four original MachXO2 models in the installed Diamond image to native Icarus over standard input. Run from the repository root with a dedicated existing native build directory. No local program or firmware image is loaded. [The independent oracle](word_vendor_tb.sv) tests all addresses, masks, synchronous reads, writes on a single clock and neighboring reads. This tests primitive behavior separately from the simplified reset fixture and from physical timing.

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
