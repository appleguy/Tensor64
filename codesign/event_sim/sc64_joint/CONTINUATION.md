# Native four-rank service and CMD18 continuation

Use the original Image C `rtl-e` tree and the existing sc64_tail filter. The joint bench composes the MCU register predecode, the optional shorter buffer and the compact continuation study in memory. No installed image, release package, flash script or firmware source is changed.

## Build

Run from the repository root. Set `FPGA` to the workspace with `rtl-e` and `sim/chip`, `B` to a fresh build directory visible on the native build machine and `P` to this package.

```sh
P=codesign/event_sim/sc64_joint
mkdir "$B"
TMPDIR="$B" python3 -B "$P/build.py" "$FPGA" "$B" --generate-only --capacity decode --replay --follow --ledger
# On the native build machine in B
TMPDIR="$PWD" make -f Vtb_chip.mk -j4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +SAFE_TEST +FOLLOW=4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +FOLLOW_TEST +FOLLOW_TIMEOUT +FOLLOW=4
```

Use `decode-short` for the 12 KiB study. Use `--follow` with `capacity.py` and the existing workspace PAR driver to evaluate the same compact SD logic and SDRAM address plane. See [SPACE.md](SPACE.md) for provenance, native placement options, SPI, cancellation and mock recovery controls. The follow option is elaborated in the fixture. Its default runtime mode leaves the descriptor hint clear.

## Run and reduce

`ORIGINAL` is the original [traffic](TRAFFIC.md) events.json, `TRACE` is the native b01 solver trace, and `CASES` and `LAYERS` are fresh evidence directories. Register each console run with the project's tracking entry point. The native runner uses two workers, preserves a complete log and rejects changed input to an existing case.

```sh
export PYTHONPATH=.
python3 -B -m codesign.event_sim.sc64_joint.chains "$B" "$ORIGINAL" "$CASES" --run
python3 -B -m codesign.event_sim.sc64_joint.chains "$B" "$ORIGINAL" "$CASES"
python3 -B -m codesign.event_sim.sc64_joint.ledger "$TRACE" "$B" "$LAYERS" --run
python3 -B -m codesign.event_sim.sc64_joint.ledger "$TRACE" "$B" "$LAYERS"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_ledger codesign.event_sim.sc64_joint.test_traffic
```

The single-rank matrix runs with or without a warm prefix, including the exact page seam, the rank D tail recut, and a two-prefix control with a one-sector discontinuity. `+FOLLOW=4` requests every boundary. The RTL independently checks publication, contiguity, high-half overflow and multiblock eligibility. `+RETAIN_PCT` prices an inherited latency at each actual handoff. The stop counter alone can no longer address this schedule. Read the relative descriptor ordinal instead.

For the ledger, select layers and modes on both invocations with e.g. `--layers 0 1 6 --modes off free half paid`. Add `--match "$LAYERS/events.json"` to compare selected observations against a control during reduction. The default bank is `single`. The original b01 solver trace uses logical release. The single-rank matrix tests the D recut. For the newer A12 exporter use the paired driver below.

## Replay paired earlier publication on A12

Set `ADVANCE` to the paired trace from Sim's A12 advance exporter and `PAIRS` to a fresh evidence directory. Use the same 14 KiB ledger build. The planner is selected explicitly because the exporter's old key still ends in `d-complete`.

```sh
export PYTHONPATH=.
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.advance" "$ADVANCE" "$B" "$PAIRS" --run
python3 -B -m "$P.advance" "$ADVANCE" "$B" "$PAIRS"
python3 -B -m unittest "$P.test_ledger"
```

[advance.py](advance.py) selects layer 2 at the best whole position and layer 0 at the worst whole position for each resident donor. These witnesses are selected cases. Compare each advanced schedule with the original schedule of that same layer. The default three command modes leave continuation off, remove inherited startup latency or retain all of it. Compare job prices, ring position, source and destination, PI pieces and reader fences before issuing anything. Keep the guest's recorded carries. Separate rank D's first decoded RX byte, first SDRAM write, prior job's last decoded byte, and actual TAIL completion. A changed guest join can come from different idle polling or carry opportunities even with no detectable queue starvation.

The `LRX` field is the first `rx_write` byte seen on a falling core edge. It excludes the card's physical start token. `LIDLE` counts each original wait group's iterations, including zero. When a status result already satisfies the next wait, the fixture still pays any standalone gate or consumer and the transition into it. The remaining transition into idle and its status samples may then disappear. For a wait that runs, preserve the original total gap through the first poll. Use the `--prior` option of `ledger` with an earlier events.json to identify changes and test that changed records had intervening work. This compares the old recorded fields while permitting the new observations. To compare two new runs use `--match`, which checks every observed field.

## Test a rank-boundary handoff

Set `A` to the paired A12 advance trace, `T` to the rank-order A12 prices-trace.json and `TABLE` to its table.json. Build a ledger fixture at or after `03d63dbc6`. The default modes price separate commands and 100%, 50% or 0% retained startup.

```sh
export PYTHONPATH=.
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.rank_order" "$A" "$T" "$TABLE" "$B" "$RANK" --run
python3 -B -m "$P.rank_order" "$A" "$T" "$TABLE" "$B" "$RANK"
```

[rank_order.py](rank_order.py) decodes the base-five depth index with two bits per logical rank, validates the exported serving permutation and checks that reordering preserves SD ranges, PI file cuts, route keys and the post-join suffix. On the layer with a cross-rank adjacency it adds a third schedule. Only one request bit in the descriptor changes. The host passes `+BREAK_AFTER=j` for the original predecessor ordinal when continuation is otherwise enabled. This does not force a hardware decision. The reducer requires all preceding SD records to match and exactly one lost continuation. The lookup arm pays the selector once, outside the traced interval. CPU arithmetic and output placement remain assumptions.

## Issue the actual early list during projection reads

Use a ledger fixture at or after `8f41971cc` and set `ROOT` to the existing resource-limits tree with A12 control prices, retained owners, folded forecasts, and fixed and wide4 traces under early/folded/priced. Use the 14 KiB build and a fresh output directory. The normal command path is selected with the continuation hint clear.

```sh
export PYTHONPATH=.
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.prefetch" "$ROOT" "$B" "$OUT" --run
python3 -B -m "$P.prefetch" "$ROOT" "$B" "$OUT"
```

[prefetch.py](prefetch.py) reconstructs b01 step 1 from the shared `wide_issue`, bank-pricing and native export functions. It checks every reconstructed layer against the saved expert interval and cursor. It uses the Q/K/V/O addresses in `v6_projection.parts`, verifies each length and offset against the published projection spans, and omits the first Q band when the trace already moved it outside the layer. It keeps the given issue, work and join envelopes. The actual wire can extend a join. The paired quiet arm removes these projection transfers and keeps the same planned output HEAD sampling time. Both pay the list publication, controller and preparation delays.

`+EARLY=n` permits the additional initial publication. Body transfers use rank 4 and cannot contribute bytes to expert ACK. For the expert fragments, prefix flag 1 initializes only a previously resident source. Flag 2 means that the current early list must write the data on SDRAM before it can be consumed. Flag 0 denotes a demand destination. Every early destination starts with inverted data. A complete status observation through all n jobs gates the first demand post and all expert PI. No individual early completion releases a prefix. Layer zero is common to both forecasts and counted once in the raw records. Summary totals include it in each policy.

To compare the aligned and fused policy, keep the original log location and use a fresh result directory. Rebuild the reader from the same b01 turn for each policy. The paired extension checks the common first layer, issues only the additional mixed and quiet layers, and uses all matching logs in the reduction.

```sh
python3 -B -m "$P.prefetch" "$ROOT" "$B" "$EXTENDED" --aligned --run
python3 -B -m "$P.prefetch" "$ROOT" "$B" "$EXTENDED" --aligned
```

This requires the fold-and-fuse traces under early/folded/fuse. The pair shifts the first staged destination by 34 sectors and moves the job cuts to 222 and 225 sectors where the previous pair used 256 and 191. The comparison requires the same union of early source sectors, demand jobs and prices, reader cuts, seven demand publication fences, final expert bytes and ACKs. A physical PI boundary or unobserved early list still prevents combination.

The early card stimulus converts each donor endpoint interval including gaps into an effective startup delay using the sector law above. The match is not independent validation of absolute card timing. Compare each early hardware HEAD with its paired quiet control, the first planned and actual status reads, and the earliest consumer join. A sum over these windows excludes other decoder work. No prediction, model arithmetic or firmware binary runs in this fixture.

## What is replayed

The demand-only ledger starts with its prefix bytes resident. The prefetch study executes the supplied early fills first. Dummy CMD17s bring the real six-bit ring to the correct start slot before the modeled time origin. File sectors are relative to a hypothetical continuous packed file. A deterministic card pattern, driven through the DAT pins, is checked independently on DQ and AD. The original card and SDRAM behavioral models still supply the electrical abstraction. No MCU binary, CIC program or guest instructions execute here.

The compiler recomputes each descriptor, PI piece and byte ownership fence from the shared V6C planner. The bus master keeps trace order and models guest work in elapsed time. Every publication uses actual ring writes and TAIL. Polls use both PI status halfwords. Each PI call joins at the later of its wire return plus modeled join cost and its original work envelope. A synchronous transfer has only a service envelope, so its precise LEN edge is unknown. The byte ACK advances only through joined pieces with no gap. Both the RTL fixture and Python reducer check each writer fence independently.

The fixed control retains all scheduled idle reads. The off, free, half and paid modes replay the same wait groups with a fresh decision after each status read. Any missing HEAD at a later operation forces catch-up reads. The original consumer order, gaps outside eliminated idle reads, recorded carries, warm owners and post order remain fixed. This means that service improvements can be hidden or exposed differently by a scheduler that makes new decisions. A sum of times to final joined PI excludes later computation, early loads, prefill and controller costs.

Report 100 MHz ticks relative to each layer's start. The donor's DAT bracket sets an effective delay per command. Subtract 22,030 ns and 20,940 ns per subsequent sector from the elapsed bracket, then round to a 20 ns card clock. This imports the solver's effective command law, including its uncertainty. A single-rank intervention uses 17,508 clocks for all descriptors. Neither experiment measures a real card.

## Isolate the SD receive edge

Use the same build procedure with `--capacity decode --replay --follow --return-study` for the original RX enable. Add `--sample25` only for the one-tick-later 25 MHz RX_WAIT/RX experiment. With PAR, add `--follow --sample25` to the `decode` study. Keep a fresh build directory per compiled variant. The original eight halfword SDRAM visits, clock targets, command path and TX sampling are unchanged.

Run [pinpaths.py](pinpaths.py) on the native host with `name=path/to/sc64_impl1.twr` operands. Include a `full-chain=...` operand for the original 14 KiB compact continuation route. Save stdout to `$PATHS` on the analysis host. The reader distinguishes pad enable from data by the last arc and counts each MAXDELAY preference once. Its delay maxima lack board-level constraints. The reader of the DAT experiments takes that reference route's clock output and input setup, and a 14 ns example card delay for illustrative arithmetic.

Run the binary in its native build directory. The optional flags below are separate interventions. Use a fresh log directory `$LOG` for each pair of arms and an absolute path for it.

```sh
set -C
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +RETURNS +FOLLOW=0 > "$LOG/off.log"
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +RETURNS +FOLLOW=4 > "$LOG/on.log"
# In the analysis checkout
PYTHONPATH=. python3 -B -m codesign.event_sim.sc64_joint.return_study "$LOG" "$PATHS"
```

The default schedule has 16 cases per hint arm, two contiguous 111-sector jobs per case, and four or zero idle card clocks. The delays are **total digital return times**, including the 8 ns model delay. A data-dependent pair of delays uses the low bit of the whole outgoing DAT nibble as selector. It does not simulate individual lane skew or metastability.

- Add `+WINDOW` to both commands for a matched-LBA edge capture. This records 96 core samples at the first hold, and compares every DQ write to the next destination. Use the same reducer.
- Add both `+WINDOW +RX25` for direct 25 MHz reads. Append `--rx25` to the reducer. The 25 MHz grid brackets both 20 and 30 ns and checks a steady-state stored sample against the SD rising edge.
- For recovery, omit WINDOW and RX25. Run the pair twice in one log directory, adding `+RETRY=3` and then `+RETRY=2`. Use log names `off3.log`, `on3.log`, `off2.log` and `on2.log`. Append `--retry` to the reducer. Each primary run is at 50 MHz. The mode selects the retry clock. The test observes idle, clears and disarms the list, reissues only unretired jobs, preserves the delayed drive and reads back both destinations over PI only after successful retirement.

A rejected descriptor may already have written bad data. The expected negative control has a sticky error, a stationary retirement boundary and zero bad bytes in the retired prefix. A raw write or a DMA acknowledgment does not release ownership. The clock change here is an explicit mock MCU operation. This fixture does not implement that policy in firmware.

```sh
PYTHONPATH=. python3 -B -m unittest codesign.event_sim.sc64_joint.test_return codesign.event_sim.sc64_joint.test_space
```

## Limit the timing change to shared lists

Use `--list25` in place of `--sample25` for both the simulator and PAR-only driver. This latches the selection at DAT read start. A normal MCU command or a nonsharing list retains the original sample. Keep `--return-study` on the simulator. For retry logs, add `+STOPFIRST` to each invocation and `--stop-first` to the retry reducer to check that SD clock is off before each selection and restore. This models the controller's SPI clock setter, with a test-only host deciding when to retry.

Run the 25 MHz abort test in a compiled `--list25` directory. Keep the existing 50 MHz disarm controls as a separate run. For the new control, the reducer expects one observation per shared read, locked MCU read and nonsharing rearm, in that order.

```sh
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +FOLLOW=4 +SAFE_TEST +SAFE25 > "$LOG/safe25.log"
# In the analysis checkout
PYTHONPATH=. python3 -B -m codesign.event_sim.sc64_joint.return_study "$LOG" "$PATHS" --safe25
```

### Separate projection traffic from status and transfer time

Run [projection_control.py](projection_control.py) against the expanded mixed and quiet records. Use a new output path. This schedules the same resident PI requests from their original first issue tick, postponing the initial list until the final resident join. It keeps the original post-to-poll budget after that delayed publication. Only the projection interval in each delayed run is a matched control. The delayed list, subsequent observed HEAD and ultimate expert ACK ensure that the control still completes. Their absolute completion time has no performance interpretation.

```sh
python3 -B -m "$P.projection_control" "$ROOT" "$B" "$EXTENDED/events.json" "$DEFERRED" --run
python3 -B -m "$P.projection_control" "$ROOT" "$B" "$EXTENDED/events.json" "$DEFERRED"
```

The independent demand breakdown uses the original mixed records. Count every tick from the start of the first demand publication through the last joined expert byte. `outside_wire` is the interval inside the PI issue-to-join window before launch and after the last strobe, including any simulated work. `other` includes mandatory gaps and the non-skippable part of idle groups. `wait` is the remaining part of those groups. `catchup` includes the inter-read gap before each extra poll. `sample` includes the regularly scheduled reads. Each layer must sum exactly to its measured span. All durations use 100 MHz ticks.

### Combine the staging change with adjacent CMD18 reads

Use the same 14 KiB model and the same expanded observations. [staging_carry.py](staging_carry.py) checks the existing off logs, then runs three continuation settings on both mixed schedules. It runs the common first layer once per setting and excludes quiet controls. Both demand and early transfers use the same retained fraction of the respective effective successor charge. The output separates handoffs by list. The first demand publication must still wait until all early jobs have been observed. File-sector adjacency is assumed here. A real producer would use card-sector addresses.

```sh
python3 -B -m "$P.staging_carry" "$ROOT" "$B" "$EXTENDED/events.json" "$CARRY" --run
python3 -B -m "$P.staging_carry" "$ROOT" "$B" "$EXTENDED/events.json" "$CARRY"
```

For each setting, subtract wide4 from aligned and fused, then subtract the same difference with hints off. A positive interaction means less benefit from the software change when continuation is enabled. A negative value means more. Read `delta_joined` relative to that policy's own off control. Use only a single pair of matched endpoints for a combined saving.

## Observe a split PI transfer during a failed SD read

Build with `--capacity decode --replay --follow --return-study --list25`. In the project checkout, run the shared driver on the native build. Set `$B` to its absolute build path. To compare the shorter buffer set `$SHORT` to a second build with `decode-short` in place of `decode`. Use a fresh path for the reference JSON. The repeat report contains only differing cases and all aggregate metrics. For an original-timing control, retain the same 14 KiB buffer and omit `--list25`. Run the same `--run` command on that build, then require the observed 25 MHz aperture using `--sample-ns 20` when reducing. The control still includes predecode and the same compact continuation code.

```sh
export PYTHONPATH=.
P=codesign.event_sim.sc64_joint.seam
python3 -B -m "$P" "$B" --run
python3 -B -m "$P" "$B" > "$REFERENCE"
python3 -B -m "$P" "$SHORT" --run
python3 -B -m "$P" "$SHORT" --match "$REFERENCE"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_seam
```

[seam.py](seam.py) builds two fills from the stable213 plan and runs 17 fixed cases. The actual address cuts are retained. Their pairing, synthetic physical contiguity, request order and 17,508-clock per-command charge are experimental controls. The card drive can be delayed for all reads or split by DAT0 from the second job onward. The extra delay persists across any retry. `SEAMTRY.pi_writes` counts SDRAM writes during a PI read burst. `SEAMSD.dma` and `commit` are last DMA ACK and last write, `head` is retirement, and `poll` and `visible` bound the successful read of HEAD. A negative observation was absent. `SEAMPI.ack` advances only after an entire PI piece has returned. It is a bus completion proxy, without a guest-side join. The new attempt's raw HEAD is local to the republished list. The normalized `seen` and `retired` fields include retained work. A second failure stays in error without consuming a speculative suffix.

## Fixed-address 611-sector A12 witness

Use the original release RTL without any continuation logic. The generator preserves the existing simulator's named-wire substitution, supplies card delays by stop number and restricts the ledger to the unhinted modes. Keep `B` distinct from a continuation build. With `ROOT` the resource-limits directory and `OUT` a fresh results directory, run from the repository root.

```sh
P=codesign/event_sim/sc64_joint
mkdir "$B"
TMPDIR="$B" python3 -B "$P/build.py" "$FPGA" "$B" --generate-only --capacity stock --replay --ledger
# Build on the native machine in B as above. Back in the repository run
python3 -B -m codesign.event_sim.sc64_joint.staged "$ROOT" "$B"
python3 -B -m codesign.event_sim.sc64_joint.staged_score "$ROOT" "$B" "$OUT"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_ledger
```

[staged.py](staged.py) reconstructs the two `early/folded/slots` schedules and their `first` successors. `ready666` and `ready722` are `finish12` and `finish13`. `legacy666` restores the previous A–C HEAD requirements on the same first 666-sector endpoint. D already used a physical boundary there. One initial layer is shared. Keep the original demand polling interval. Launch successive early reads at 2,694 Count from start to start, charging 350 Count apiece. Poll the actual status register until all eight entries are observed.

[staged_score.py](staged_score.py) traces the two early descriptors at offsets 111 and 367, the first two demand descriptors, and PI pieces around byte 312,832. The log’s relative HEAD counts completed jobs from the layer's early cursor. Add that cursor to recover the absolute count, then mask to six bits for the hardware register. ACK counts a contiguous prefix per expert. No clock measured here is a physical cartridge time.

### Conditional continuation across the longer early fill

Use the predecode plus follow ledger fixture described above. Set `SLOTS` to the stock 636 result, `B` to the native build directory for the follow variant and `OUT` to a new result directory.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.staged_hints" "$ROOT" "$B" "$SLOTS/events.json" "$OUT" --run
python3 -B -m "$P.staged_hints" "$ROOT" "$B" "$SLOTS/events.json" "$OUT"
```

[staged_hints.py](staged_hints.py) requires the unhinted events to match the stock export. At each retained startup fraction, compare demand-only and all eligible joins under the same price, first on early-list observation and then on the last joined PI. File-sector adjacency is an explicit assumption.

### Single-publication 164-sector experiment

Use the same stock binary. Set `SLOTS` to the preceding result directory and `OUT` to a fresh directory.

```sh
python3 -B -m codesign.event_sim.sc64_joint.coalesce "$ROOT" "$B"
python3 -B -m codesign.event_sim.sc64_joint.coalesce_score "$ROOT" "$B" "$SLOTS/events.json" "$OUT"
```

[coalesce.py](coalesce.py) only removes a HEAD when it has no consumer, the two jobs belong to one publication, their sources and destinations are consecutive, and the entire command fits. Recompute all later ring positions, HEADs and TAILs. Keep all previous ACK gates, PI requests and host budgets. A–C may merge 25 and 139 sectors. D's 25 and 252 exceed the limit. The input contains file sectors, so a real guest must first resolve a contiguous card extent. `tariff` applies the existing first-job byte-price adjustment. `matched` holds summed modeled DAT time to within half a latency clock. `wire` keeps only the first job's startup and ordinary per-sector costs. These isolate transport behavior and do not reprice host publication or wrap costs. The [scorer](coalesce_score.py) checks completed status and contiguous ACK against the unmodified stage611 observations.

### Recover the first unretired job

Build a fresh stock ledger binary as above. The card model already supports single-use CRC, no-response and missing-data faults. Set `SLOTS` to the stock A12 comparison and `MERGED` to the preceding 164-sector result. Run these on the new binary with a fresh `OUT`.

```sh
python3 -B -m codesign.event_sim.sc64_joint.repair "$ROOT" "$B"
python3 -B -m codesign.event_sim.sc64_joint.repair_score "$ROOT" "$B" "$SLOTS/events.json" "$MERGED/events.json" "$OUT"
```

[repair.svh](repair.svh) keeps the card model, original RTL and all failed memory writes live. The stimulus waits for the preceding CMD12 before arming a missing-data sector. The preceding multiblock transaction could otherwise present that LBA while its stop command is being sent. Only returned status permits a retry. After error and idle, restart the shared list, check raw HEAD and TAIL zero, then republish the failing job and any remaining submitted jobs. The first new slot is zero. The normalized count adds the number of successful old jobs to the new HEAD. Keep acknowledged PI bytes and retain later publication fences. [repair_score.py](repair_score.py) compares each full no-fault log with its earlier reference and reports wasted writes separately from successful visits. A second error fails the experiment. Reissuing a whole failed job is an offline guest intervention. No implemented recovery policy in a deployed guest is inferred.

### Activation readiness and matched V6AD

Use the stock eight-word ledger binary from the 636 comparison. Set `ROOT` to the resource-limits evidence root. Use distinct new output directories for `READY`, `GATE` and `HOT`. Run from the repository as above.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.prep" "$ROOT" "$B"
python3 -B -m "$P.prep_score" "$ROOT" "$B" "$READY"
python3 -B -m "$P.prep_probe" "$ROOT" "$B"
python3 -B -m "$P.prep_score" "$ROOT" "$B" "$GATE" --control "$READY/events.json"
python3 -B -m "$P.activation" "$ROOT" "$B"
python3 -B -m "$P.activation_score" "$ROOT" "$B" "$HOT"
```

[prep.py](prep.py) replays the A12 b01 posted and eager inputs against the original PI and SD byte sequence. Ordinary preparation stays in the mandatory part of the next wait group. [prep_probe.py](prep_probe.py) inserts only the gate-to-read entry and ordinary status read on pending first-down pieces. Serial prep and the downstream transitions stay fixed. [prep_score.py](prep_score.py) checks each actual prior ACK, returned status and idle decision. These two reports include the first TAIL publication in their absolute times.

[activation.py](activation.py) uses [the paired guest planner](../v6_early_slates.py) with the measured V6AD component panel. Issue, activation, wire, and join brackets share one PI. The fixture closes ACK after both the nominal join and actual last beat plus join cost. [activation_score.py](activation_score.py) compares all regenerated inputs to the paired A12 traces under `early/folded/slots/prep/carry/activation/paired` and checks each planned branch against returned pin status. A disagreement invalidates the fixed branch replay. The runner coalesces only identical rendered fixtures within the same layer. The scorer checks all of them. Use `tail_to_end` for comparison to the earlier continuation windows.

### Demand idle timing and shape isolation

Use the stock fixture and the preceding matched `HOT` results. `OUT` is a fresh directory.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.idle_spacing" "$ROOT" "$B"
python3 -B -m "$P.idle_score" "$ROOT" "$B" "$HOT" "$OUT"
```

[idle_spacing.py](idle_spacing.py) subtracts only the change in the explicit guest pause from the first and repeated demand waits. The initial early-list cadence, actual status read widths, mandatory gates, preparation and PI ownership stay fixed. [idle_score.py](idle_score.py) matches the separately exported Q4-only and Q6-only stimuli to their corresponding checked or serial layer before using a common log. Reuse requires equality of all rendered fixture inputs and actual branch decisions. Count extra status traffic and time through the final joined byte, including delays downstream.

### Matched demand endpoints after the Q4 gate check

Run on the same stock fixture with the previous prep logs and `HOT` archive. The [input builder](active_cut.py) regenerates each A12 b01 calendar from the isolated frame and verifies equal addresses between the two resident profiles. It changes only the first demand split for the Q4-only guest, using the physical HEAD guard at 666 and 722. The [reducer](active_cut_score.py) accounts for re-used identical stimuli by fixture and reports both actual and planned wait iterations. Its PI and HEAD deltas use 100 MHz ticks. The guest plans and their margins use 46.875 MHz Count.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.active_cut" "$ROOT" "$B"
python3 -B -m "$P.active_cut_score" "$ROOT" "$B" "$HOT" "$OUT"
```

### Paired attention and shortened temporary prefixes

Use the stock eight-word [continuous fixture](SPACE.md) with the release recorder and no continuation. Supply the same resource-limits root and an unused output directory with the parent build already compiled. The generator reads the archived attention plans in `attention/append/budget/replay/tails`. Only the bounded native simulations run on the build host.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.budget_frame" "$ROOT" "$B"
python3 -B -m "$P.budget_frame_score" "$ROOT" "$B" "$OUT"
```

[budget_frame.py](budget_frame.py) resolves each early 188 or 244 sector job against the original donor endpoint. A scheduled preparation after a miss requires the first HEAD to be pending. [budget_frame_score.py](budget_frame_score.py) checks both the 25-sector and 81-sector returns at the 636 checkpoint, actual PI provenance and ACK, all gate decisions and the complete PI-read recorder. It checks a prior ordinary status read when that read already authorizes an activation. The `step` field includes modeled quiet work and first publications, with fixture markers removed. `exposed` subtracts normalization from the raw early wait. Demand already reflects the move, so add only the raw wait when computing the full clock. Deltas are policy minus the Q4-only reference in 100 MHz clocks unless named Count or bytes.

### Count the reserved PI calls before list publication

The original paired comparison leaves the five lifted Q0 calls inside the scheduled interval between layers. To exercise them as physical transactions in the same fixture and test router overlap, run the following on the stock continuous build.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.landing_frame" "$ROOT" "$B"
python3 -B -m "$P.landing_frame_score" "$ROOT" "$B" "$OUT"
```

[landing_frame.py](landing_frame.py) consumes the paired A12 landing archive, verifies every Q/K/V/O piece against its actual 128 KiB page cuts and places the last-consumer Q0 read and W8 call in their original intervals. It admits only the W8-owned piece as a prejoined reservation. Each remaining piece still issues on the body calendar. [landing_frame_score.py](landing_frame_score.py) checks the last PI beat and caller's join time before each list. Q0 must fit the previous consumer including lead and join for a zero spill. W8 must complete by the planned first status check. This tests a scheduled PI source, without a model of CPU caches, RSP contention or destination ownership in RDRAM. All clocks except the plan Count are 100 MHz. The table keeps each hint wall and scheduled interval once. Use `in_front` for the interval between the prior PI join and first list write after fixture markers are removed.

### Compare retries at the same file sector after a shortened hint

```sh
python3 -B -m codesign.event_sim.sc64_joint.return_retry "$ROOT" "$B" "$OUT" --run
```

Use the continuous stock model and the same A12 landing archive. The [driver and scorer](return_retry.py) choose the descriptor separately for each schedule by the expert file address. Each run isolates a single layer with the original ring phase. Offset 555 changes from a sector in the last staging job to the first sector of demand. The earlier and later ACKs remain fixed. Delays run to the last joined PI and use each schedule’s clean layer as the reference. A retained payload order can cease to describe the planned guest if a retry changes the activation decision. Inspect `matched` before using a timing delta. The tests cover one-shot corruption and missing-data stimuli. They do not estimate error frequency.

For changed prior-read Q4 decisions, pass the completed retry output as PRIOR. The [gate replay](return_probe.py) requires the same observed history through the decision point and a successful explicit check before the carried PI. It reuses the transition clock from another Q4 gate on this reader. The measured difference includes subsequent changes in polling.

```sh
python3 -B -m codesign.event_sim.sc64_joint.return_probe "$ROOT" "$B" "$PRIOR" "$OUT" --run
```

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
