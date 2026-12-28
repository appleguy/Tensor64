# Image C variable traffic

Use [SPACE.md](SPACE.md) to build once with `--capacity stock --replay` and again in a separate native directory with `--capacity decode-short --replay`. Neither option changes the active gateware. The simulation requires the existing original RTL, chip models and a registered native build host. `+RP` reads a local numeric plan. `+COST` optionally applies a service schedule to the original simulated card. The code never invokes a hardware tool.

Run the Python modules from the repository root. `JOINT` is the measured joint comparison JSON and `MIXED` the independent mixed workload comparison JSON. `BUILD` must be accessible to the project native runner under the same absolute path. `OUT` is a new evidence directory. The second pair of commands uses a fresh output subdirectory. The inputs to the paced cases are derived only from the isolated PI, isolated SD or serial cases. Concurrent observations test the result.

```sh
python3 -B -m codesign.event_sim.sc64_joint.traffic "$JOINT" "$BUILD"
python3 -B -m codesign.event_sim.sc64_joint.replay_run "$JOINT" "$BUILD"
python3 -B -m codesign.event_sim.sc64_joint.replay_score "$JOINT" "$BUILD" "$OUT/base"
python3 -B -m codesign.event_sim.sc64_joint.paced "$JOINT" "$MIXED" "$BUILD" "$OUT/paced" --run
python3 -B -m codesign.event_sim.sc64_joint.paced "$JOINT" "$MIXED" "$BUILD" "$OUT/paced"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_traffic
```

The runner makes up to two concurrent native calls. An unchanged plan may reuse a completed log in its own build. A new image or observer needs a different build directory. Do not use the presence of a log as a success signal. Both numeric closure and the final success marker are checked.

## Plan format

1. The header contains the descriptor count, PI request count, extra poll pause, phase before TAIL, whether all SD is serialized first, and whether the single seam negative control is enabled.
2. Descriptor records hold the SDRAM byte address, sector count and first synthetic card sector. The test uses at most 60 jobs at once, with 63 usable slots.
3. Read records hold the cartridge byte offset, length, required exclusive HEAD, source byte offset on the model card and launch delay. A negative value gives the earliest absolute tick. Slots and band numbers come from the planner. A zero guard is only legal for resident data disjoint from all destinations. A guarded piece must be fully covered by the announced jobs with the same byte ownership.
4. Optional costs give a final-poll time floor followed by one card access delay in card clocks per multiblock command. These are effective model parameters. The card model counts successful stops to index the next cost.

## Timing

`events.json` contains one row per request (`pi`), per descriptor (`sd`) and one final aggregate (`end`). All times are 100 MHz ticks since return of the PI TAIL task. `pi.before` precedes any required status polling and release delay. `start`, `first` and `end` are the address phase, first pin sample and bus return. `sd.rx` is payload arrival, `ack` is the last SD DMA transfer into the collector, `commit` is the last modeled SDRAM WRITE, `head` is the internal ring event, and `poll` and `visible` are the status-read bracket that exposed it. Several jobs may first be observed in the same poll.

The `unsplit125` case should fail at its first wrapped word. Only that planned error counts as a successful negative control. The main study reports no delivered throughput on it. Passing model data does not assert physical timing or actual host ACK behavior. `summary.json` contains the reduced data and metrics for the project's console tracking entry point.

See [continuation and receive timing](CONTINUATION.md) for the four-rank ledger, controlled adjacent CMD18 reads, late DAT injection, error retirement, and safe suffix retries in the pin model.

## Signed readout with 111-sector one-time fills

Use the original eight-word path. Generate a fresh bench with `--generate-only --replay --ledger --strips` and build it on the native model host as in [README](README.md). No capacity, continuation or receive changes are selected. From the repository root use the same resource-limits root as [the earlier frames](CONTINUATION.md).

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.strips" "$ROOT" "$B" --run
python3 -B -m "$P.strips_score" "$ROOT" "$B" "$OUT"
```

[strips.py](strips.py) uses the integrated b01 admission, ordered and A12 signed strip exports and the original eight-job donor clocks. Both exports must bind to the same physical actions on this witness. The inherited empty queue is advanced to the supplied phase with CMD17s before capture. [The chip task](strips.svh) runs 308 PI calls, a post after the cold call and a poll every 16 full bands while a list is live. It requires the final returned HEAD before crediting ownership. A pending nominal observation invalidates this no-deferral schedule. Future experiments with deferrals must actually rebind the successor clocks. The verification sweep splits each 111-sector region on PI page boundaries and runs after capture. [The reducer](strips_score.py) accounts for every control interval and any spill including the common first transfer. Times are 100 MHz ticks except `count`, in Count at 46.875 MHz. PI pin strobes have fixed pacing. No CPU or SP contention or actual card service is inferred from them.

## Uninterrupted handoff to the first A12 step

Use a fresh build of the same eight-word bench with `--generate-only --replay --ledger --strips`. The tracking run begins before the simulations.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.signed_handoff" "$ROOT" "$B" --run
python3 -B -m "$P.signed_handoff_score" "$ROOT" "$B" "$OUT"
```

[The generator](signed_handoff.py) reconstructs the four paired b01 programs from the A12 export and matching schedule inputs. It uses the guest's original single-page cuts for layer 0, then the real 555 and 611 staging frontiers and service order. The `+HANDOFF` mode loads the decode image before starting any read. It excludes every resident byte supplied by the signed-readout list. Disjoint CMD17s prime the inherited phase. After the signed readout, [the ledger](ledger.svh) continues from the live HEAD. It carries the card's CMD18 stop index across the boundary. No verification sweep, trace arm, reset or markers intervene. The last joined piece in layer 11 ends the timed region.

[The reduction](signed_handoff_score.py) matches initial data, per-key expert bytes, complete projection traffic, ordered readout groups, returned status, real ACK fences and the two ring phases. It checks PI availability at the scheduled row probe against the observed end of the bus transaction. The PI length-write, status and consumer budgets come from the guest model. A busy decision that would change the schedule invalidates that pairing. SD edges come from the simulation monitor, independent of the optional in-cartridge recorder. The later readout and generation tail fall outside this interval.

## Returned HEAD feedback

Use the same native build directory and the signed handoff output as `$PRIOR`. [The replay](read_feedback.py) reconstructs the exact guest schedule, supplies the observed non-idle responses through the first missing dependency, then runs the revised command list from the beginning on the same pins. The nominal idle widths stay unchanged while the live bench determines how many polls are necessary. Final verification supplies every demand read, including all idle responses, to the detailed guest simulator. It checks the sequence of operations and each publication, PI decision, observed HEAD and ACK. The newer output contains the changed log only. Unchanged cases use the original events.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.read_feedback" "$ROOT" "$PRIOR" "$B" --run
python3 -B -m "$P.read_feedback" "$ROOT" "$PRIOR" "$B" --score "$OUT"
```

## First demand at each inherited prefix

Run this on the four unmarked handoff logs reduced together by `signed_handoff_score`. Keep the first and second returned HEAD, final SDRAM commit, PI launch, byte range and contiguous ACK distinct. A first job covering the bytes does not by itself mean PI used those bytes before the next job completed.

```sh
python3 -B -m codesign.event_sim.sc64_joint.signed_boundary "$PRIOR/events.json" "$OUT/cuts.json"
```

[The reducer](signed_boundary.py) follows the fixed SD sources and cart destinations through all 192 rank starts. It compares launch and join to the second commit separately from guest observation. No command length or guest timing changes in this analysis.

## Ordinary SC64 reads and staged payloads

Use [the firmware-shaped master](firmware_read.svh) with the original Image C top. This exercises explicit SPI register writes and status polls on the chip model. It does not run a software image. Ordinary reads assert that each transfer bypasses the descriptor collector. Opt-in list modes below exercise the collector explicitly. Use a fresh directory for generation. Compile and run the commands below on the native build machine, using the build and scratch convention in [README](README.md).

```sh
python3 -B codesign/event_sim/sc64_joint/build.py "$FPGA" "$BUILD" --generate-only --firmware-read

# Run in BUILD on the native build host
export TMPDIR="$PWD"
make -f Vtb_chip.mk -j4
./Vtb_chip +FWREAD +LIMIT=240000000 +DIGEST=/dev/null +FWLAT=10000 +FWREPS=4 > nominal.log 2>&1
```

The nominal runner matches the 24 schema 1 cases plus seven controls, including two bad final CRCs followed by clean retries. Repeat with `+FWREPS=1 +FWALL` for the complete width catalog, setting all three parameters as listed. Leave `+FWALL` off for the nominal case. These two modes use an identical conservative PI bus as a data oracle. Only compare SD times in them.

| Log | FWLAT | FWCLK | FWGAP |
|---|---:|---:|---:|
| base.log | 10000 | 3 | 10 |
| low.log | 1000 | 3 | 10 |
| high.log | 20000 | 3 | 10 |
| slow.log | 5000 | 2 | 10 |
| gaps.log | 10000 | 3 | 1024 |

The profile mode matches all 90 schema 2 cases, including both orders and offsets. Source halfwords derive from the synthetic card. A direct DMA starts at `0x1ffe0000` per 16-sector chunk. Both staged transfers start at `0x12000000`. FAST PIO entry and exit occur at stock timing. The fixture samples payload data 1 ns before each modeled rising edge of /RD. It records the low five bits at FAST exit. Pauses are in PI clocks and occur between 128-byte groups. The pause models service cost, without an RCP or RDRAM model.

```sh
./Vtb_chip +FWREAD +LIMIT=360000000 +DIGEST=/dev/null +FWLAT=10000 +FWREPS=2 +FWTRIPLE +FWPAUSE=0  > payload0.log 2>&1
./Vtb_chip +FWREAD +LIMIT=360000000 +DIGEST=/dev/null +FWLAT=10000 +FWREPS=2 +FWTRIPLE +FWPAUSE=28 > payload28.log 2>&1

# From the repository root
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.firmware_read" "$BUILD" "$OUT/nominal.json"
python3 -B -m "$P.firmware_read" "$BUILD" "$OUT/catalog.json" --score "$B18_SCORE"
python3 -B -m "$P.firmware_pi" "$BUILD" "$NATIVE_PROFILE_LOG" "$OUT/profile.json"
```

`B18_SCORE` must contain the original native histogram, including the 15 positive request sizes and transfer totals. `NATIVE_PROFILE_LOG` is an existing schema 2 guest capture accepted by [the shared reader](../../../scripts/tinybrain_staging_log.py). The [PI reduction](firmware_pi.py) compares the two staged pin spans to their respective guest wait intervals. It does not fit the direct PI component to a timer. The [SD reduction](firmware_read.py) tracks DAT and DMA completion, accepted writes, final storage edge and observed SPI status separately. SD window and PI pin times use 100 MHz ticks. Guest times use 46.875 MHz Count. None of the simulation commands accesses hardware.

### Deferred ordinary command completion

The same `--firmware-read` build supports [guest and MCU register traffic](firmware_join.svh) around a single staged CMD18. LOOKAHEAD is the [native overlap](../v8_native_overlap.py) score.json with the transition ledger. The [driver](firmware_join.py) selects the smallest preceding work window for each eligible within-projection width and the longest window overall. Each simulated sector number is the file-relative position used as an address on the synthetic card. The guest has no use of that sector as a physical address.

```sh
# Run from the repository root to create the input
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.firmware_join" "$LOOKAHEAD" "$BUILD"

# Run in BUILD on the native build host
./Vtb_chip +FWREAD +FWJOIN=join.txt +LIMIT=160000000 +DIGEST=/dev/null +FWLAT=10000 > join.log 2>&1

# Run from the repository root to reduce the result
python3 -B -m "$P.firmware_join" "$LOOKAHEAD" "$BUILD" "$OUT/pins.json"
python3 -B -m unittest "$P.test_firmware_join" "$P.test_firmware_read" "$P.test_firmware_pi"
```

The stock MCU request bank sees the PI arguments. The test SPI master observes pending, drives the card and DMA registers and replies in controller order. The driver checks returned data, command identity, ordered completion, a colliding command, final-sector CRC, relocking and reuse after a new command. Model interrupts pulse the NMI or N64 reset pin. They do not power-cycle the cartridge. A successful reply from an earlier boot cannot authorize a new consumer. CPU instruction execution, recovery code, card mounting and the previous 512 bytes in RDRAM are outside this fixture.

### Two cart pages and two RDRAM destinations

Use the same `--firmware-read` build. These are relative paths in a fresh tracking output and shared native build directory. From the repository root, give CENSUS the b18 native counts, PHYSICAL the staged FAST score, TAPE and ROUTES the original TSV streams, and SCALAR the projection windows. DEFERRED is the prior `firmware_join` pins JSON. STREAM and RDRAM are [one](../v8_native_buffers.py) and [two](../v8_native_rdram.py) landing scores. LOOKAHEAD supplies the retained-sector map. Here and below use absolute file arguments. Follow the normal experiment launcher and record runs in MLflow.

```sh
P=codesign.event_sim.sc64_joint
set -- "$CENSUS" "$PHYSICAL" "$TAPE" "$ROUTES" "$SCALAR"
python3 -B -m "$P.firmware_pair" "$@" "$DEFERRED" "$BUILD"
# On the native host in BUILD
./Vtb_chip +FWREAD +FWPAIR=pair.txt +LIMIT=300000000 +DIGEST=/dev/null +FWLAT=25462 > pair.log 2>&1
# From the repository root
mkdir "$BUILD/band" "$OUT/ordinary" "$OUT/shared" "$OUT/plain"
python3 -B -m "$P.firmware_pair_score" "$@" "$DEFERRED" "$BUILD" "$STREAM" "$OUT/pins.json"
python3 -B -m "$P.firmware_rdram" "$@" "$LOOKAHEAD" "$OUT/pins.json" "$BUILD/band"
# On the native host in BUILD
./Vtb_chip +FWREAD +FWPAIR=band/pair.txt +LIMIT=300000000 +DIGEST=/dev/null +FWLAT=25462 > band.log 2>&1
./Vtb_chip +FWREAD +FWPAIR=pair.txt +FWLIST=1 +LIMIT=300000000 +DIGEST=/dev/null +FWLAT=25462 > shared.log 2>&1
./Vtb_chip +FWREAD +FWPAIR=band/pair.txt +FWLIST=1 +LIMIT=300000000 +DIGEST=/dev/null +FWLAT=25462 > shared-band.log 2>&1
# From the repository root
python3 -B -m "$P.firmware_rdram_score" "$@" "$LOOKAHEAD" "$OUT/pins.json" "$RDRAM" "$BUILD/band.log" "$OUT/ordinary"
python3 -B -m "$P.firmware_list" "$@" "$LOOKAHEAD" "$STREAM" "$RDRAM" "$OUT/pins.json" "$OUT/ordinary/score.json" "$BUILD/shared.log" "$BUILD/shared-band.log" "$OUT/shared" --share 1 --extend "$BUILD/more"
# On the native host in BUILD if --extend produced a manifest
./Vtb_chip +FWREAD +FWPAIR=more/pair.txt +FWLIST=1 +LIMIT=300000000 +DIGEST=/dev/null +FWLAT=25462 > more.log 2>&1
# From the repository root
python3 -B -m "$P.firmware_list" "$@" "$LOOKAHEAD" "$STREAM" "$RDRAM" "$OUT/pins.json" "$OUT/ordinary/score.json" "$BUILD/shared.log" "$BUILD/shared-band.log" "$OUT/shared" --share 1 --extra-log "$BUILD/more.log"
python3 -B -m "$P.firmware_list_fee" "$@" "$LOOKAHEAD" "$OUT/shared/score.json" "$OUT/ordinary/score.json" "$HEAD_SD" "$OUT/fees.json"
```

The first five positional arguments are shared by the Python commands. Use the same repository shell for those steps. The [pair driver](firmware_pair.svh) compares a serial control with immediate and measured-offset reads. [Active interference](firmware_rdram.py) changes pending SD duration only. A new pending age requires its own pin observation. Both scorers accept `--extend DIR` to prepare new offsets and repeated `--extra-log FILE` to price them in order. Repeat the list commands with `+FWLIST=0` and `--share 0` for unshared controls, using separate plain logs and output, omitting the extra log if no new offsets appear. For short-start cases use 1,000 or 10,000 throughout the pin commands and pass `--lat` to `firmware_pair_score`. HEAD_SD is the measured `v6-head-sd` score with four active groups. Its prices are sensitivity inputs to a different reader. All speed changes are conditional.

### List cancellation and ordered host traces

```sh
# In BUILD on the native host
./Vtb_chip +FWREAD +FWCANCEL +FAFIRST=0 +FALAST=12 +FWLAT=25462 +LIMIT=160000000 +DIGEST=/dev/null > faults.log 2>&1
./Vtb_chip +FWREAD +FWCANCEL +FAFIRST=13 +FALAST=29 +FWLAT=25462 +LIMIT=160000000 +DIGEST=/dev/null > reentry.log 2>&1
# From the repository root
python3 -B -m "$P.firmware_cancel" "$OUT/recovery.json" "$BUILD/faults.log" "$BUILD/reentry.log"
python3 -B -m "$P.firmware_reader" "$TRACE" "$PHYSICAL" "$BUILD/recorded0.txt"
python3 -B -m "$P.firmware_reader" "$TRACE" "$PHYSICAL" "$BUILD/ahead0.txt" --ahead
# In BUILD on the native host
for plan in recorded0 ahead0; do
    for mode in 0 1; do
        ./Vtb_chip +FWREAD "+FWREADER=$plan.txt" "+FWLIST=$mode" +LIMIT=310000000 +DIGEST=/dev/null +FWLAT=25462 > "$plan-$mode.log" 2>&1 || exit 1
    done
done
# From the repository root
python3 -B -m "$P.firmware_reader_score" "$TRACE" "$PHYSICAL" "$BUILD" "$OUT/reader.json"
python3 -B -m unittest "$P.test_firmware_pair" "$P.test_firmware_rdram" "$P.test_firmware_list" "$P.test_firmware_list_fee" "$P.test_firmware_cancel" "$P.test_firmware_reader"
```

[Cancellation](firmware_cancel.svh) rejects failed or stale jobs and exercises a new boot mapping handoff before PI. [The ordered adapter](firmware_reader.py) validates TRACE against the frozen [host contract](../../../benchmarks/n64/tinybrain_answer_integrated/reader_trace.py). Recorded order and the optional one-band-earlier SD issue both keep exact cart byte addresses. Only the SD descriptor may move ahead of the preceding PI, within one matrix and across disjoint spans. Readiness, PI, restore, retained carries and consumers stay in trace order. A completed host checkpoint has no measured CPU time. [The timing report](firmware_reader_score.py) compares the raw pin window and an equal-PI-lead view, with no credit for unmeasured arithmetic, opaque native callbacks or exact card behavior.

### Pinned planner and active W8 probes

Keep the full-issue default in the shared planner. Set the first five arguments to the same census, physical clock, tape, routes and scalar inputs used above. Append the immutable guest pin map, dual-landing guest score, matched Q4 band clock and the measured list donor. This is one fixed archived b18 workload. The optional `--remote` computes the same assessment on the Mac Pro through the existing in-memory launcher.

```sh
P=codesign.event_sim.sc64_joint
set -- "$CENSUS" "$PHYSICAL" "$TAPE" "$ROUTES" "$SCALAR" "$MAP" "$RAM" "$Q4" "$HEAD_SD"
python3 -B -m "$P.firmware_planner" "$@" "$OUT/paid.json" --remote
python3 -B -m "$P.firmware_grants" "$@" "$OUT/paid.json" "$OUT/probes.json" --remote --manifest "$BUILD/grants.txt"

# From the firmware-read chip model build directory
./Vtb_chip +FWREAD +FWREADER=grants.txt +FWLIST=1 +LIMIT=310000000 +DIGEST=/dev/null +FWLAT=25462 > grants.log 2>&1

# From the repository root, retaining the original nine inputs
python3 -B -m "$P.firmware_grants_score" "$OUT/probes.json" "$PHYSICAL" "$BUILD/grants.log" "$OUT/prices.json"
python3 -B -m "$P.firmware_grants" "$@" "$OUT/paid.json" "$OUT/active.json" --remote --price "$OUT/prices.json" --manifest "$BUILD/grants-next.txt"
python3 -B -m unittest "$P.test_firmware_planner" "$P.test_firmware_grants"
```

[The fee comparison](firmware_planner.py) keeps the first shared submit per merged batch and charges every lookup. [The grant replay](firmware_grants.py) rechecks every unfolded lease, then uses the first real address for each bank, subpage offset, width and delay pattern. Each additional PI start in the same command has a prefix probe. [The reducer](firmware_grants_score.py) debits positive differences to an isolated job, counting only the increment above any prior prefix. A `PLAN` result contains missing probes only. Run the new manifest and supply both price files with repeated `--price` arguments if any launch moved to an unpriced slot. The command, cache and CPU clocks are sensitivities. A chip probe tests arbitration, distinct from guest elapsed time.

### Refresh phase and /RD capture

Use the same `--firmware-read` generator. From the native model directory run:

```sh
./Vtb_chip +FWREAD +LIMIT=240000000 +DIGEST=/dev/null +FWLAT=10000 +FWREPS=1 +FWPHASE +FWPAUSE=28 +FWSHIFT=1000 > phase28.log 2>&1
./Vtb_chip +FWREAD +LIMIT=240000000 +DIGEST=/dev/null +FWLAT=10000 +FWREPS=1 +FWPHASE +FWPAUSE=0 +FWSHIFT=1000 > phase0.log 2>&1

# From the repository root
python3 -B -m codesign.event_sim.sc64_joint.firmware_phase "$BUILD" "$OUT/phases.json"
```

One 205-sector load per log, then 782 isolated FAST payloads of 52,480 halfwords apiece at the indicated refresh phases. `FWSHIFT` counts picoseconds after the falling edge. The [phase reduction](firmware_phase.py) expects the full set and compares live fill before /RD rises against the low five bits at the end of the DMA. The first word bypasses the next-word latch. Producer age measures simulated time since insertion of the next word, with no routing or pad delays. Command ages are in 100 MHz clocks, measured backward from each launch's shortest handoff.

## Compact T1 lease and service replay

The earlier [whole-slot scorer](t1_slots.py) uses a different capacity model. The following commands apply to the split prefix and sector-packed tail allocator in [t1_packed.py](../t1_packed.py). Keep the original tape files in place. The first two commands read the frozen BF16 routes and forecasts, one JSON object per line, from standard input. Set VOLUME to the directory containing the original compact score and position ledger. Use a fresh output directory per result.

```sh
P=codesign.event_sim.sc64_joint
python3 -B -m "$P.t1_ordered" "$VOLUME" "$ORDERED"
python3 -B -m "$P.t1_stream" "$ORDERED" "$TAIL"
```

Supply four single-line JSON objects to each natural comparison on standard input. In the directory with the original 1115 files, `awk 1 q6_k-routes.json q6_k-forecasts.json q4_k-routes.json q4_k-forecasts.json` supplies the correct order and line endings. NATURAL is the unchanged [paired control](../t1_natural.py). PRICE is the earlier Type 5 pulse summary in price.json and TIMED is the [paced](paced.py) summary.json. JOINT_SCORE is the joint PI study's measured/score.json with the j16 and j64 train rates. Use empty existing directories for CARD, THIRD and SPARE.

```sh
python3 -B -m "$P.t1_natural_stream" "$NATURAL/score.json" "$PAIRED"
python3 -B -m "$P.t1_card" "$PAIRED/score.json" "$PRICE" "$TIMED" "$CARD/score.json"
python3 -B -m "$P.t1_third" "$PAIRED/score.json" "$PRICE" "$TIMED" "$JOINT_SCORE" "$THIRD/score.json"
python3 -B -m "$P.t1_spare" "$THIRD/score.json" "$PRICE" "$TIMED" "$JOINT_SCORE" "$SPARE/score.json"
```

The [ordered replay](t1_ordered.py) gates each actual PI fragment on the latest command covering its bytes. It prices the gap above the larger wire time. [Fixed service](t1_stream.py) keeps misses in native order, reads complete hits first and splits the last 272 sectors at 164. Use the original output slots for reduction. [Paired request costs](t1_natural_stream.py) preserve both stopping histories. [Card sensitivity](t1_card.py) holds incomplete forecast pages until their group completes and credits no continuation on the stock path. The [two- and three-page comparison](t1_third.py) varies only the forecast count limit. It charges a new grant when a forecast fails to replace a demand command. The [spare-page sensitivity](t1_spare.py) can use an unclaimed page to extend the first predicted miss. An admitted expert still receives its entire permanent tail. The latter score groups stops by format, while the paired and three-page results group by joint stops.

Use a stock native replay fixture for STOCK and a continuation-capable native replay fixture for CHAIN. These are offline Verilator builds. Only the second driver's `--run` step reads the four natural JSON lines on stdin. The first fixture tests fixed synthetic delays. The second tests the measured-size proxies, using synthetic source spacers between experts. Both require successful returned HEAD, correct address ownership and actual sampled data before accepting a trace.

```sh
python3 -B -m "$P.t1_stream_pins" "$TAIL/score.json" "$TIMED" "$STOCK" "$FIRST" --run
python3 -B -m "$P.t1_stream_pins" "$TAIL/score.json" "$TIMED" "$STOCK" "$FIRST"
python3 -B -m "$P.t1_card_pins" "$PAIRED/score.json" "$PRICE" "$TIMED" "$CHAIN" "$SECOND" --run
python3 -B -m "$P.t1_card_pins" "$PAIRED/score.json" "$PRICE" "$TIMED" "$CHAIN" "$SECOND"
python3 -B -m unittest "$P.test_t1_ordered" "$P.test_t1_stream" "$P.test_t1_natural_stream" "$P.test_t1_card" "$P.test_t1_third" "$P.test_t1_spare"
```

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
