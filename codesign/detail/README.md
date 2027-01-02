# Tensor64 detailed SystemC memory simulator

Build with CMake and external SystemC 3.x and nlohmann/json 3.11 or newer. Set
`CMAKE_PREFIX_PATH` to their installation prefix if necessary. Keep build products
outside the checkout. Run `ctest --test-dir BUILD --output-on-failure`. The optional
`verify.sh` prepares pinned upstream dependencies and runs both CTest and the r7
probe driver in a disposable x570 run directory. [SystemC build instructions](https://github.com/accellera-official/systemc/blob/3.0.3/INSTALL.md)

```sh
cmake -S codesign/detail -B BUILD -DCMAKE_BUILD_TYPE=Release
cmake --build BUILD
ctest --test-dir BUILD --output-on-failure
BUILD/detail_run WORKLOAD.json LAYOUT.json MACHINE.json
```

## Contract in this stage

`Board` loads the workload, linked layout and machine descriptions. A memory
offer supplies the requester, direction, byte count and a physical address or
object plus offset. RDRAM takes every offered access through one arbiter. It
splits requests at bank and row boundaries and grants at its own phased clock
edges. Grant time is the directional hit or miss overhead per wire command plus
the number of data cycles at the configured peak width. A grant spanning several
wire commands reserves them consecutively. Requester-private work can overlap a
grant. The runnable order is FIFO, open-row first, or PI first. The board
releases completed grants, closes private work, and drains ready fences before
picking the next grant. Simultaneous requests of equal priority use submission
order.

The workload's ordered memory requests currently sit in `detail.jobs` (or
top-level `jobs` for this stage's standalone inputs). Pricing and clocks fit in
machine `detail` fields. Jobs name price classes and can depend on other jobs or
poll an explicit flag. Missing detail work or prices are errors. The arbiter
supports linked layout home rows with an optional unique placement ID and
bounds-checks each request. A producer must name its chosen placement when an
object has several homes. The expert-window adapter can represent a described
stage with aggregate CPU/RSP jobs when a request trace is unavailable.

Cache and cartridge have separate optional TLM ingress sockets. A
`RequestExtension` and a TLM transaction describe an admission, with the job ID
used to observe actual completion. Copied request metadata is owned by the board.
The TLM response acknowledges admission. A future cache or Verilator model
owns its own timing, functional bytes, and snapshot behind that socket.
Current polls and flags are event contracts. The probe does not supply exact
handler work or RSP pipeline timing. A memory job's named price now describes
private time only. Use a zero-private price for a request ready at admission.
Checkpoints use schema 3. The snapshot preserves the grant deadline,
any subsequent bus recovery interval, and latched observer flags. CPU jobs
with an MMIO address emit a register read event outside the RDRAM byte count.

Every device has a rational period and an independent phase. Logical time is
integer ps, including in saved state. Restoring cancels the SystemC wake event,
reloads model state, and schedules the next event on the new kernel epoch. The
snapshot includes in-flight and queued work, phases, banks, pending signals and
the trace. It is the full state of this board model. TLM producer state and
functional data are outside its current scope. The memory model does not
yet have measured refresh, bus-turnaround or RSP/VI timing. There is no
whole-token Tick adapter.

## Ordered cache and DMA jobs

Build `memory_run` with the board. From the repository root, use
`codesign.simulate.event_memory.simulate(jobs, binary=BUILD / "memory_run")`.
The runner accepts one JSON workload and profile per input line and emits
one result per line. `event-console.json` is a starting profile. Times are
integer picoseconds and data intervals are physical byte addresses.

- Every job has `id` and `agent`, and may have `release_ps`, `after` (job
  retirements), and `after_drain` (including posted writes). Put jobs for
  the CPU, RSP and PI in their respective execution orders. `pi` and
  `cartridge` share that execution order. The engines can overlap.
- A `cpu` job supplies `in_cache_ps` and ordered `events`. An event is
  `{"op":"fetch|read|write", "address":..., "bytes":..., "before_ps":...}`.
  Accesses end within a line. `before_ps` consumes part of `in_cache_ps`
  before the event. Unallocated time runs at the end. `walk` emits
  interleaved, byte-accurate array accesses. `line_tape.memory_accesses`
  reads a tape part with line addresses and no store byte masks or timing.
  Supply instruction time and event gaps from the caller's workload.
- The CPU starts with invalid tags. Pass `prepare` accesses to seed warm
  state outside the timed workload. The direct-mapped caches have 512
  sets each, with 32 B instruction lines and 16 B data lines. The optional
  `index_address` models a virtual cache index and shares the physical page
  offset. A `cache` event supplies `opcode` and `address`. Index Store Tag
  also requires `taglo`. A hit in ordinary code adds no cache service.
- `rsp`, `pi`, and `cartridge` jobs supply `burst_bytes` and `transfers`
  with `address`, `bytes`, `direction`, and optional `before_ps` for each
  descriptor. A paced producer supplies `source_ps_per_byte` and optionally
  `staging_bursts`. Every burst reaches the same arbiter. A `refresh` job
  supplies `cycles` and `close_banks` and takes the next available grant.
  Use explicit refresh releases for a timing scenario.
- `work_ps` on a transfer is what the engine computes on it once it has
  landed, in order. With `buffers` above 1 later transfers load meanwhile,
  until every buffer holds work not yet done. This is how the matrix and
  scan programs run, and why a slow load rarely makes them wait.
- A `wait` job takes `ps` without the bus. `lanes` names what a job holds
  (default: its agent), so a CPU job can hold the RSP too and a card read
  has a lane of its own. `after_start` waits for the start of a job.
- A `cpu` job whose traffic is known by count only gives `lines`
  (`refills`, `writebacks`, `address`, `span`) instead of `events`: its
  misses come evenly through `in_cache_ps`, and cache tags are not used.
  `simulate/replay_plan.py` replays a solved plan this way.
- Results are keyed by caller job ID. `start_ps`, `end_ps`, and `drain_ps`
  describe the admission, engine retirement and posted write drain. The
  wait fields report pre-admission queue time, summed event grant wait,
  and CPU write-buffer wait. `bus_wait_ps` includes posted work and may
  overlap compute or producer time. Refill and write-back counts and bus
  service times are also reported.

`cache_choices` takes verified writable address ranges and optional live
ranges. It returns the original schedule and a schedule with Create Dirty
Exclusive before proven first overwrites, plus both times. It declines a
partial line, an intervening read or set conflict, shared code, aliased
data, and a line exposed to one of the supplied DMA jobs. `load_table`
crosses named RSP and cartridge DMA scenarios so the planner can reuse
their simulated durations for that layout and access order.

The cache front end lowers the ordered CPU trace into causal board work.
It models D misses followed by dirty victim write-back, and a finite posted
write buffer. The board models memory timing and addresses without line
contents, DMA snooping, an early critical-doubleword response, or fine-grained
overlap of CPU cache stalls. Refresh releases, phase, hardware arbitration
and source fill timing depend on the caller's evidence. An independently
measured profile is needed for a physical accuracy claim.

The [RSP wait forecast](event-forecast-2.md) compares FIFO admission after
one 128 B RI command with a two-command 256 B turn. `event_probe.py
forecast` accepts `--rsp-turn-bytes 128` or `256`. Use `score-split` with
one probe log at a time to see both the quiet error and the error in
added time as a share of measured quiet time. `event-forecast.csv` is the
original 256 B forecast.

```sh
python3 event_probe.py score-split 7 event-forecast-128.csv event-forecast.csv PROBE7_LOG SCORES7.csv
python3 event_probe.py score-split 8 event-forecast-128.csv event-forecast.csv PROBE8_LOG SCORES8.csv
```

Probe 9 resolves the 128 B turn. The optional `rdram.rsp_timing` parameters
set separate SP command timing and its admission window. Use 128 B
`burst_bytes` for RSP jobs with this profile. A CPU read arriving just
before the end of an in-row SP command can miss the next grant if the SP
continuation has already committed. A request old enough for the decision
can enter at the next command boundary. Posted writes and PI continue to
use FIFO, and the board does not overlap row opening with the data phase.

`event-console-9.json` records the probe 9 settings. The forecast harness
applies them to the base profile with `--probe9`. Before replay, run
`event_probe.py retime-traces` with the linked probe ELFs to remove the Ares
cached FP overcharges established by the isolated instruction controls.
The correction distinguishes load-use stalls and a store directly
followed by another cache access. The known zero ranges apply only to
these linked fixtures. Use `score-one` to score a single frozen forecast.

## Physical probe checks

`r7.py compact` extracts case counts and console spreads from the existing
receipt. `r7.py score` runs the same SystemC board for each scenario.
`november.json` supplies the independent November CPU operation and SP window
rates. The CPU issues one addressed request at a time. A back-to-back 2 KiB
RSP ring shares the bus with a cartridge-clock PI producer at the historical
DOM1 setting. It ranks candidate grant rules before checking the r7 mixed
spans. Its two recovery rules use the November SP lost service per clean CPU
operation to test whether the extra interval behaves like a channel cost or a
same-bank cost.

The r7 CPU loop contains explicit MMIO reads and additional compiled issue
work. Each register price remains an independent unknown. The check can use a
named prior without changing the ranked rule. The original r7 PI cartridge
profile and IRQ proxy come from its own solo windows. B/C/D prediction uses
the final linked observer arms, including a 2 KiB PI job and a fixed register
spin in C. See [the working result](../../../work/grounding/DETAIL.md) for
evidence and [the frozen forecasts](../../../work/grounding/probes/OBSERVER-FORECAST.md)
for image hashes, results and measurement boundaries.

From `repo/codesign`, the x570 command runs CTest, generates a new candidate
forecast receipt, and runs the clean ranking and r7 check separately:

```sh
cases=$(python3 -B detail/r7.py compact ../../work/grounding/probes/r7-standard.observation.json) &&
  /Volumes/sNVM/Ops/tools/run-on x570 "$PWD/detail" --back forecasts.json --back scores.json --back tests.txt -- bash verify.sh "$cases" --freeze-and-check
```

## Observer r8 follow-up

`r8.py compact` accepts only the 640 A–C console samples. It checks the B
window overlap flags. `r8.py check` uses the C SP-only interval to bracket
command service and the B solo CPU prices as workload-specific envelopes.
It compares conditional SP reservations and fill response recovery on A–C.
The selected candidates get one r7 check with the effective path costs
from A and generate a separate D forecast receipt. The November solvers
and old forecast receipts are independent of this follow-up.

```sh
cases=$(python3 -B detail/r7.py compact ../../work/grounding/probes/r7-standard.observation.json) &&
obs=$(python3 -B detail/r8.py compact ../../work/grounding/probes/observer-r8.log) &&
  /Volumes/sNVM/Ops/tools/run-on x570 "$PWD/detail" --back observer-r8-scores.json --back tests.txt -- bash verify.sh "$cases" --observer-r8 "$obs"
```

## Occupancy and expert windows

`occupancy.py` uses the B access envelopes, C solo SP train and 1 KiB D arms
to set one board profile. It scores the 2 KiB and r7 checks at that point
and exports contract price records independently from the observed spans.
Reproduce from `repo/codesign`:

```sh
ground=../../work/grounding
cases=$(python3 -B detail/r7.py compact "$ground/probes/r7-standard.observation.json") &&
obs=$(python3 -B detail/occupancy.py compact "$ground/probes/observer-r8.log" "$ground/probes/observer-d-r8.log") &&
  /Volumes/sNVM/Ops/tools/run-on x570 "$PWD/detail" --back occupancy-check.json --back level2-bus-prices.json --back tests.txt -- bash verify.sh "$cases" --occupancy "$obs"
```

`expert_check.py prepare` accepts `packet`, `table-layer` and `n1-layer`.
The first lowers a linked CPU/cache trace and SP DMA requests. The layer
inputs lower the planner's placements and job dependencies, keeping the
planner's timestamps as an external baseline. Table-48 preparation imports
the planner with OR-Tools. `detail_run --edges` exports only the selected
job timestamps. Run `expert_check.py score BINARY INPUT.json.gz OUT.json`
on x570, or pass the inputs to `verify.sh windows --expert-windows` in the
staged directory. The three prepared inputs and comparison receipts are
under `work/grounding/arb-runs/task21`. See the working result for which
edges are physical, Ares, or aggregated.

## Write-back buffer check

`writeback.py` lowers r8 B and D's clean write-back loop into separate CPU
issue, buffer admission and addressed RDRAM grants. The model uses a 32 B
buffer and accepts one doubleword per CPU clock. It releases a line's buffer
entries when the RDRAM grant completes. The timed return can precede that
grant. The probe ends the loop with `SYNC`, documented as a NOP on this CPU.
Applying the buffer to `Hit_Write_Back_Invalidate` is a timing hypothesis.
The manual details buffer use on dirty misses and uncached stores. [NEC VR4300
User's Manual, 7th ed., §4.9 and p.524](https://n64dev.org/p/U10504EJ7V0UMJ1.pdf)

Reuse `cases` and `obs` above. Give `verify.sh` the frozen `profile` object
from `work/grounding/arb-runs/task21/indexed-occupancy/requested/occupancy-check.json`
as a compact JSON argument. The check holds the bus and callback prices fixed,
and compares blocking issue, buffering with the inherited private price, and
buffering with instruction counts from `probes/observer.dis`.

```sh
/Volumes/sNVM/Ops/tools/run-on x570 "$PWD/detail" --back writeback-check.json --back tests.txt -- bash verify.sh "$cases" --buffered-writeback "$obs" "$profile"
```

Author · Codex (GPT-6) · thread 01a2cd0c-958d-7e51-b23c-8cd2cbab8b24
