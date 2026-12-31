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
object has several homes. This stage has no importer for high-level planner
steps without a request trace.

Cache and cartridge have separate optional TLM ingress sockets. A
`RequestExtension` and a TLM transaction describe an admission, with the job ID
used to observe actual completion. Copied request metadata is owned by the board.
The TLM response acknowledges admission. A future cache or Verilator model
owns its own timing, functional bytes, and snapshot behind that socket.
Current polls and flags are event contracts. The probe does not supply exact
handler work or RSP pipeline timing. A memory job's named price now describes
private time only. Use a zero-private price for a request ready at admission.
Checkpoints use schema 2 because an in-flight grant's saved deadline already
contains its complete physical service time.

Every device has a rational period and an independent phase. Logical time is
integer ps, including in saved state. Restoring cancels the SystemC wake event,
reloads model state, and schedules the next event on the new kernel epoch. The
snapshot includes in-flight and queued work, phases, banks, pending signals and
the trace. It is the full state of this board model. TLM producer state and
functional data are outside its current scope. The memory model does not
yet implement measured refresh, bus-turnaround or RSP/VI timing. There is
no whole-token Tick adapter.

## r7 check

`r7.py compact` reads the existing physical receipt. `r7.py score` makes
transient workload/layout/machine triplets, launches the SystemC entry point,
and records errors against sample extrema. It subtracts isolated grant
occupancy from the CPU and SP solo prices, and uses PI polling solos to
calibrate a cartridge producer. The CPU stream has one outstanding request,
SP requests each burst after the prior grant releases, and PI fills overlap
drains up to the named FIFO capacity. The PI guest IRQ observation time is
carried separately from the device completion proxy. The CPU/SP observer
overhead under concurrency remains unresolved.

`r7-scenario.json` identifies measured inputs and named assumptions. Solo
captures set prices. The three pairs rank the rule sets before the best
candidate is used to check the already-seen triple. The same executable writes
unrun probe forecasts for the closest candidates. See
`work/grounding/DETAIL.md` for results and `work/grounding/probes/NEXT-ARB.md`
for the frozen test.

From `repo/codesign`, the checked offload command is:

```sh
cases=$(python3 detail/r7.py compact ../../work/grounding/probes/r7-standard.observation.json) &&
  /Volumes/sNVM/Ops/tools/run-on x570 "$PWD/detail" --back build.log --back tests.txt -- bash verify.sh "$cases"
```

The completed run puts the summary in its returned `changes/scores.json`.
The offload runs from the derived case counts and conditions rather than
staging the original physical capture.

Author · Codex (GPT-6) · thread 01a2cd0c-958d-7e51-b23c-8cd2cbab8b24
