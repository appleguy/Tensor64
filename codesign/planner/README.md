# planner: one whole N1 token, planned and bounded

It takes the decoder's real order of work, the real card layout and real expert routes, and finds when each card transfer should start and where it should land in memory. It also proves how fast any such schedule could be. Results: RESULT.md. File format: SCHEDULE.md.

## What the earlier tools lacked

| Tool | Does | Lacks |
|---|---|---|
| tensor64-speed's `replay.py` | forecasts today's order (455.9 ms, console 456.3) | does not search for a better order, no bound. **Imported here, never edited** |
| `event_sim` (Tick) | schedules a task graph; replay and cold policies in `n1_keras.md` | no real routes with memory, no contention, no optimum. Used here as a second opinion |
| `cpsat_pipeline.py`, `cpsat_schedule.py`, `cpsat_system.py` | CP-SAT for older models | not the current decoder, slot memory, page rules or a repeating token |
| `rdram_placer`, `rsp_superopt`, `tick_e2e`, `sc64_readpath` | one unit each | no joint schedule |

## Method

1. `shape.py`, `graph.py`: objects and byte counts from the card manifest and the recorded routes; the compute graph from speed's `program()`. Nothing typed by hand.
2. `bound.py`: a linear program over card time, memory and compute for a token that repeats for ever. Its optimum is a **lower bound**.
3. `flow.py`: order and start conditions with memory counted, not placed. 108 variants (what to keep, how much to leave free).
4. `place.py`: exact addresses, as time × address rectangles that may not overlap (CP-SAT `AddNoOverlap2D`), wrapped around the period.
5. `placed.py`: rebuild with addresses, replay, export, check. `tick.py`: the same plan scheduled by Tick from dependencies only.
6. `critical.py`, `what_if.py`: what limits the time, and what each fix gains. `online.py`: a plan that does not know the future. `sdread.py`: many table reads from the SD card. `model.py`: every constant with its source, and the frozen predictions.

**Why CP-SAT:** interval variables with no-overlap constraints are its documented scheduling model ([OR-Tools scheduling guide](https://raw.githubusercontent.com/google/or-tools/stable/ortools/sat/docs/scheduling.md), [cp_model reference](https://or-tools.github.io/docs/pdoc/ortools/sat/python/cp_model.html), [CP-SAT primer](https://d-krupke.github.io/cpsat-primer/)), and it proves optimality or infeasibility.

**Cost of splitting the problem:** the bound ignores addresses, whole transfers and queue order; the plan obeys them. All of that together costs at most the reported gap (1.2%). CP-SAT's OPTIMAL applies to the address step alone, not to the whole schedule.

**What the bound assumes:** the decoder's present order of CPU and vector-chip work, today's kernel times, 68 slots, the 21 core matrices (3.2 MB) always in memory, and the measured card rate. Change one of these and it must be solved again. It is a bound within the model, not of the hardware.

## Read-ahead: `ahead.py`, `measured.py`

`ahead.py` replays the decoder's slot policy (`sc64/n1/n1_rsp.h`) to price a change in what is read ahead. `measured.py` runs it on a recorded emulator run (`data/forecasts.json`): the decoder's own forecast and the experts of the text the card build writes. Its frozen predictions are `data/prediction-*.json`; do not write them again. **That text is not the one the console's token ROM writes** (they part at position 14). **`system.positions()` and `mean()` use attention by position (`grow=True`) by default** since 12-24: without it lost expert slots are priced 12% cheap. Its absolute mean is about 3 ms further under the console; use changes, not absolute times. `grow=False` is the model of the frozen `data/prediction-system.json`. `token()` (position 55) is the same either way. Off by default, because the default reads exactly the bytes the console read at all 12 checked points: `card=True` (the card is about 3% slower beside the vector chip; reads exact) and `shared=True` (the CPU is slower beside the vector chip; reads one or two experts too many). To compare with console token timings use `system.positions()`, which has the token ROM's text (`data/forecasts-token.json`) and can add SD reads, drawing and another picture. `system_check.py` holds the console figures it is checked against.

## Run

    PY=/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/lead/stack-20261219/.venv-n1/bin/python
    $PY -B test_planner.py
    $PY -B -m unittest test_planner.Deployment          # slots, RGB16 allocation and history
    $PY -B placed.py 0 55 plans/prompt0-position55.json 15 8      # prompt, position, file, seconds, threads; use x570 through run-on
    $PY -B what_if.py plans/what-if.json
    $PY -B model.py                                     # frozen predictions against the held-out console rows
    $PY -B measured.py                                  # AHEAD 32 and 16 on the recorded run
    $PY -B system.py                                    # SD reads, drawing and picture as tasks; --check compares with the console

`T64_SPEED` and `T64_MEASURE` move the two input folders. `data/predictions.json` is frozen: do not regenerate it.

## Matching a console build

`positions` accepts a measured slot count and remaining heap from the same boot.
Pass the recorded visits and forecasts together. The default history is the greedy
token test. The packaged card forecast uses its own sampled route.

```python
import measured, system

card_history = measured.recorded()
two_narrow = system.Screen(320, 2)
one_wide = system.Screen(640, 1)
config = dict(boot=69, free=74544, boot_screen=two_narrow, history=card_history,
              at=(23, 55), cpu_mem=0.5)
baseline = system.positions(display=two_narrow, **config)
wide = system.positions(display=one_wide, **config)
```

This is a what-if using the historical 69-slot heap. Both layouts allocate
307,200 bytes. Wide scanout uses the existing double-traffic estimate. Set
`padding` on a screen for deliberately reserved bytes. Pass other simultaneous
buffers as `memory`. Avoid charging allocations already counted by the boot
measurements. A smaller allocation can absorb new work, but the replay only
credits extra resident slots if the updated boot count is supplied. The model
does not derive instruction-cache or PI effects from physical addresses.
The history must fit the traced 15 visits of 32 pieces. Wide expert selections
need expansion in their actual issue order before replay.

## Rendering during decode waits

`system.cpu_render_plan(run, slices, ready_ms=..., deadline_ms=..., reserve_ms=...)`
places ordered CPU slices in the waits from `system.token()`. A slice carries
its VR4300 cycle cost and any RDRAM bytes for cache fills or writeback. A
slice with external traffic waits for RSP, PI and RDP service to clear.
The CPU-only memory rate comes from the console bus probe with VI active
at 640×240/16-bit or blanked. The decoder replay's reference trace uses
320×240/16-bit. RSP and PI windows use their replay spans. RDP windows cover
service of the display list. Keep cache-warming and first touch in the
RDRAM cost. The resulting placements are forecasts for the input trace.

Use measured cached-path cycles or supply a `Vr4300Op` path to
`CpuSlice.from_vr4300_path()`. The single-issue model accounts for operand
readiness, the data-cache interlock after a store, integer multiply/divide
pipeline stalls and the modeled FPU reservation. Include executed branch delay slots and preserve the loop-carried
dependencies when enumerating repeated paths. Put cache-miss costs, polling
and interrupts in the memory traffic or overhead inputs as appropriate.
[NEC VR4300 manual, pp. 61–62 and 76](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/docs/vr43xx.pdf)

For RSP kernel changes, `system.token(rsp_cycle_delta=fn)` accepts a signed
issue-cycle delta per launch. `fn(kind, blocks)` can compare the two kernels
with `../event_sim/rsp_pipe.py` or the RSP superoptimizer's checked listings.
The delta changes the launch duration. The model keeps the baseline DMA
intensity and estimates overlap over the new duration. Confirm any predicted gain on console, especially
when the new schedule changes DMEM traffic. The 62.5 MHz RSP model tracks
scalar/vector issue pairing and dependencies. The 93.75 MHz VR4300 uses its
own instruction cost. Its GCC scheduler describes the load interlock and
FPU reservations. [SGI RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf#page=43)
· [GCC VR4300 scheduling model](https://gnu.googlesource.com/gcc/+/trunk/gcc/config/mips/4300.md)

For short render preparation bursts, build `sc64/n1/planner` with
`CPU_RI=1` and capture `measure-ri.z64` on the console. Run that directory's
`parse.py LOG OUT` to obtain the timing cells. The opt-in probe uses a
320×240, 16-bit display and checks the active and blanking windows separately.
Confirm visible scanout in the capture.

The physical probe measured 4,868 Count ticks (9,736 CPU cycles) for the
512-iteration warm integer kernel in every tested traffic combination.
Use the measured CPU cycles in `CpuSlice` for a kernel of that shape and
budget decoder poll and interrupt service separately. The probe masks
interrupts during measurement and keeps the kernel and working state
cache-resident.

The uncached RDRAM stores cost 9.15 Count ticks per 64-bit word during
active scanout when run alone. The same burst cost 10.04 alongside PI DMA,
20.66 alongside SP DMA, and 14.30 alongside the RDP. Multiplying the
single-device slowdowns overpredicted the held SP DMA + RDP store cost by
up to 50.1%.
Retain conservative scheduling for fills and writebacks until the actual
visualizer traffic has been measured in decoder waits.
