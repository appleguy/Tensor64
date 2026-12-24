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
    $PY -B test_planner.py                              # 27 tests, 45 s
    $PY -B placed.py 0 55 plans/prompt0-position55.json 15 8      # prompt, position, file, seconds, threads; use x570 through run-on
    $PY -B what_if.py plans/what-if.json
    $PY -B model.py                                     # frozen predictions against the held-out console rows
    $PY -B measured.py                                  # AHEAD 32 and 16 on the recorded run
    $PY -B system.py                                    # SD reads, drawing and picture as tasks; --check compares with the console

`T64_SPEED` and `T64_MEASURE` move the two input folders. `data/predictions.json` is frozen: do not regenerate it.
