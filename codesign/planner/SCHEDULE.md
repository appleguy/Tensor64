# Schedule file, format `t64-schedule-1`

`plans/prompt<N>-position<P>.json` is one settled token. Everything repeats every `period_ms`. Times are milliseconds from the token's start, simulated with costs measured on the console. They are not console measurements.
`python check.py FILE` verifies a file without using the planner's own structures.

| Field | Meaning |
|---|---|
| `period_ms`, `bound_ms`, `gap_percent` | time per token of this schedule, proven lower bound (assumptions in README.md), difference |
| `solver` | flow period, slots withheld / keep threshold / padding tried, CP-SAT status and seconds for the addresses |
| `inputs` | sha256 of the forecaster files that the costs come from |
| `pool` | the RDRAM area being planned: slots, bytes per slot, total bytes. Addresses are offsets into it |
| `cost`, `card_page` | card MB/s, fixed µs per transfer, µs between transfers; no transfer crosses a 128 KiB card page |
| `steps[]` | 33 steps of the token in order: `index`, `name`, `objects` it reads (dense matrices, or the 32 experts of a visit) |
| `stays[]` | one object's time in memory: `id`, `obj`, `addr`, `bytes`, `from`, `to`, `permanent` (never leaves; no transfer), `uses[]` with `step`, `start`, `end` |
| `transfers[]` | card to RDRAM, in bus order: `stay`, `card` (address on the card), `ram` (offset in the pool), `bytes`, `start`, `end` |
| ... `after_pairs`, `after_matrices` | what must be finished before the transfer may start: expert pairs (0 to 240) and dense matrices (0 to 18), counted from the start of this token. Negative: in the token before. `null`: no condition |
| `rsp[]` | launches: `kind` (rows = 4-bit matrix rows, pair = two experts, w8 = 8-bit matrix, dots and sums = attention), `start`, `end` |
| `cpu_waits[]` | when the CPU waits and for what (`rsp`, `spin_rsp`, `rows`, `w8` = vector chip; `load`, `spin_load` = card). The CPU works the rest of the time |

`from` can be negative and `to` can exceed the period: the stay began in the token before, or ends in the next one. To animate, draw each item also at ±`period_ms`.
Not in the file, because the plan has no task for it: SD reads, RDP and display refresh (`system.py` times them in the decoder's own order, but nothing plans them yet), cache misses, IMEM swaps (their cost is inside the measured times).
