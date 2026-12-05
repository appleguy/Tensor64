# rsplib: composable RSP kernel blocks and IMEM pages

Written by tensor64-lead (Claude Sonnet 5.5), 2026-12-04.

One set of kernel blocks, composed into IMEM pages by a registry and a plan
file, runnable two ways: under a small paged sequencer of our own, or as
libdragon rspq overlays.

## Layers

| Layer | Where | Changes when |
|---|---|---|
| ABI | `abi/rsplib_abi.inc` | the contract between shell, driver and block changes |
| blocks | sliced from kernel sources (`registry.json` `sources`) | a new numeric format or math is added |
| drivers | `drivers/*.inc` | a new traversal or staging pattern is needed |
| units | `registry.json` `units` | a driver and blocks are paired into something callable |
| plans | `plans.json` | you want a different page split (no code change) |
| shells | `shell/seq_resident.S`, rspq (generated) | how pages are loaded and calls issued changes |
| traces, pricing | `traces/*.json`, `price.py` | a model's call pattern changes |

Blocks and drivers never name a shell. The shell supplies `RSPLIB_ARG(n)`,
`RSPLIB_WORK`, `DMAIn`, `DMAOut` and `ra`. A unit is reached through a 16 B
stub that sets `v0`, `a0`, `v1` for its driver.

"Branching" means adding a sibling block (another inner loop, another head) and
a unit that names it. Existing units keep their bytes. No git branches.

## Measured sizes (`catalog.json`, assembled with gcc 16.2)

| Piece | Bytes |
|---|---|
| sequencer resident (loader, list walk, libdragon DMA) | 288 (320 reserved, 3,776 window) |
| driver `tile_stream` | 280 |
| `gemv_til03_head` / `_drain` | 104 / 32 |
| `gemv_til03_loop_i4` / `i5` / `i6` | 868 / 1,124 / 1,124 |

| Sequencer plan | Page bytes |
|---|---|
| `mono` | 3,584 (all three widths) |
| `i6_rest` | 1,560 + 2,440 |
| `i5_rest` | 1,560 + 2,440 |
| `i4_rest` | 1,304 + 2,696 |
| `split` | 1,304 + 1,560 + 1,560 |

rspq's own core takes 648 B, so an overlay has 3,448 B: `mono` does not fit,
`split` and `i6_rest` do and are generated.

## Choosing a split

`PYTHONDONTWRITEBYTECODE=1 python3 price.py` prices every grouping against
`traces/`. SIM (page DMA only), us per Pebble-25M token, 705 kernel calls:

| Pages, mixed 4/5/6-bit packs | window kept between calls | page reloaded every call |
|---|---|---|
| mono | 0 | 8,025 |
| i4 / i5+i6 | 14 | 6,281 |
| i4 / i5 / i6 | 82 | 4,137 |

- Window kept (rspq, or one sequencer list spanning the calls): the split
  hardly matters for GEMV alone.
- One sequencer launch per kernel call: small pages win, and the reloads are
  worth removing by putting more calls in a list.
- The PW6 story pack is all 6-bit, so it never switches pages.

## Use

Build needs the N64 toolchain and go (mac.local):

    N64_INST=... python3 rsplib.py build --out DIR

CPU side, sequencer: `loader/rsplib_seq.{h,c}`. Fill records with
`plan->word0[unit]` and the unit's arguments, then `rsplib_seq_run`. It owns
the RSP, so it cannot run while rspq is active.

CPU side, rspq: include the generated `rsplib_rspq.h`, register
`rsplib_ovl[]`, and issue `rspq_write(id[cmd[0]], cmd[1], six words)` using
`rsplib_rspq_cmd[plan][unit]`. `test/Makefile` shows the link.

## Test

    cd test && make && python3 run_ares.py

EMULATOR (Ares, functional only), 2026-12-04: nine mixed-width calls under all
five sequencer plans (page-load counts as expected) and both rspq plans, zero
mismatches against `pebble25_rsp_v2/gen_v2_fixture.py` references; ROM sha256
`b74ff5ff...`. Not run on a console. The GEMV kernel itself remains
SIM-PIPE-UNVALIDATED.

## Adding a kernel

1. Write the body to the ABI: state and constants in DMEM (`RSPLIB_WORK` is
   0x200 B kept per overlay; staging starts at `RSPLIB_STAGE` 0x420), arguments
   through `RSPLIB_ARG`, end with `jr ra`. Pick a driver or add one.
2. A block must assemble inside another page: no `.section`, no `break`, labels
   unique across the library. Jump targets in other blocks are
   `rsplib_blk_<name>`.
3. Add `sources` (with a slicer if it is cut from a generated file) and `units`
   to `registry.json`, then place the unit in `plans.json`.
4. Add a fixture to the test and, if it changes the call pattern, a trace.

## Limits

- Under the sequencer each plan holds up to 16 pages.
- The blocks come from `rsp/pebble_tile_gemv_v2.S` by slicing; the slicer stops
  if head or drain ever differ between widths.
- Pages of one plan must share a driver's DMEM layout; a driver with a
  different layout needs its own staging map under `RSPLIB_STAGE`.
- Pricing excludes CPU launch cost, resident/DMEM upload and overlap.
