# Pack residency vs ring depth: the 8 MB RDRAM budget at 25M

Date: 2026-12-08 (PST). Author: DS4 (Pebble lane). Evidence class: PHYSICAL.

## Why

The token reads the whole 6-bit pack every step: 18,338,496 B/token at
22.86 MB/s = 802 ms of PI stream (90% of the 924.6 ms token). RDRAM is the
only memory that can serve a weight without PI traffic, so every byte moved
from the stream into RDRAM is worth 43.9 us/token. This note measures what
that trade costs today.

## The budget (from the console run's own mem rows)

`PEBBLE_BOOT mem=8388608` — the test console has the expansion pak. Of the
8 MB, `PEBBLE_MEM` and the residency/stream rows give:

| owner | bytes |
|---|---|
| mamba recurrent state (6 layers x 19 heads x 64 x 128 floats) | 3,735,552 |
| record scales (preloaded, `PEBBLE_SCALES_RESIDENT`) | 1,028,088 |
| KV for 50-token context | ~486,400 |
| FP32 constants (`kind==1`) | 233,944 |
| conv state + workspace/slab + tables | ~300,000 |
| RSP staging slots (3) | 139,264 |
| read-ahead ring (14 groups of 130,176 B) | 1,822,464 |

At `pb_stream_init` the ring saw `avail=1,914,048` and took 14 groups; the
residency hook then saw `free=91,576` and kept nothing (`resident=0`).

## Experiment: give 1.2 MB to residency out of the ring

`PEBBLE_RESIDENT_BYTES=1200000`, same production recipe, build id
`s3y10-d3-sr-res12`, ROM sha256 `7c90e0bb…`, receipt
`runs/res12_20261208`.

| per token | production `b8bf8fb7` | res12 `7c90e0bb` |
|---|---|---|
| ms/token | 924.6 | **1088.7** |
| resident | 0 | 1,157,632 B (1 tensor) |
| ring groups | 14 | 5 |
| PI stream bytes | 18,338,496 | 17,229,504 |
| PI busy hi_ms | 840.7 | 794.4 |
| stall_ms | 39.4 | **213.9** |
| stage_ms | 81.9 | 256.9 |
| RSP wait_ms | 100.7 | 172.2 |

Residency did exactly what it promises on the stream (-1.16 MB, PI busy
-46 ms) and still lost 164 ms: the ring shrank from 14 to 5 groups and the
stalls ate 4.5x what the bytes saved.

## Why the ring is load-bearing

The CPU runs in long bursts (a mamba scan is ~73 ms; recombine per group is
~3 ms). During a burst the DMA can only keep running while the ring has
room: 14 groups = 1.82 MB = 80 ms of stream, i.e. about one scan burst. At
5 groups = 0.65 MB = 28 ms, every scan starves the DMA, and the CPU then
stalls on the refill. The ring is not slack: it is the overlap buffer that
keeps the 802 ms stream and the 857 ms CPU inside a 925 ms token.

Consequence: residency must be paid for with memory freed from somewhere
other than the ring. The only block big enough to matter is the mamba
recurrent state (3.74 MB, 47% of the model's RDRAM). Making it bf16 would
free 1.87 MB (82 ms of stream at today's rate, plus halved scan traffic),
but it changes the recurrent state's precision and needs its own ids gate.

## Also in this pass

- PWD 2 is not marginal: every word of the 32 MiB readback is wrong
  (8,388,608/8,388,608) at 64 KiB, 4 KiB and 256 KiB DMAs and with a shifted
  start. PWD 3 reads 0 bad at 22.86 MB/s, which is ~98% of the `lat+pwd`
  pulse limit (measured 4.1 PI clocks/word vs 4.0 theoretical). The PI rate
  has no headroom left at this timing; only bytes or a faster pulse (E4)
  move it.
- Ares reproduces the production ROM's stage split closely enough to iterate
  CPU work without the cart: recomb 602.6 vs 515.8 ms, scan 404.7 vs 439.2,
  total 981.9 vs 924.6. Use it for relative recombine/scan changes and gate
  the winner on the console.
