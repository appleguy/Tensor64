# The 823 ms CPU share is mostly hidden: the token is PI-stream bound

Date: 2026-12-08 (PST). Author: DS4 (Pebble lane). Evidence class: PHYSICAL.

## Question

After the E3/PWD-3 adoption the production ROM reads 924.6 ms/token. The
per-token CPU time (`cpu_ms`, the guest's own CP0 ticks outside RSP waits)
averages 857 ms, and the recombine loop is the largest single CPU item
(`recomb_ms` 515.8). How much of the token would disappear if that CPU work
did not exist?

## Method

Build the identical production recipe with `PEBBLE_RECOMB_SKIP=1` (the existing
timing probe: it keeps the ring-pump cadence and drops the integer recombine),
`ROM_BUILD_ID=s3y10-d3-sr-recombskip`, clean `obj_recombskip`. ROM sha256
`010971a2…`. Run it on the same cart, E3fix gateware `ceea59df`, PI timing
`(5,3,15,0)`, with the standard physical demo runner.

Receipt: `mac.local:~/T64-build/scan32-v4/benchmarks/n64/pebble25_demo/runs/recombskip_20261208`.

## Result

| per token | production `b8bf8fb7` | recomb-skip `010971a2` |
|---|---|---|
| ms/token | 924.6 | **882.4** |
| recomb_ms | 515.8 | 14.3 |
| stage_ms | 81.9 | 207.4 |
| RSP wait_ms | 100.7 | 702.4 |
| RSP busy_ms | 621.1 | 790.9 |
| scan_ms | 439.2 | 577.3 |
| stall_ms | 39.4 | 163.8 |
| PI busy hi_ms | 840.7 | 831.6 |

Dropping the whole recombine loop saves **42 ms**, not 516: the CPU work was
running under the PI weight stream. With the CPU idle the pipeline becomes
RSP-wait bound (702 ms of waiting) but the wall time only falls to 882 ms.

The PI stream is the floor. The pack reads 18,338,496 B/token; at the measured
22.86 MB/s that is 802 ms, and the guest's own PI busy counter reads 831-841
ms/token in both ROMs. 831/925 = 90% of the token.

The recomb-skip run stopped after 82 tokens because the garbage activations
emit token 0 early (per-prompt stop), so use its timing only, not its ids.

## What this means

- Cutting or moving CPU work alone buys at most ~84 ms (the current
  CPU/PI non-overlap). Micro-optimising recombine is not the lever.
- The levers that move the floor:
  1. **Bytes per token.** 18.34 MB read every token is 90% of the wall time.
     Lossless per-layer digit planes (fewer digits on layers that keep ids
     160/160) and two-token speculative decode both attack this directly.
  2. **PI read rate.** 22.86 MB/s at a 5-cycle pulse is ~8.2 cycles/word
     effective, i.e. ~3.2 cycles/word of overhead beyond the pulse. If an E4
     gateware variant can shave that, the stream time falls proportionally.
- `RESULT.md`'s "823 ms CPU/model share" should be read as CPU work that is
  mostly hidden, not as removable wall time.

## Caveats

- One recomb-skip run, 82 tokens, garbage text; production numbers are the
  mean of 160 tokens across three runs (924.606 / 924.608 / 924.597).
- The 3.2 cycles/word overhead is arithmetic from soak numbers, not yet
  isolated by a probe.
