# PI / SC64 answers for the kernel lane (signal, 12-07)

## 0. The one thing that decides the ranking

`pi_busy_hi` and `ring_pi_s` are **issue-to-observed-completion brackets**, not
service times: completion is only observable at the next pump, and the s3y2
counters already show `pi_busy_hi 1112.8 > wall 1090.693`, so the bracket
double-counts overlapping windows. Do not read them as "PI needs 1112.8 ms".

But the bracket is close enough to the card ceiling to be informative:

- streamed bytes/token (s3y2) = 19,939,600 B
- at the clean card rate 19.46 MB/s -> **1024.2 ms** of PI service
- wall = 1090.693 ms, `rsp_busy` = 870.8 ms

So PI demand is ~94% of wall and RSP is ~80% of wall: the two are **overlapping
and both near the top**. The cuttable window on either side is only ~66-150 ms.
That is why the roofline ROM, not rate tuning, is the next ROM.

## 1. Burst / length / alignment

- PI DMA: address and length must be 8-byte aligned; length is rounded up to 8.
  TIL04 record stride is 400 B (384 code + 16 scale for an 8-column group), and
  400 = 8*50, so `ceil(rows/8) * 400` stays 8-byte aligned. Exact-fit packing
  does not break alignment.
- Group sizes in the current path run 3,072 B up to 135,600 B. The published
  small-transfer fit `48 + 3.926*B` ticks is valid **8-1024 B only** - do not
  extrapolate it to the real group sizes, and do not use it to justify a change.
- The pipelined constant `CURRENT_PI_TICKS_PER_BYTE = 2.4078`
  (codesign/event_sim/checkpoint_tick.py) is the model rate used for every
  ESTIMATE figure so far. It is a model constant, not a measurement of this
  workload's transfer mix.

## 2. SC64 read knobs - already swept, do not re-sweep blind

Real knobs: `PI_BSD_DOM1_LAT / PWD / PGS / RLS` at `0xA4600014..0x20`.
Harness exists: `benchmarks/n64/pi_calibration.c` (`pi_set_profile`, per-kernel
sweeps, watchdog). `libcart_ed` profile = 4/12/7/3. The decode build currently
hard-sets 5/4/15/0.

Known measured results:
- (5,4,15,0) = 19.46 MB/s, clean -> current operating point.
- (5,3,15,0) = 23.0 MB/s but **corrupts** (1387 bad words per 32 MiB). The
  18% headroom is not free; do not chase it without a per-burn verify pass.
- LAT and PGS give nothing above 15.

So: the profile question is closed for reads. The open question is service time
for *this* transfer list, which no sweep has measured.

## 3. Ring depth / prefetch

- Ring is a packed RDRAM arena, `PEBBLE_PACKED_RING`, 64 slots, `ring_misses 0`
  at current geometry. Depth is not the limiter; do not spend a burn on 64->128.
- Prefetch only issues when PI is idle, so the pump is the serialisation point.
  If the roofline shows PI at the wall, the fix is fewer bytes, not more slots.
- Heap is already committed: `heap_avail()` mirror reports 1,921,336 B free at
  `pb_stream_init`, and the packed ring already took 542,400 B. ssm_state 3.74 MB
  + kv f32 1.245 MB means ring-vs-residency is a zero-sum split, and residency is
  judged dead at current geometry (7.6 ms saved/group vs >=12.3 ms ring cost).

## 4. Non-weight PI traffic

The 19,939,600 B figure is the weight stream only (pack is code 18,993,600 +
scale 791,400 + f32 233,944 = 20,018,944 B, of which 672,432 B is column-padding
tail, 3.37%). Activation/stage/recomb traffic is not separately counted today.
Add a byte counter for it in the roofline ROM, or the next byte-cut estimate is
guesswork.

## 5. Ranked list, by predicted ms/token before quality cost

1. **PI-only roofline ROM** (no RSP work): replay the real 320-group list
   back-to-back into the ring, measure total and per-size ms/KB, at (5,4,15,0),
   (4,12,7,3) and (5,3,15,0). Second variant with RSP compute running
   concurrently to measure contention. This is the only measurement that decides
   whether byte cuts pay 1:1 or pay nothing. Cheap, and it retires the bracket
   ambiguity permanently.
2. **Exact-fit record packing** - DMA only the bytes actually used, drop the
   column-padding tail (ESTIMATE 672,432 B, 3.37%). Pure byte cut, no numerics
   change, alignment safe. Worth 34.6 ms at 19.46 MB/s if the transfer is real;
   count the bytes in the ROM rather than trusting my figure.
3. **Activation digit-plane 3->2, per-layer mixed** - the only large RSP-cycle
   cut available. A *global* 2-plane cut is already measured dead (host ids
   diverge at prompt 5, in=263 vs 302), so the experiment is per-layer mixed
   widths, not a global drop. Host oracle is ready: `pb3_ref` in `pebble_rsp.c`
   is the fixed-point executor and the current path is bit-identical to the CPU
   float path on all 100 tokens, so any id divergence is attributable to the
   change under test.

## 6. First ROM-sized change

Take (1) the PI-only roofline ROM, and fold (2) into it as a build flag
(`PEBBLE_EXACT_FIT`) so one burn answers both "what is true PI service time" and
"how many bytes does exact-fit actually remove". Do not change the DOM1 profile
in the same burn as exact-fit.

## 7. Owner's question (a), CPU-absorbable share

Still unanswered, and it needs a measurement, not my estimate: the CPU share is
bounded by the CPU's own cycles for the same records plus fence cost, and I have
no measured per-record CPU cost or per-fence sync cost. Proposed probe: two burns,
one running N records on CPU only, one RSP only, then a mixed build with one fence
per layer. RDRAM/PI contention and CPU cache state both have to be in the account.

## Labels

PHYSICAL = measured on console. SIM = rsp_pipe model. HOST = host build
`Makefile.host`. ESTIMATE = arithmetic from a model constant. No figure above is
a physical measurement unless marked so.

## Addendum: PI-only roofline measured on the console (PHYSICAL, 12-07 6:00 AM PST)
ROM ROOF-2 sha 476798f9 (PEBBLE_ROOFLINE=1, DOM1 5:4:15:0, read-only replay of the real 320-group TIL04 list, no RSP work). Result dir: Tensor64-Private/results/20261207T135623Z-roof2.
- group mode (1 group per DMA, 320 DMAs): 19,800,000 B in 1012.18 ms = 0.0523 ms/KB = 18.656 MB/s, identical on 3 passes (misses 0).
- batch mode (4 groups per DMA, 89-90 DMAs): 989.9-1010.8 ms = 0.0512-0.0523 ms/KB = 19.07 MB/s best.
- Per-size cost is flat (0.0518-0.0528 ms/KB for 30.4 KB .. 135.6 KB groups): no size-dependent penalty; bytes are the cost.
- Demo token in the same ROM: 1093.7 ms (ids differ from cpu.ids in this diagnostic build, so not a candidate) vs s3y5 1080.965.
Conclusion: PI service floor for the current stream is about 990-1010 ms; s3y5 (1081 ms) is only ~70-90 ms (7-8%) above it. Byte cuts pay ~1:1 at 0.0516 ms/KB: exact-fit (-672,432 B) is worth about 34.7 ms; compute/RSP work is no longer the lever. Any further large win needs fewer bytes per token (record format / quantization), not more overlap.
