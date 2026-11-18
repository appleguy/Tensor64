# Next device-exclusive layer after the lever8 RSP command probe

This is a DESIGN, not an implemented or physically calibrated exclusive
SP-DMA service probe. The existing opt-in lever8-evidence/rsp_command_stamp.py
stamps KeyDot/ValueDot start/end with the real RSP CP0 DPC_CLOCK (COP0_DP_CLOCK,
CP0 register 11), before activation DMA and after the ordinary result DMA.
The RSP writes a 16-byte record to a single reused KW0 DMEM slot only after
the normal result DMA. One extra telemetry DMAOut copies it to the CPU.
The host parity and subsequent physical 128/128, 255/255 guarded capture passed: 32 samples at 62.5 MHz DP-clock, K=0.080011 ms and V=0.086233 ms inclusive. The distinct input/output call-wall probes are built with matching null clocks and 128/128 host parity; their physical SP-DMA capture is still pending.

A command start/end bracket is INCLUSIVE of RSP computation, SP DMA
waiting, instruction stalls and queue effects; it cannot itself discharge the
device-exclusive SP-DMA or RSP service classes. A CPU enqueue/sync bracket is
even less exclusive and must not be divided by 16 chunks.

## Minimal viable SP-DMA bounds (next hardware-safe rung)

1. In one selected KeyDot or ValueDot command per sparse token, record an RSP
   clock and a unique command/bank ID just before its existing DMAInAsync
   register write, plus the first sampled SP_DMA_BUSY or SP status after
   the write. Do not add a new busy-wait path.
2. In the existing DMAWaitIdle path, at the sampled bank's original barrier,
   record the final observation of DMA_BUSY=1 (if any) and the first observed
   DMA_BUSY=0. Completion lies in that interval; it is not a hardware interrupt
   edge. A never-seen-BUSY sample has lower bound zero at observation
   resolution, not zero DMA service. Timestamp before and after the same
   existing DMAOut and return to the caller.
3. Use a clock bridge to the CPU CP0 Count domain and verify the physical
   DPC_CLOCK rate, rollover (24-bit mask, reject ambiguous wraps) and
   exception/interrupt interaction. Preserve bank identity, input byte
   length and destination. The SP queue/full and PI busy state are sampled,
   not assumed constant. The 4-KiB DMEM/IMEM map and every register live range
   must be rechecked after these edits.
4. Keep one 16- or 32-byte scratch record only, in proven-dead KW0,
   and copy after the normal output DMA; read the CPU mailbox after the
   measured token, not via USB during the PI chain. Send only sparse records
   (e.g. 16 windows for 128 tokens). Saturating overflow and missing sample
   counters are mandatory.
5. A/B/B/A with ordinary, null-clock and active probes. Require exact
   128/128 tokens/full-logit CRCs, all 255 guards, physical RDRAM high-water
   <=7,597,480 B, RSP IMEM/DMEM <=4,096 B, no DMA errors, no lost records,
   and --hold-timeout 3600 on the guarded hardware runner.
6. Attach the bounded physical SP-DMA intervals, RSP command-wall bounds,
   and separately observed queue/PI arbitration to Tick by operation,
   geometry and resource without double counting. Retain independent
   hold-out devices/ROMs; never force-fit residual token wall to an
   unmeasured service.

BLOCKING POINT: no instrumented physical DMA busy/idle bounds or
variant-specific rear-ring/ValueDot command traces currently demonstrate
physical exclusive RSP versus SP-DMA utilization. Tick certification must
remain false until that evidence exists.

## Host acceptance arithmetic and first-bank route (2026-11-18)

`rsp_sp_dma_busy_bounds.py` now tests the host-side measurement contract
without opening a device. Keep it separate from `ingest_rsp_dma_bound.py`:
the latter consumes different, whole-wrapper evidence. The two instruments
must not replace one another's denominators.

- Prefer **first KW0 body read** as the first measurement point, not an
  arbitrary rear-bank wait. Pinned source
  `benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S`
  (SHA-256 `0b05986a82267b0e7f102528bc612479bd055dd4a8c0e800ab4777fc7b5de3e6`):
  K: activation `DMAIn` line 51, 512-byte KW0 `DMAInAsync` line 68,
  original wait line 74, next issue line 83. V: activation line 331,
  1,024-byte KW0 issue line 360, original wait line 366, next issue line
  375. The overlay's own control flow places no other issue in this
  first interval. This is **not** proof of global isolation: prove
  activation really drained at the linked helper and reject any active
  queue or other SP DMA issuer for the whole measured interval. Do not
  add a serialization wait just to pass the gate.
- Capture DP24 immediately before and after the existing length-register
  write, immediately before the **last** read of BUSY=1, and before and
  after the first ordered terminal BUSY=0 read. Preserve attribution to the
  first KW0 request at that wait; an idle sample in the wrong bank or before
  the write has taken effect is not evidence. A never-seen-BUSY row is
  permitted only with independently verified terminal ordering.
- In unwrapped DP ticks, with issue bracket `[I0,I1]`, last BUSY read
  preceded by `B0`, and terminal idle read followed by `Z1`, bound
  issue-to-idle by `[max(0, B0-I1), Z1-I0]`. Use lower bound 0 if BUSY
  was never seen. The clock *before* the idle read is not a lower bound on
  completion. An independent, unwrapped CPU Count envelope must bound the
  complete aperture using a conservative rational upper clock ratio plus
  clock-domain slack; reject if that bound allows 2^24 ticks or the observed
  sequence cannot fit it. A small modulo delta by itself is not a wrap
  check. Physical conversion must also account for sub-tick aperture and
  clock calibration uncertainty.
- A 32-byte record budget fits five 32-bit stamps plus three metadata
  words; CPU Count duration can be captured on the CPU side by command ID.
  This is a budget, **not** a register lifetime/DMEM/IMEM proof. Do not
  write into KW0/KW1 until after the last live use; instrument a null
  variant with the same control and storage footprint to measure the
  perturbation. Until ID, placement, ownership, ordering and clocks are
  verified on an admitted linked image, no capture can establish even
  issue-to-idle wall on target.

Even a valid bound includes issue, queue/front-end and arbitration time; it
does not prove exclusive SP bus occupancy or RSP-only compute. Do not feed
it as an additive device price or recompute a passing Tick certificate from it.
