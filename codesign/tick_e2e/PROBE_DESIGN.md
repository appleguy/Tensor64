# Proposed minimum exclusive attention RSP-chunk + sampled SP-DMA overlap probe

**Design only; no ROM edits, SC64, flash, or console actions.** Source read:
`benchmarks/n64/kernels/rsp_attention_kv.S`, especially `KeyDot_Run`
`.Lk_chunk` and `ValueDot_Run` `.Lv2_chunk`. A new probe must be an
*opt-in paired experimental build*, not a new live Tick calibration until
its control and held-out checks pass.

## What physically exists and what cannot be inferred

- The source kernel performs **16 KeyDot** or **8 ValueDot** bank iterations
  per attention half-command. It `DMAInAsync`-prefetches a following bank,
  `DMAWaitIdle`-fences the bank required for the current iteration, then
  computes on RSP vector registers, emitting its normal `DMAOut` when done.
  The Tick graph has **5,120 Key + 2,560 Value = 7,680** RSP chunk operations
  per full reference token. Its **7,680 bank DMAs are already priced** with
  conditional synthetic BUSY-lower observations.
- The RSP-readable **24-bit DP clock** through COP0 can time
  RSP-internal intervals. Use a masked modulo-`2^24` subtraction.
  Validate clock rate, wrap behavior, reads/stalls and counter availability
  in the actual build; never equate it with CPU CP0 Count without a bounded
  clock-bridge observation. Individual chunks should be much shorter than
  one clock wrap, but this must be checked and recorded, not assumed.
- The production overlay's saved `KV_STATE` occupies **0xB00 bytes**
  of DMEM, including `KA`, `KW0`, `KW1`, `KO`. Both IMEM and DMEM
  approach their 4-KiB limits. **Do not allocate a 4-KiB trace buffer or
  spill into active bank storage.** The actual linked overlay size and
  every register live range need an audit before any instrumentation ROM.
- SP DMA **completion has no exact timestamp** in this evidence.
  `DMAInAsync` issue is observable; the existing SP status polling can
  supply last-`BUSY` and first-observed-`IDLE` bounds. CPU enqueue/sync
  timestamps are inclusive command windows, not substitute RSP boundaries.

## Smallest experiment to resolve chunk service

1. **Sample one Key and one Value chunk per logical token**, rotating a
   deterministic index across the 16 Key and 8 Value positions and across
   layer/half-command identities. This gives coverage without logging all
   7,680 events. Predeclare the sample schedule from token/command indices,
   not wall time. Repeat at least twice with separate held-out token traces,
   both PI idle and interrupt-chain streaming; retain per-class first/middle/
   last position distributions and all excluded/censored records.
2. At the selected chunk, record `t_compute_begin = DP_CLOCK & 0xffffff`
   **after the required bank's DMA wait and after the next asynchronous
   prefetch issue**, immediately before the first vector/scalar body
   instruction. Record `t_compute_end` immediately after that chunk's
   final accumulator/store, before the next wait/loop overhead. The modular
   difference is an **RSP compute-body interval**, including any stalls
   during that interval; it is not an exclusive processor-utilization
   counter if a shared-bus stall is included. Record a null-bracket control
   with the same added instructions/code placement to quantify timestamp
   self-cost and perturbation.
3. Preserve the original `DMAInAsync` and `DMAWaitIdle` sequence. At
   issue, record `t_dma_issue`; at the existing wait, capture the
   last-observed-`BUSY` and first-observed-`IDLE` clock readings without
   inventing a completion edge or adding an extra poll loop. DMA completion
   lies after a recorded busy sample and no later than the first idle
   observation; if busy was never observed, its lower duration is **zero
   observational resolution**, not zero service. Capture `SP_STATUS`
   at compute-start/end to identify *possible* DMA/compute overlap. A
   pending engine/queued DMA and counter read may differ from actual RDRAM
   grant timing: retain an explicit ambiguity flag.
4. Keep the selected timestamps in a minimal **audited GPR pair/short
   scratch lifetime**, never a full-token buffer. After the normal blocking
   result DMA completed and the source bank is dead, reuse a **reclaimed**
   16- or 32-byte segment within `KW0/KW1` DMEM for one compact record
   (chunk ID, sample status, masked DP times/delta, DMA bounds). Emit one
   extra short SP DMA to a reused CPU-visible audit mailbox **after** the
   measured body, and copy/aggregate it before a subsequent kernel
   overwrites the mailbox. Do not claim free registers, free DMEM, or RDRAM
   headroom until compiler/map/live-range and lease validation proves it.
   A single reused mailbox plus existing telemetry aggregate is preferred
   to retaining 128-token raw arrays in DMEM. If no safe scratch/liveness
   window or free IMEM instructions exist, reduce sampling to a
   command-at-a-time *standalone* probe with the same production body;
   do **not** silently overwrite activations/results or expand a 4-KiB
   overlay.
5. Measure body clocks and the *separate* sampled DMA occupancy interval
   for Key/Value with per-shape counts, not by taking an inclusive
   enqueue-to-sync time and dividing by 8 or 16. Reject samples with
   ambiguous wrap, overwritten mailbox, racing PI reset, missed poll
   edges or silent trace loss. Only after validation assign Tick chunk
   prices to 5,120 Key and 2,560 Value events. Do not double-count the
   separately modeled bank SP DMA event or group-wall scope.

## Perturbation, controls, and acceptance

- Costs to quantify: added `mfc0` reads, hazard/branch slots, scalar
  delta arithmetic, live-register spills if needed, one short telemetry
  DMA per selected command, CPU mailbox/cache access, and **changed IMEM
  code placement**. The short record DMA is after the sampled body, but
  can perturb following PI/SP DMA arbitration, so its effect is not
  automatically zero. Reuse the same linked overlay layout in the
  null-bracket controls where possible. No claimed perturbation
  magnitude without measured ABBA controls.
- Require physically matched **plain / null-bracket / instrumented /
  null-bracket / plain** conditions, with pinned ROM/ELF hashes,
  clock/DOM1, text alignment, bank SHA/extents, route/token source,
  sampling schedule and logs. The instrumented and plain ROMs must be
  identical outside their audited trace delta, or the comparison is
  classified as a layout-confounded sensitivity.
- All 128 timed tokens retain exact **128/128 token IDs and full-logit
  CRCs**, zero dropped records, all RSP/DMEM/RDRAM guard checks, and no
  stale/mismatched command ID. A static link map must show **IMEM ≤4096B,
  DMEM ≤4096B**, and prove that reused scratch is dead before telemetry
  writes. Clock wrap and last-busy/first-idle ordering must pass every
  accepted sample; censored DMA results remain labeled bounds.
- Pre-register a perturbation budget: instrumentation should add
  **≤1% token-wall** relative to *matched* controls or else redesign
  the sampling. This is a proposed acceptance criterion, not a measured
  result. Compare null-bracket and instrumented variants to isolate
  read/record costs and include their measured uncertainty in every
  chunk-service estimate. Never subtract a held-out 777/778-ms token
  wall to manufacture a chunk price.
- Fit Key and Value body distributions on a training partition only;
  reserve different physical run(s), token indices and PI-load states
  for **held-out chunk-interval verification**, and require the
  resulting **full G3 Tick replay ≤3% relative error on every
  preregistered supported held-out configuration**, not just the default.
  The 4096-align and alternative-ring runs remain unsupported until
  placement/ring/queue semantics are actually represented and measured.
  Do not mark the experiment PASS based on coincidentally matching
  total token time with other unpriced services still zeroed.

**Decision:** The smallest defensible approach is a **sparse RSP DP-clock
sample around actual Key/Value compute bodies paired with sampled
DMA-issue/first-idle bounds**, using post-body reuse of dead bank DMEM and
a proven small mailbox, not a full on-RSP trace buffer or CPU queue-wall
subtraction. It is a *design*, not a measured service price.
