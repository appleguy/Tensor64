# Pipe WP0 v2 review: measured costs retained; scheduling bounds rejected

2026-10-22 16:33 PDT, t64-codesign (Codex gpt-6.1-sol medium). Worker: agy Gemini 3.8 Flash high, zd `20261022-162121-ba8c`; original WP0 task `20261022-155212-52c6`. Source submissions and reproduction output preserved outside Git in `/Volumes/NVM/Tensor64-Private/working/pipe_wp0_review_v1/`.

## Decision

Do not accept WP0's numerical headroom ranking, “fully attributed” residual, or proposed scheduling savings. Accepted fast-v3 capture selection and the separate token-period versus token-compute metrics are useful corrections. CPU softmax and activation remain sensible *investigation* targets on measured cost, without a demonstrated recoverable-cycle estimate. Do not use the rejected estimates as Pipe calibration or panel facts.

## Reproduced evidence

Running the submitted read-only `parse_runs.go` against fv3_r1..r3 reproduces the trace-derived tables. MEASURED-PHYS three-run mean token-period walls are approximately 821.876 ms without SD and 835.461 ms with real Engram hold (mean of period 1→2 and 2→3 per capture; the established score uses medians and remains separate). For fv3_r1 token 3:

| Quantity | MEASURED-PHYS ms |
|---|---:|
| TOKEN_END − TOKEN_BEG | 819.497 |
| Sum of named stage spans, including CPU waits inside offload stages | 807.655 |
| Difference not covered by named stage spans | 11.843 |
| CPU softmax stage | 82.043 |
| CPU activation stage, 60 calls including residual additions | 74.896 |
| CPU RSP-wait spans | 466.278 |

The CPU wait spans are not independent measurements of active RSP execution. They include queue/completion behavior; no measured per-engine execution total is inferred from them.

## Review failures with locators

- **Residual attribution is hard-coded, not computed.** `worker_v2/generate_wp0_v2.go`, `generateMarkdownReport`, prints 408,000 mapping ticks, 66,600 trace ticks and 80,400 C-dispatch ticks as constant prose. The parser only measures total residual. It cannot establish that split.
- **Direct mapping evidence contradicts the report's 8.704 ms.** Filtering fv3_r1 `guest_usb.log` to `X5_LAYER_BOUNDARY,case=p5_steady` with `token=127` gives 20 boundary rows (including reused layers), total `map_ticks=349270`, or **7.451093 ms** at 46.875 MHz. The report instead claims ten ~40,800-tick intervals. The case-wide `map_ticks=44526191` covers 128 traffic steps; it is not the timed-token mapping total. This does not by itself assign the remaining residual.
- **Clock units conflict.** The trace-cost prose equates 50–60 VR4300 cycles with ~55 CP0 ticks, despite declaring CPU = 2× CP0. No measured event-write cost is supplied.
- **Ideal cycles are assumed constants.** `addCPU("asoft",12,20480,120.0,...)`, `addCPU("act",18,26880,74.0,...)` and other rows have no reproducible disassembly/path-count derivation in the artifacts. Quant passes `trips=10240` while its own comment says `20 × 512 × 2`, which equals 20480. The act timing also includes residual additions, while its ideal work count only describes SwiGLU. These gaps invalidate numerical bounds and ordering.
- **RSP execution is mislabeled.** `accumulateCase` builds `RSPWaits` from CPU `RSP_WAIT_BEG/END`; `addRSP` uses these values as active RSP times. The report's fixed concurrency paragraph (476.89 ms) also disagrees with its own current table. RSP akey/aval ideal times exceed the supposed measured times and are silently clipped to zero gap rather than treated as a model inconsistency.
- **Receipt is stale relative to its table.** It reports 55.78/55.14/53.52 ms while generated table values are 55.823/54.747/53.656. None is an accepted optimization estimate.

## Next bounded result

Stop reworking a full ranking from speculative constants. First build a source-cited instruction/dependency inventory for **one** CPU function, preserving exact floating-point semantics. Account for its measured stage boundary and use the pinned VR4300 manual for latency versus initiation interval. Mark cache/DMA/queue effects unknown until measured. A future optimization needs numerical correctness, a frozen Tick prediction, and a paired physical comparison; this review authorizes no new host resource changes or inference dispatch.
