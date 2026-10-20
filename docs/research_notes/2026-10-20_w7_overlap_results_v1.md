# W7 CPU+RSP+PI overlap probes: physical results v1 (2026-10-20, t64-codesign)

Evidence class: **MEASURED-PHYS** (physical N64 + Expansion Pak + SC64, under `sc64_session`), except where marked ANALYTIC.
Owner authorization: selector 10:53 PDT "Run once fix lands". Build receipt and review: `2026-10-20_w7_overlap_build_receipt_v1.md`
(review section `d908ba5`). ROM A `f0a2ef5e...`, ROM B `34152a9e...` (zhash, unchanged). Predictions frozen before the runs:
`w6_round_20261020/lead_prior_t64codesign.md` + panel answers C/F (committed before 10:57). Decoder: X5 v3 lineage (`8e73370`),
L255-shape core, 127 prefill tokens + 1 timed decoded token, one repetition per case per session.

## Sessions

Batch 10:57-11:24 PDT, A/B interleaved, stop on first failure, no retry. Captures:
`/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/` (batch log `batch_20261020-105751.log`).

| Session | Capture | Result |
|---|---|---|
| A1 / A2 / A3 | `20261020-105751_a_s1`, `20261020-110648_a_s2`, `20261020-111546_a_s3` | strict verifier PASS (SRAM CRC-checked) |
| B1 / B2 | `20261020-110354_b_s1`, `20261020-111251_b_s2` | strict verifier PASS |
| B3 | `20261020-112149_b_s3` | **FAILED**: guest `ERROR,X5_STEP,step=decode_mismatch,case=p5_ring_irq,rep=0,id=-1,expected_id=1441,crc=011ffca6,expected_crc=5cd33d22,pass=127`; AUX teardown reboot OK, console recovered, no reset needed. Runner stopped at the ERROR line, so no SRAM capture. |

Aggregates: `captures/summary_a.json` (3 sessions), `captures/summary_b_2of3.json` (B1+B2 only).

## ROM A: decode schedules (ms per decoded token, median of 3 sessions; session spread <= 0.2 ms)

| Case | ms/token | vs control | Key counters (A1) |
|---|---:|---:|---|
| `ctrl_resident` | 429.6 | 0 | wait_gemv 196.6, wait_head 31.6, wait_key 8.4, wait_val 8.5 ms; 66 GEMV cmds |
| `p1_head_pipe` | 423.7 | **-5.9** | key/val waits 16.9 -> 2.4 ms; 259 RSP waits (vs 91) eat most of the gain |
| `p2_ffn_chunk` | 397.5 | **-32.1** | wait_gemv 101.6 + wait_ffn 58.6 ms; 138 GEMV cmds |
| `p6_head_ffn` (P1+P2) | 391.0 | **-38.6** | savings roughly additive (-5.9 + -32.1 = -38.0) |
| `p3_cpu_share` (scored, 1/32 tail per amendment) | 646.8 | **+217.3** | cpu_rows 357.5 ms for 786,432 MACs; wait_gemv 196.6 -> 53.8 ms |
| `p3_cpu_rows32` (unscored control) | 820.5 | +391.0 | cpu_rows 585.8 ms; wait_gemv 0.1 ms |

P3 reading: the overlap works (RSP GEMV wait drops by ~143 ms under the CPU rows), but the CPU INT4 GEMV ran at
**~2.2 MMAC/s** (786,432 MACs / 357.5 ms) while the RSP streamed, against the ~3.6 MMAC/s standalone rate the prior used, so
the CPU tail becomes the critical path of every split GEMV. ANALYTIC consequence: at 2.2 vs the RSP's 120.7 MMAC/s (prompt
fact) the optimum CPU share is ~1.8% of rows and could save at most ~3.5 ms of the 196.6 ms GEMV wait, less than the extra
syncs it costs (115 vs 91 RSP waits); the CPU should not take GEMV rows in this decoder. The CPU stays useful for the
non-GEMV work it already does (softmax, SwiGLU, epilogues), which is exactly what P1/P2 overlap.

## ROM B: PI ring and contention

| Case | ms/token (B1, B2) | vs control |
|---|---:|---:|
| `x5g3_ring_cr` (polled ring, control) | 491.9, 491.9 | 0 |
| `p5_ring_irq` (PI-interrupt-chained ring) | 469.6, 469.6 | **-22.3** in the 2 passing sessions |

**P5 is not correct yet: 1 of 3 sessions returned a wrong decode** (id -1 = an error return inside the timed window, where
`w7_log` counts but suppresses error lines, `w7_common.h:32`, so the failing step is unknown). Candidate cause (ANALYTIC, from
reading): `ring_pass_start(&chain.ring, ...)` in `stream_prepare_layer` (`w7b_main.c` ~361) mutates ring state with the PI
interrupt live and outside `p5_polling`, so the ISR's `w7_chain_may_issue` can act on half-updated state and issue a load into
a slot still in use. Diagnosis needs a ROM change (latch the first in-window error and chain state; guard shared-state
mutation from the ISR). The -22.3 ms is the overlap value P5 can deliver once correct, not a usable result yet.

P4 contention matrix (median over B1, B2 of the per-window median, % of the component's rate alone):

| Pair | % of alone |
|---|---:|
| R (RSP GEMV) with Cm (CPU memory) | 96.7 |
| R with P (PI DMA) | 99.6 |
| R with Cm+P | 96.8 |
| Cm with R | 93.8 |
| Cm with P | 97.7 |
| Cm with R+P | 91.8 |
| P with R | 98.7 |
| P with Cm | 98.4 |
| P with R+Cm | 97.7 |

All three engines keep >= 91.8% of their standalone rate running together. RDRAM bandwidth contention is small; the RSP
is the least affected, the CPU the most.

## Answers to the owner's ~21:00 10-19 question (MEASURED-PHYS unless marked)

- **CPU alongside RSP:** yes for non-GEMV work (FFN chunk pipelining -32 ms, with head pipelining -39 ms, ~9% of the
  token); no for sharing GEMV rows (+217 ms at a 1/32 share: CPU GEMV slows to ~2.2 MMAC/s under RSP traffic).
- **Keep PI busy:** chaining PI loads from the interrupt saves ~22 ms/token (4.5%) on the streamed decoder, but needs a
  correctness fix before use. **Keep RDRAM busy:** the three engines barely slow each other (<= 8%), so RDRAM bandwidth is not
  the binding constraint at these loads; per-command RSP overhead and CPU compute rate are.

## First look against the frozen lead prior (informal; formal scoring with the W6 panel later)

P1 prior -18 [-28, -6] vs -5.9 (just outside); P2 -33 [-48, -15] vs -32.1 (hit); P3 +4 [-6, +20] vs +217.3 (miss: CPU rate
under contention); P5 470 [462, 485] vs 469.6 (hit, 2 sessions; correctness failure not predicted); P6 -51 [-75, -25] vs
-38.6 (hit); P4 pairs given in the prior all inside their ranges.

## Open

- ROM B v2 (owner decision pending): latch in-window errors, guard ring mutation from the PI ISR, both busy bits; then B x3.
- Runner: on a guest ERROR, still capture SRAM before teardown (the B3 telemetry for the pre-failure cases was lost).
- SIM: replace the CPU GEMV rate under RSP overlap (2.2 MMAC/s) and add the P2/P6 overlap terms (SIM v2.4).
