# A2 CDB3-MoE: physical evidence and frozen SIM comparison (2026-10-22, rewritten 10:xx PDT)

**Status: P1, D, P2G, P3, P3p n=3 and P1G n=5 strict PASS. Result: the CPU FP32 router costs +0.108 ms/token when it runs inside
the PI fence waits and the kernels keep their I-cache placement (P3p); A2 keeps the CPU router.** Supersedes the 06:2x
single-session version (98a9292). Every number is labelled MEASURED-PHYS, SIM or ANALYTIC. Raw captures stay private under
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/`. Scorer: `codesign/couse_study_v1/score_a2_physical_v1.py`
(one timing metric = trace wall, mean of TOKEN_BEG periods 1-2; SRAM ms/token is a separate metric and is never compared with the
bands). Frozen SIM: A2 spec 8dffd75 / `codesign/couse_study_v1/frozen_probes.json` 4cfe72b, frozen 2026-10-21 23:5x PDT. No refit.

## What was run

Shape for every A2 ROM: CDB3 g5l2 (5 groups x 2 layers x 2 loops), shared FFN 704 + 1 of 10 experts F640, top-1, route from the
previous token (prev_token_early, after group 0 loop 0 layer 0 shared FFN), synthetic deterministic weights (no quality claim).
Cases per session: `p5_steady`, `p5_sd8_hold_steady`, `p5_sd8_sched_steady`; each strict PASS = 4 timed tokens bit-exact vs the
host oracle (token ids + logits CRC32), guest error list empty, max PI DMA in flight 1. Only sessions with sc64-info
"64DD mode: Disabled" are scored (fdf2d6f: the 64DD IPL map covers SDRAM 0x3BC0000 + 4 MiB, i.e. A2 layer-9 weights).

| Variant | ROM SHA-256 (prefix) | What differs | Sessions (strict PASS) |
|---|---|---|---|
| D | fab2144e | same-generation dense stand-in control | r1_D, r2_D, r3_D |
| P1 | db77a203 | synthetic routes (hash), no router GEMV | r1_p1_attempt2, r2_P1, r3_P1 |
| P1G | 55bc4288 | P1 + `--moe-gap 4:4624512` (c5c6746) | P1gap_r1..r3 (+ r4 drift control in v8) |
| P2G | 100c0a3f | real FP32 512x10 router per layer (quantized x, exact sums) + `--moe-gap 4:4624576`; all 10 routes in ONE block at g0 r0 l0 | P2gap_r1..r3 |
| P3 | b173a034 | P2G + `--a2-router-defer` (97d22ca): same router in 128-element chunks inside the PI fence waits, per-layer issue gate, token_end deadline | P3_r1..r3 |
| P3p | 560002b6 | P3 + `--text-pad 12288` (54c32a9/bbfc2dc): every e2e_core kernel back at its P2G I-cache index | P3p_r1..r3 (v9) |

## Results (MEASURED-PHYS medians, n=3; range in brackets)

| Variant | p5_steady ms/token | hold ms/token | sched ms/token | sched-hold per session | RDRAM high-water B |
|---|---:|---:|---:|---|---:|
| D | 933.335 [0.046] | 953.051 [0.134] | 942.062 [0.039] | -11.067, -10.989, -10.894 | 7,932,624 |
| P1 | 936.096 [0.082] | 956.384 [0.039] | 946.579 [0.065] | -9.822, -9.831, -9.788 | 7,924,104 |
| P1G | 936.128 [0.122] | 956.391 [0.011] | 946.524 [0.133] | -9.958, -9.868, -9.836 | 7,924,104 |
| P2G | 950.102 [0.012] | 969.603 [0.070] | 959.869 [0.041] | -9.768, -9.697, -9.758 | 8,133,808 |
| P3 | 945.476 [0.050] | 962.419 [0.096] | 955.666 [0.173] | -6.900, -6.682, -6.702 | 8,140,448 |
| P3p | 936.794 [0.024] | 956.499 [0.069] | 946.538 [0.140] | -9.998, -9.844, -9.907 | 8,152,736 |

P1G drift control: r4 (batch v8) and r5 (v9) give hold 956.385 median over 5 sessions, range 0.027 ms across ~1.7 h (MEASURED-PHYS).

All RDRAM high-waters are under the 8,357,228 B owner stretch limit (P2G 223,420 B under, ANALYTIC subtraction); the P2G/P3 extra
over P1 is the FP32 router table (2G x E x 512 x 4 = 204,800 B, ANALYTIC).

### Frozen SIM scoring (hold case unless stated; no refit)

| Comparison | SIM (8dffd75) | MEASURED-PHYS | Residual | Verdict |
|---|---:|---:|---:|---|
| P1 hold | 956.52 [955.32, 958.52] | 956.384 | -0.136 | HIT 3/3 |
| P1 p5_steady | 935.94 [934.97, 938.94] | 936.096 | +0.156 | HIT 3/3 |
| P1G hold (layout-only change) | same as P1 | 956.391 | -0.129 | HIT 3/3 |
| P2G hold | 958.90 [957.02, 962.61] | 969.603 | +10.703 | MISS 0/3 |
| P2G p5_steady | 939.51 [936.70, 945.08] | 950.102 | +10.592 | MISS 0/3 |
| P1 - D (paired by round) | +2.56 | +3.312 (3.281, 3.312, 3.398) | +0.752 | ANALYTIC difference of MEASURED-PHYS |
| P2G - P1G (paired) | +2.38 | +13.219 (13.219, 13.174, 13.240) | +10.837 | MISS |
| P3 hold | 958.90 [957.02, 962.61] | 962.419 | +3.519 | HIT 3/3 (for the wrong reason, see root cause 3) |
| P3 - P1G (paired) | +2.38 | +6.028 (6.080, 6.028, 5.973) | +3.646 | MISS |
| P3p hold | 958.90 [957.02, 962.61] | 956.499 | -2.401 | MISS 0/3 (below the band) |
| P3p p5_steady | 939.51 [936.70, 945.08] | 936.794 | -2.716 | HIT 3/3 |
| P3p - P1G (paired) | SIM +2.38; ANALYTIC +0.3 [-0.5, 1.0] (frozen v2 2aba27b) | +0.108 (0.129, 0.108, 0.049) | SIM -2.274; ANALYTIC -0.19 | SIM MISS, ANALYTIC HIT |
| P3 - P3p (I-cache alias alone) | 0 | +5.924 (5.951, 5.920, 5.924) | +5.924 | layout effect |
| P3p token-boundary PI gap | ANALYTIC 23.3 [22.5, 24.5] | 22.98-23.13 (P1G 23.00) | | HIT |
| P3p quant stage per pass vs P1G | ANALYTIC 0.0 [-0.1, 0.1] | -0.03..+0.02 on all 20 passes | | HIT |

P1G = P1 within 0.03 ms on every case: moving group-4 layer-1 past the USB window is timing-neutral (MEASURED-PHYS).

## Root causes

1. **P2 decode_mismatch (fixed, MEASURED-PHYS 3/3 after the fix).** libdragon `usb_sc64_write` PI-DMAs every `debugf` line to
   cart offset 0x3800000 (`DEBUG_ADDRESS`) before the SC64 USB_WRITE; the P2 image had an expert of layer 9 spanning that address,
   so logging overwrote weights (KSEG1 slot CRC of only that expert differed; 19 other slots matched; objdump `lui 0x1380`).
   Fix c5c6746: the builder refuses any runtime-read byte in the window and `--moe-gap` pads the image past it. P2G: tokens and
   logits bit-exact 3/3, guest routes and margins == host oracle (0 mismatches in 36 route lines, min host margin 319 units).
   Capacity rule (SC64 skill `cart_sdram_map.md`): with USB logging on, usable weight bytes = 64 MiB - 128 KiB save area - the USB
   write window; production ROMs without USB logging lose only the save area.
2. **P2G router exposure (+13.2 ms vs SIM +2.38).** Code read: the staged core (`scripts/x5v6_moe_core_patch.py`, e2e_core.c:306)
   computed ALL 10 layers' routes (2G x E x 512 = 51,200 FP32 MAC, ~11.9 ms at the MEASURED-PHYS 4.3 MMAC/s scalar rate, ANALYTIC)
   in one block right after g0 r0 l0, while the SIM (`codesign/tools/cdb3_moe_predict_v1.py:55`) spreads it as CPU work over the
   20 passes. The measured +13.2 is ~the whole block, i.e. nothing overlapped (ANALYTIC: 51,200 MAC / 13.2 ms = 3.9 MMAC/s).
   The P5 CPU spends ~100 ms/token in PI fence waits (SOL10 stats), so P3 moves the router there.

## P3 result and what it means for training

3. **P3 +6.0 ms = I-cache alias, not the router (MEASURED-PHYS traces, ANALYTIC attribution from the ELFs).** P3 grew main.o by
   0xA80 B, which moved the 4 KiB-aligned e2e_core kernels +4 KiB and put `t64_quantize_act`'s main loop on `lrintf`'s I-cache
   lines 0x43-0x47 (VR4300 16 KiB direct-mapped). Every quant stage got +1.0 ms per pass on all 20 passes, also after the router
   had finished. PI stayed busy 933.3-933.7 ms/token in P1G/P2G/P3, so the whole wall delta is the one PI idle gap per token at
   the token boundary (ring full, PI idle until pass 2 ends): hold P1G 23.0, P2G 36.2, P3 28.6 ms. Fix: builder `--text-pad`
   and an I-cache alias guard for attention/quantize_act/norm_quant/kv_store vs lrintf (54c32a9, bbfc2dc). `t64_swiglu` is left
   out of the guard: its loops overlap lrintf's lines in every stand-in and A2 ROM, but the act stage is not slower there
   (MEASURED-PHYS act 74.72 ms/token on the stand-in g5l2 ROMs with the overlap vs 75.26 on the real-Engram g5l2 ROMs without it,
   n=2 each, sol11 captures 20261021-13*). Of 27 distinct ELFs from recent captures, only P3 and the P2 diagnostic build (347ff99e) carry a guarded alias.

## P3p result and what it means for training

- **The A2 router is nearly free on the console when it runs in the PI fence waits:** P3p - P1G = +0.108 ms/token
  (MEASURED-PHYS, n=3 paired rounds; P1G n=5 shows no drift). Frozen decision rule v2: "If P3p-P1G <= 1.0 ms and quant per pass
  is back to P1G: the CPU FP32 router in fence waits is essentially free; A2 keeps the CPU router." Both conditions hold.
- So A2's real routing cost over the synthetic-route P1 is ~0.1 ms/token, and A2 (shared 704 + 1 of 10 F640, top-1, route from
  the previous token) runs at hold 956.5 / sched 946.5 ms/token, i.e. 1.05-1.06 tok/s, at RDRAM 8,152,736 B (555,256 B over the
  7,597,480 B safety limit, 204,492 B under the owner's 8,357,228 B stretch limit; the FP32 router table is 204,800 B of it and
  an INT8 table would recover ~150 KiB, ANALYTIC). This is a trainer-side green light for the A2 shape: no router-placement
  constraint beyond "route from the previous token".
- **SIM changes owed (frozen files untouched):** (a) router CPU work hidden in fence waits ~0 instead of +2.38 ms; (b) a code
  layout term is not modeled; the builder guard now prevents the alias instead, so the SIM assumes guarded layouts.
- A layout change of 4 KiB moved a whole ROM by 6 ms/token. Every timing comparison between ROM builds must check the alias
  guard output (`icache_alias_check.txt` in each build dir) before attributing a delta to the change under test.

## Provenance

Builds: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_{d_r3,p1_r3fixed,p1_gap_v1,p2_gap_v2,p3_defer_v1,p3p_v1}/g5l2`
(manifest.json, expected.json, host oracle route diagnostics). Batch runners and index files:
`captures/a2_batch_v{4,7,8,9}.py`, `captures/t64codesign_batch_v{4,7,8,9}.jsonl`. Score JSON (P1G/P2G/P3/P3p):
`codesign/a2_p3_chunk_probe_v1/score_a2_p3p_v9.json`. Trace tools: `codesign/couse_study_v1/trace_mechanism_v1/` (4882267).
Earlier history (R3 legacy identity, P2 raw-x failure, diagnostic CRC builds 796f9dc): git log of this file and the ledger.
