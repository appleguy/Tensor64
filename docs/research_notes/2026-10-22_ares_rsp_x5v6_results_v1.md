# ares RSP profiler on the x5v6 ROMs: per-command RSP time vs the console, and a held-out test on A2 shapes (2026-10-22, v1)

t64-codesign. Owner selector 2026-10-22 09:26 PDT ("ares RSP profiler (Recommended) ... check its cycle counts against 3-4 console
kernels before trusting it"). Labels: EMULATOR = ares a776c509 + T64 RSP profiler (8ca8f2d; RSP interpreter, CPU recompiled);
MEASURED-PHYS = strict-PASS console captures (SC64 + N64 + Expansion Pak); ANALYTIC = arithmetic or disassembly.

## Answer

1. **ares reads RSP command time 3-4% low for GEMVs and 8-10% low for attention, very consistently** (EMULATOR vs MEASURED-PHYS,
   CDB3 g5l2 real Engram, every waited RSP submit of 4 tokens x 3 sessions; spreads <= 0.06 ms per class). Per token 450.4 vs
   467.8 ms (-3.7%). SOL7-A shapes earlier gave -4.65..-5.07% (8ca8f2d).
2. **Held-out on unseen shapes (A2 MoE: shared 704 + expert F640):** a correction frozen from (1) before any A2 EMU build
   (b89d0bf, authored 11:38:21 PDT) and an A2 prediction frozen before reading P1G traces with these tools (f9394fa, authored 11:41:30) give
   **per-token waited RSP time 471.61 SIM-input vs 470.40 MEASURED-PHYS (+0.26%; raw ares -3.52%)**, P1G r1-r5, 20 tokens.
   Pre-registered verdict: **FAIL on the per-class bar** (worst class +2.18% > 2.0%: the 0.51 ms GEMV, whose 1.057 factor came
   from one g5l2 shape; the large-GEMV factor 1.035 would have given about -0.0%). Per-token bar (<= 1.5%) PASS. Next freeze uses
   one GEMV factor.
3. **Use:** ares + correction can supply RSP durations to the event simulator for kernel shapes that have no console ROM yet,
   at about 0.3% per token and about 2% per command class (one held-out family so far). Label such durations SIM-input (EMULATOR + correction).
4. **The x5v6 GEMV is already near the VU issue ceiling** (EMULATOR): its hot loop (81% of RSP cycles in both ROMs) issues 179
   VU ops in 204.75 cycles per iteration (0.874 VU ops/cycle); stalls are 10.75 cycles/iteration (three dependent VADDC at
   PC 0xbf0/0xcb0/0xd70 and one LQV at 0xda0, 2 cycles each). Removing every stall saves about 5% of the loop, about 4% of GEMV
   RSP time (ANALYTIC). Bigger RSP gains need fewer VU ops per weight (unpack/accumulate scheme), not reordering.

## Method

- `X5V6_EMU` (f48a59e): default-off build flag; IS-Viewer log, SC64 `cart_init` check skipped, `p5_steady` rep 0 only (no SD
  card in ares). Default-off staging is byte-identical to the previous source for 6 flag combinations (checked against the
  builder at HEAD). EMU builds are never for the console. The extra main.o bytes trip the I-cache guard, so the g5l2 EMU ROM
  uses `--text-pad 12288`; RSP timing does not depend on CPU code layout.
- RSP time per submit = WAIT_END - SUBMIT in CP0 ticks, waited submits only (WAIT_END - WAIT_BEG > 10,000 ticks), on both
  machines. ares runs CPU and RSP on one emulated timeline, so its own trace gives the ares side with no run-to-submit alignment.
  (Aligning profiler runs to submits does not work: the run stream has 160 runs/token for 161 submits, and blocks before the last
  token do not line up.)
- Freeze evidence: f9394fa committed only SHA256SUMS (a directory pathspec skips new files); the prediction JSON
  (sha256 240011b6..., mtime 11:41:30) matches that committed hash and was committed afterwards unchanged.
- Tools: `codesign/ares_rsp_profiler/compare_x5v6_rsp_v1.py` (calibration), `score_rsp_prediction_v1.py` (held-out score),
  frozen files under `codesign/ares_rsp_profiler/frozen/` (SHA256SUMS).

## Calibration: CDB3 g5l2 real Engram (EMU ROM f327a7fd vs console e8319b67 s1/s3/s4)

| Class (per token) | ares ms | console ms | ares - console |
|---|---:|---:|---:|
| GEMV 5.2 ms x40 | 5.039 | 5.197 | -3.03% |
| GEMV 2.0 ms x40 | 1.947 | 2.016 | -3.38% |
| GEMV 5.45 ms x10 + x10 | 5.235 | 5.453 / 5.446 | -4.00% / -3.87% |
| head 31.6 ms x1 | 30.599 | 31.582 | -3.11% |
| attention val x20 | 0.656 | 0.711 | -7.81% |
| attention key x20 | 0.637 | 0.708 | -10.07% |
| GEMV 0.52 ms x20 | 0.490 | 0.518 | -5.43% |

Frozen factors (console/ares): GEMV >= 1.5 ms 1.03502, GEMV < 1.5 ms 1.05738, key 1.11202, val 1.08464.

## Held-out: A2 P1G (EMU ROM d6ae3334 vs console 55bc4288 P1gap_r1..r5)

| Class (per token) | SIM-input ms | MEASURED-PHYS ms | error | raw ares error |
|---|---:|---:|---:|---:|
| GEMV 2.5 x40 | 2.501 | 2.485 | +0.65% | -2.76% |
| GEMV 2.0 x40 | 2.021 | 2.017 | +0.20% | -3.19% |
| GEMV 2.7 x27 / x13 | 2.737 / 2.757 | 2.730 / 2.735 | +0.23% / +0.81% | -3.16% / -2.60% |
| GEMV 2.9 x20 | 2.880 | 2.897 | -0.60% | -3.97% |
| GEMV 2.6 x20 | 2.626 | 2.643 | -0.64% | -4.01% |
| head x1 | 31.672 | 31.605 | +0.21% | -3.18% |
| attention val / key x20 | 0.721 / 0.716 | 0.715 / 0.704 | +0.81% / +1.62% | -7.06% / -8.62% |
| GEMV 0.52 x20 | 0.525 | 0.513 | **+2.18%** | -3.37% |
| **Per token** | **471.608** | **470.402** | **+0.26%** | -3.52% |

Score JSON: `Tensor64-Private/working/heldout_x5_v6_emu/ares_a2_p1g_emu_v2/score_rsp_prediction_v1.json`; 0 unwaited instances.

## Side finding: the CDB3 g5l2 real ROMs carry a benign I-cache overlap

The guard (bbfc2dc) flags `t64_quantize_act:lrintf` in the SOL10 g5l2 real ELFs (e8319b67 and the stage-boundary build;
0x8001c860, 8 lines), which the A2 note's 27-ELF survey missed. Disassembly (ANALYTIC): the overlap is the function's prologue
and abs-max scan (lines 67-74); the loop that calls lrintf sits on lines 78-85, clear of lrintf (67-74). In P3 the
lrintf-calling loop itself sat on lines 63-70, hence +1.0 ms/pass. So no free milliseconds here. The guard is function-level
and conservative; a loop-level check would avoid false refusals like the EMU build above.

## Next

- Event simulator: take RSP durations for unbuilt shapes from ares + one GEMV factor (re-freeze before the next held-out).
- RSP kernel work only if a design is RSP-bound: the CDB3 schedules are PI-bound (PI busy ~933 ms/token), so RSP gains show
  up as more loops per streamed layer, not as ms/token directly.
