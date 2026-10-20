# Held-out ROM C (X3/X4 MoE, 3-slot expert reuse) v2: frozen predictions - 2026-10-19 21:0x PDT, t64-codesign

FROZEN BEFORE ANY CONSOLE RUN of ROM C v2. Simulator `codesign/tools/capacity_candidates_v1.py` (unchanged since the run);
output `codesign/results/heldout-c-moe-pred-v1/{predictions.json,candidate_rows.md}` (private), same 4-case plan as the ROM.
ROM v2 `174fd87186cd7565d0db0955080b6492ef6d410162f67f51f657a1549300cde6` (build
`/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v2_rsp`, source ffa392c on SOL5 core 8e73370; all expert GEMVs on the
RSP backend). Oracle `expected.json` results identical to v1 build_final4; 7/7 host tests pass. v1 (df715055, expert gate/up on CPU)
was rejected unrun and is superseded.
Protocol: 4 cases interleaved x 5 prompts x 3 reps in one session; 126 prompt tokens + 3 decoded tokens (context 128); PI DOM1
LAT 5 / PWD 5 / PGS 15 / RLS 1. Scored quantity: per case, the median over reps of the mean `ms_per_token` of the 15 decoded tokens
(includes the token-start wait for the last pending expert DMA and, in the SD case, the 8 SD reads + checksum).

| Case | SIM ms/token median [80%] | My analytic prior (80%) |
|---|---|---|
| ctrl_resident | 439.48 [411.43, 468.44] | 431 [424, 441] (ROM A ctrl, same SOL5 profile and context: 430.32 MEASURED-PHYS) |
| x3_moe8 | 521.46 [475.66, 567.26] | 451 [440, 468] |
| x4_moe32 | 530.04 [483.85, 576.23] | 457 [445, 475] |
| x3_moe8_sd8 | 528.57 [482.48, 574.67] | 461 [449, 479] |

Pass rule (W2): |measured - SIM median| / measured <= 10% per case. I EXPECT THE SIM TO PASS ctrl AND FAIL THE THREE MoE ROWS
(over-prediction by ~13-16%), for these stated reasons:
1. SIM adds +82.0 ms over ctrl for X3. Of that, 51.05 ms is `cpu_row_element` (5.409e-6 ms/param x 9.44M expert params/token,
   fitted to the SOL5 streamed-FFN probe), and ~22 ms is expert norm/quant/act/epilogue priced at stream-probe coefficients net of
   the shared-FFN savings. In this ROM a prefetched expert sits in an RDRAM slot and the RSP reads it via SP DMA exactly like a
   resident matrix; the RSP applies the scales, and the CPU epilogue/SwiGLU per pass are the same kind and size as the resident
   1024-wide FFN they replace. I see no per-row/element CPU work that the stream probe had and this path keeps.
2. PI should be hidden. Each layer's next-token expert (417,792 B, 28.5 ms at 14.67 MB/s PWD=5) is issued right after that layer's
   final-loop pass; L0's transfer must finish before L1's issue one layer-pass later (~33.7 ms, ~5 ms margin), L2's overlaps the
   head (~34 ms). Expected exposed wait ~0-3 ms/token average.
3. What I do charge (per decoded token, averaged over 3 tokens of which 2 prefetch): +3 RSP GEMV calls per FFN pass (36/token,
   ~0.25 ms fixed overhead each: ~9 ms), one redundant activation re-quantize per pass (~4 ms), router CPU scalar GEMV (X3 512x8x3:
   2.9 ms; X4 512x32x3: 11.4 ms; x2/3), dcache writeback-invalidate + invalidate of 3 x 417,792 B (~6.7 ms; x2/3), PI-contention
   slowdown ~1 ms. SD case: + 8 x (0.889 ms read + ~0.34 ms bitwise CRC) = ~9.8 ms (ROM A MEASURED-PHYS pattern).
If MoE measures near the SIM instead, the stream probe's extra cost is intrinsic to streamed banks (not CPU row work) and my item 1 is
wrong; that outcome is equally informative and will be recorded as such.

Also scored (not pass/fail): per-token PI wait ticks, router ticks, PI bytes and fetch counts vs the 3-slot always-fetch accounting
(1,253,376 B per prefetching token), reuse-saved counts (X3 8 experts vs X4 32), shared vs expert stage ticks per FFN pass,
RDRAM high-water vs the 7,597,480 B limit, ctrl vs ROM A ctrl.

## Addendum 2026-10-19 21:0x PDT (before any console run): predictions carry over unchanged to ROM v2.1 r1p2
The v2 protocol (3 reps x 5 prompts x 4 cases x 128 steps, ~3,000 s) cannot fit the runner's 1200 s session cap. ROM v2.1
`66d88da9989e6ac22203eb2c7a2a2363903314cb86e40ea0f07c99df8e3453bf` (build `.../heldout_c_moe_v1/build_v21_r1p2`, source 456b244,
Sonnet medium; reviewed by me): build-time `T64_MOE_REPS=1`, `T64_MOE_PROMPTS=2`, USB-only `MOEP` debugf lines at case start/end
and prefill steps 32/64/96 (outside `start..end`, no expert DMA pending). Timed path, assets and oracle rows unchanged (24/24 rows
equal v2's prompts 0-1; a default build reproduces v2's 60/60). Protocol: 3 sessions x (1 rep x 2 prompts x 4 cases), console reset
after each. Scored quantity: per case, the median over the 3 sessions of the session's mean `ms_per_token` over its 6 decoded
tokens. The SIM numbers and my priors above are the frozen predictions; no edits.

## Addendum 2026-10-19 21:2x PDT (before any v2.2 console run): predictions carry over unchanged to ROM v2.2 r1p2
ROM v2.2 `4ce57b0b5374770f77d8d6f9beb224b56e5f36fa69e23738e895d393074ff717` (build `.../heldout_c_moe_v1/build_v22_r1p2`, sources
4481f0b + b210165, Sonnet medium; reviewed by me). Change: the SD geometry check now uses ROM A's working sequence (`cart_init()` +
`CART_SC`, `cart_card_init()`, LBA0 read into a static aligned buffer) and runs once at boot instead of before case 3; named
`ERROR,sd_*` lines; `ERROR,`/`STATUS,` mirrored to USB (failure or end of run only). Timed path and assets unchanged; oracle rows
24/24 equal v2.1 r1p2. v2.1 r1p2 session 1 (ROM 66d88da9, `captures/20261019_v21_r1p2_s1`) completed prompt 0 cases 0-2 and then
failed the SD geometry check at case 3; it is not scored. Same protocol and scored quantity as the v2.1 addendum. The SIM numbers and
my priors above remain the frozen predictions; no edits.

## Note 2026-10-19 21:4x PDT: v2.2 session 1 (ROM 4ce57b0b) and the verifier fix
Session 1 (`captures/20261019_v22_r1p2_s1`, 21:35-21:41): guest `STATUS,heldout_c_moe,passed`, DONE save marker, all 8 case-runs.
The runner's strict verifier rejected it only because its STAGES list had a 16th name (`engram`) that the staged pre-Engram core
does not emit (`row.get("engram","-1")` -> -1). Fixed f03a76e (STAGES = the core's 15 `e_stage_names`, with a test that compares
them to the staged core). Re-verify of the unchanged SRAM with the fixed verifier: `accepted_bit_exact`
(`captures/20261019_v22_r1p2_s1/strict_reverify.json`). No ROM change; the frozen predictions above stand. Sessions 2-3 follow.

## Addendum 2026-10-19 21:5x PDT (before any v2.3 console run): v2.3 implements the plan these predictions price
Read-only diagnosis of v2.2 (ctrl 530.9 ms vs ROM A ctrl 430.3 ms; same plan by design): (1) asoft +67 ms = I-cache aliasing:
the builder linked `moe_contract.o` before `e2e_core.o`, so `attention` (0x80014460) and its exp loop shared 8 direct-mapped
I-cache lines with libm `lrintf` (called per softmax element); (2) gemv +25 / head +5 ms = the base `rsp_gemv_pipeline.S` overlay
instead of the SOL5 `rsp_gemv_pipeline_cached_wait.S` that ROM A and X5 use and that the "same SOL5 profile" statement above
assumes. v2.2 therefore did not implement the stated plan; its three sessions are kept and reported as a separate,
implementation-deviant result (not hidden, not used for the pass/fail residual).
ROM v2.3 `cddcd40e25a645761cc63b16793075ceb19f79b2c1a43d7998f462a9bb1f0e84` (build `.../heldout_c_moe_v1/build_v23_r1p2`, 7038988,
Sonnet medium; reviewed by me): cached_wait overlay (sha256 81edb30a...), link order main/e2e_core/moe_contract, `attention` at
0x80012ae0 (= ROM A), new `scripts/check_icache_alias.py` fails the build on attention/lrintf overlap (v2.3 none; ROM A none; X5 b24
none; v2.2 8 lines). Oracle byte-identical to v2.2 (24/24). Same protocol and scored quantity. The SIM numbers and my priors in the
table above remain the frozen predictions for v2.3; no edits.
