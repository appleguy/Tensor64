# A2 CDB3-MoE N64 streaming ROM: spec + frozen SIM predictions (t64-codesign, 2026-10-21 23:5x PDT)

Purpose: the N64 gate in the A2 pre-registration (660a5c0) needs, before adoption, a ROM for this exact shape with a frozen SIM
prediction and a strict console PASS (principal notes 528b3e3). Timing does not need the trained weights: synthetic INT4 weights
and the synthetic prev_token_early route are enough. The trained export follows the GPU verdict. Owner basis: ~23:1x
MoE+Engram priority, 12:1x "fully utilize SDRAM, PI bus, CPU and RSP". Delivery: ChatGPT job C (co-use study), first physical
probe, when a slot frees. The quota brake bars Claude/Codex.

## Shape (= A2 arm)
g5l2 (5 groups x 2 physical layers x 2 loops), d 512, 8Q/2KV, shared FFN **704** (11 RSP tiles) + **10** experts x **640**
(10 tiles) per physical layer, top-1, one expert per physical layer per token, used by both loops, route from the previous token
(the existing `x5v6_moe.h` ABI). Engram: stand-in first (MoE gate rule), real Engram v2 + SD->BRAM second.

## Changes to x5v6 (builder `scripts/build_heldout_x5_v6.py`, `scripts/x5v6_moe.py`, `x5v6_moe.h`, `x5v6_main.c`, oracle)
1. Generalize `--moe-e {0,8,14}` and the hard-wired 672 to `--moe-shared S --moe-expert W --moe-e E`, with S % 64 == 0 and
   W % 64 == 0 enforced. With aligned widths there is **no compact 32-column tail**: every GEMV runs fully on the RSP.
   MoE-8/14 (672) builds must stay byte-identical (their expected.json is unchanged).
2. The expert DMA goes into the layer's ring slot after the shared part, exactly as in 4b5f772 (2 PI DMAs per layer load,
   1 in flight). The slot size equals the dense F1344 slot + scale bytes.
3. Optional `--moe-router-gemv`: a real 512 x E FP32 router GEMV on the CPU per physical layer per token, which exercises H-ROUTER.
   Default off = synthetic hash route.
4. The builder already refuses images > 64 MiB (line ~450). Record the image bytes in the receipt: ANALYTIC 63,600,640 B
   (b1fed2f) vs the 64 MiB - 128 KiB SRAM save area.
5. Host oracle bit-exact for 4 tokens; strict verifier unchanged (transfers = 2 x 2G per token x positions).

## Frozen SIM predictions (cdb3_moe_predict_v1.py, x5v6 phase model v3; frozen by this commit, before any build or console run)
| ROM variant | case | dense SIM | MoE SIM point | band |
|---|---|---:|---:|---:|
| synthetic route (default) | p5_steady | 934.27 | 935.94 | [934.97, 938.94] |
| synthetic route (default) | p5_sd8_hold_steady | 953.96 | 956.52 | [955.32, 958.52] |
| `--moe-router-gemv` (CPU FP32) | p5_steady | 934.27 | 939.51 | [936.70, 945.08] |
| `--moe-router-gemv` (CPU FP32) | p5_sd8_hold_steady | 953.96 | 958.90 | [957.02, 962.61] |
Also predicted: PI per ring load 93.4 ms +-1% (MoE-8/14 MEASURED-PHYS 93.37/93.24); max 1 DMA in flight; image <= 64 MiB.
Hit = measured wall period (mean of TOKEN_BEG periods 1-2) inside the band. Dense CDB3 MEASURED-PHYS: 933.2 / 952.4.

## Run
3 sessions per variant under `sc64_reserve` + `sc64_session` (parks on exit), strict verifier, captures under
`Tensor64-Private/working/heldout_x5_v6_a2moe/captures/`. Results note: measured vs this table, image bytes vs ANALYTIC, residuals.
