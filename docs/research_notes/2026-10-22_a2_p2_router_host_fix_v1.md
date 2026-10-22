# A2 P2 FP32 router host-only correction (2026-10-22)

**Status: host-only fix built and tested; FIRST DIVERGING GUEST ROUTE NOT IDENTIFIED; no new console interaction.**

## Physical failure, preserved

- **MEASURED-PHYS failed session**, unmodified owner capture:
  `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/20261022T132817Z_r1_P2/`.
  Old P2 ROM SHA starts `346d7760`.
- Earliest **observed logits** divergence: `case=p5_steady, rep=0, j=1`, decoded token id **4087** correct but CRC **aeeacd89** vs oracle **1f4f74d9**. This log contains **no per-layer guest route indices**, so it does **not** identify the first differing **(token, layer)**.
- Independent **HOST-ANALYSIS** using the original unquantized oracle: j=0 host CRC matched `e53ec90e`; at next position **125**, router top-1 margin minimum was at **physical layer 2**, approximately **0.002084** score units. Testing every single replacement of one of the 10 experts at position 125 (90 distinct alternatives) produced **zero** matches for the guest CRC `aeeacd89`. Therefore a single route flip *at position 125* is **not corroborated**; a different earlier divergence or several flipped experts remain possible. Detailed scratch probe: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/chatgpt-jobc/raw_router_probe/results.txt`. **Do not claim that layer 2 is the first actual guest mismatch.**

## A2-only fix

The original FP32 GEMV multiplied 512 **raw x** components by resident exact binary32 router weights. The revised router quantizes x **once per route call** into a 512-component FP32 vector using `lrintf(x*16)` with a **pre-conversion clamp to [−63,+63]**, and performs the same 10-expert × 512-component × 10-physical-layer FP32 GEMV. The 512 input-quantization operations are new CPU work; weight layout, PI bytes, streamed expert bank, 10×512 routing MAC topology and active model remain unchanged. The router still **fails closed** if uninitialized, malformed or nonfinite.

**Numerical guarantee (ANALYTIC):** weights have an exact integer numerator from −512 to +511 and a power-of-two denominator 16384. With |q| ≤ 63, any 512-term partial integer sum has magnitude ≤ **16,515,072**, strictly less than 2^24. Every binary32 product and running sum is exactly representable. FMA is disabled by `-ffp-contract=off`; routing ties use deterministic expert order. Boundary-bin flips from different input x across quantizer midpoint still require guest verification, though the quantization is substantially less sensitive than raw x.

- Guest: **A2 FP32 only** `T64BENCH,X5_A2_ROUTE` lines after all timed windows and **before decode_mismatch failure**, recording all ten physical-layer route IDs plus top-1 minus top-2 `margin_units` (each unit = 2^−14 score) for timed token positions 124–127. These USB-only lines do not affect timed windows or legacy bytes.
- Host: corresponding `HOST,X5_A2_ROUTE` lines written to `oracle/host_route_diagnostics.txt`, one per timed token; same route and margin representation. Future independent guest/host comparison will find the first actual divergent (position, layer), including failing runs.
- **HOST-TEST:** 41 tests PASS including failure/negative cases and `-O0` vs `-O2` route+margins byte identity across 96 deterministic 512-component input sets. The Apple clang driver accepts `-ffloat-store` but explicitly warns it is **ignored**, so it does *not* count as an independent floating-store implementation.
- **HOST-BUILD:** rebuilt **P2 only**, not P1 or D. `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_p2_quant_r2/g5l2/`. ROM image **60,997,632 bytes**, SHA-256 **`f0df2f4832a79de347a2dc857286dc9cce97be05ce90145553c286516243b348`**, expected JSON SHA-256 **`d8e59cc4acd102cdf503b6f54bc38ae96871584451245a7786db2a16c3b1b7ed`**, RDRAM receipt **HOST-BUILD estimated 7,479,392 bytes**. Four-token oracle passes; output CRC values are expected to change with a router-routing rule change. Host diagnostic SHA-256 **`30016004fb835ee3203ff930adda36ec7711ddaa9d657b50ac490ace382dc31d`**.
- **R3 regression HOST-BUILD PASS:** all five legacy shape pairs again have **byte-identical expected.json** and ROM-only build-ID/embedded-path-differing ranges accepted by `classify_binary_rom`; new source held-out comparison hashes/ranges saved in `docs/research_notes/2026-10-22_a2_p2_quant_router_r3_legacy_v1.json`. This check preceded only the later A2-guarded clamp/diagnostic format edits; pinned graphics default-off test still PASSES afterward, and legacy header is staged verbatim.

## Cost model freeze before any future P2 console session

Original A2 P2 frozen **SIM** `p5_sd8_hold_steady`: **958.898 ms/token**, band **[957.023, 962.612]** from 8dffd75 / 4cfe72b; unchanged. Added **ANALYTIC** 512 quantization operations per token not directly covered by H-ROUTER FP32 GEMV. New **SIM sensitivity (uncalibrated)** assumes 64 VR4300 cycles/quantization at 93.75 MHz and conservatively exposes all added CPU work: **+0.349525 ms/token**, adjusted **SIM 959.247525 ms/token** band **[957.023, 962.961525]**. That 64-cycle assumption is NOT a measured latency or proven upper bound, and no existing physical data was used to choose it. Frozen JSON `codesign/a2_p2_quant_router_v1/p2_quant_router_sim_frozen_v1.json`, SHA-256 **`c6666c095371ac1764b0191a9d59a1f64e72938e8790ca3b73653aae6fd6ae99`**, recorded in adjacent `SHA256SUMS` **before any future P2 hardware run**.

## Next acceptance gate

Owner has the `t64-codesign` console reservation. **Do not use/alter the console or reservation** for this host-only fix. Owner re-runs revised P2 with new ROM SHA and strict verifier; compare `HOST,X5_A2_ROUTE` to `T64BENCH,X5_A2_ROUTE` by (position, layer), check top-1/top-2 margins, token IDs/CRCs, trace, RDRAM case high-water. If a discrepancy remains, report the first differing layer and margin using captured guest data and halt hardware work; do not infer agreement from host compile variants.
