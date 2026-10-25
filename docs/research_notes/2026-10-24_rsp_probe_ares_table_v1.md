# Ares count definition and expected Ares table for probe arms S, C and D (v1)

2026-10-24 ~11:40 PM PDT, t64-codesign. **EMU contract, CPU only. No Ares run and no console run was made for this note.** It completes the registration in `2026-10-24_rsp_residual_account_and_probe_design_v1.md` (which carried PHYS/HEUR predictions only), so the Luna worker that stopped for lack of an Ares table can restart.

Code: `codesign/event_sim/rsp_probe_ares_table_v1.py` (13 tests pass), data: `2026-10-24_rsp_probe_ares_table_v1.json`. Run: `python3 -m codesign.event_sim.rsp_probe_ares_table_v1 [--json]`.

## 1. Definition of an Ares count

An Ares count is a number the ROM prints from inside the emulator run (`emulator_or_console=runtime`), never a physical timing.
- **Timing count:** CP0 Count ticks (46.875 MHz) between RSP_SUBMIT and RSP_WAIT_END of one command, median over trials; clk = ticks x 4/3 (RSP 62.5 MHz). Same stamps as the lane-sum and dma-hide probes.
- **Structural count:** per command shape, tiles, chunks, G, and DMA issues/bytes by kind, printed from an **Ares-only counting build** (DMEM counters bumped at each DMA call site; the PHYS ROM is built without them, so the timed path is untouched). If the counting build does not fit IMEM (production text 3,664 B of 4,096 B), report "structure not counted" and rely on the oracle hash plus the DMEM/RDRAM read-back; do not call it a pass.
- **Functional gate (as in the dma-hide probe):** host-oracle output hash equal in every cell, DMEM canaries intact, sums/scale/weight read-back exact.

## 2. Labels

| Label | Meaning |
|---|---|
| STRUCT | exact, derived from `benchmarks/n64/kernels/rsp_scaled_i4.S` (DMA call sites and GV_* offsets) |
| SIM-ARES | Pipe instruction paths + Ares-calibrated DMA remainders (`rsp_dma_hide_probe/ares_analysis.json`, 384 samples) + the Ares DMA rule: `dmaQueue((length+8)/8*3)` = 1 RSP clk per 8 B line, no start-up latency (ares-a776c509bdec `ares/n64/rsp/dma.cpp` lines 5-8 and 21-27, in `/Volumes/NVM/n64-research/n64-reference/emulators/ares/source`) |
| HEUR | chunk-start gap 20 +/- 6 clk (instructions between the DMA issue and the first idle poll); drained-write poll granularity 16..20 clk |

Calibration check on recorded Ares data (not a held-out result): the blocking 128 B remainder is 18.13 clk = 16.0 (rule) + 2.13 poll granularity; the 1 KiB async prefetch exposure is 0.009 clk (fully hidden); Ares nodma / Pipe nodma = 0.99544 (the only scale knob). The Ares runs of arms C, D and S are the held-out test.

## 3. Kernel contract facts (STRUCT; resolves "kernel-contract check" in the design note)

- Cached mode G <= 8 (`sltiu a3, t1, 9`): the DMEM layout agrees exactly (activation cache 1 KiB = 8 x 128 B, scale slab 64 B = 8 x 8 B, sums 32 B = 8 x 4 B). Streamed mode G <= 64 (scale slab 0x80..0x280 = 64 x 8 B; sums 96 words). So **G = 1, 2, 4, 8 and G = 9, 12, 16, 21 are all legal**; no kernel edit is needed.
- Per command: 1 blocking sums DMA of round8(4G) B (G=1 -> 8 B, G=9 -> 40 B, G=21 -> 88 B; the hardware length rule is `((len-1)&0xfff | 7) + 1`, mupen64plus-core `rsp_core.c:45`), so the **RDRAM sums array must be padded to 8 B**. Cached: 1 blocking activation-cache DMA of 128G B. Per chunk: G weight DMAs of 1 KiB (async; the first at chunk start, the rest as next-group prefetch), 1 two-dimensional scale DMA (G lines x 8 B, async), 1 output DMA of 128 B (async). Streamed adds one blocking 128 B activation DMA per group per chunk.

## 4. Arm C expected table (real ScaledGemv_Batch commands, fixed tile count)

STRUCT columns are exact; timing columns are SIM-ARES RSP-only clk per command, mid (lo..hi). The guest sees an extra constant K (CPU + rspq command overhead) in every cell; K cancels in differences between G cells, so the fitted quantities below are the gate.

| Mode | G | rows x cols | chunks | DMA issues | DMA bytes | RSP-only clk mid (lo..hi) | Pipe floor clk |
|---|---|---|---|---|---|---|---|
| cached, T=256 | 1 | 8192 x 64 | 256 | 770 | 297,096 | 299,696 (297,648..301,744) | 263,868 |
| cached | 2 | 4096 x 128 | 128 | 514 | 280,840 | 266,383 (265,359..267,407) | 247,941 |
| cached | 4 | 2048 x 256 | 64 | 386 | 272,912 | 249,751 (249,239..250,263) | 239,977 |
| cached | 8 | 1024 x 512 | 32 | 322 | 269,344 | 241,485 (241,229..241,741) | 235,995 |
| streamed, T=1008 | 9 | 3584 x 576 | 112 | 2,241 | 1,183,656 | 997,453 (996,557..998,349) | 960,001 |
| streamed | 12 | 2688 x 768 | 84 | 2,185 | 1,180,080 | 990,220 (989,548..990,892) | 956,573 |
| streamed | 16 | 2016 x 1024 | 63 | 2,143 | 1,177,408 | 984,795 (984,291..985,300) | 954,001 |
| streamed | 21 | 1536 x 1344 | 48 | 2,113 | 1,175,512 | 980,922 (980,538..981,306) | 952,165 |

Fitted (Ares, from the differences between G cells): **apparent chunk cost c = 260.0 clk (252.0..268.0) cached, 258.3 (250.3..266.3) streamed; per-group cost a = 910.7 clk cached, 960.8 streamed; streamed minus cached per group = 50.2 clk.** (The PHYS-side registration predicted c = 344.8 and a = 936.2 / 1003.4, streamed minus cached 67.2; the Ares-vs-PHYS difference is the quantity this pair of runs measures.)

Gates (Ares): c within 252..268 and a within +/-1.5% of 910.7 / 960.8 -> the Ares DMA rule and the Pipe path describe the emulator; c outside 150..400 or a off by more than 5% -> the model is wrong for Ares, report it as a finding about the Ares model, not a ROM failure; streamed minus cached outside 45..56 -> the blocking activation read is not priced as 16 clk + issue path.

## 5. Arm D expected table (exposed clk against the no-DMA tile)

| Micro-arm | STRUCT | SIM-ARES exposed clk |
|---|---|---|
| D1 blocking 1 KiB read | 1 issue, 1,024 B | 174.0 (issue-path delta 43.9 + wait 130.1) |
| D2a blocking 2D scale read, 8 rows | 1 issue, 8 lines x 8 B | 8.0 |
| D2b blocking 2D scale read, 21 rows | 1 issue, 21 lines x 8 B | 21.0 |
| D3 blocking 128 B write | 1 issue, 128 B | 12.0 (10..14) |

Ares has no start-up latency in its DMA rule, so D1, D2 differ from the PHYS predictions (HEUR 266.1 / 68 / 178.5 / 27.5) by design; the Ares-vs-PHYS difference per arm is the output. Gate: each Ares value within +/-3 clk of the table (D1 +/-6); a larger miss falsifies the one-clk-per-8-B rule.

## 6. Arm S rule (stage vs per-command, in the emulator)

Shapes (SOL5, ffn 960) and the SIM-ARES RSP-only per-command mix are in the JSON: **945.7 clk/tile mid (944.7..946.7)** before K. Take m = Ares sum(per-command submit-to-end)/sum(tiles) x 4/3 from the stamped run, s = the Ares stage rate from the same run, and o = s - m.
- o >= 40 clk/tile: the PHYS gap (76) is reproduced by software or harness work in the emulator, so it is not a silicon effect.
- o <= 15: Ares does not reproduce it, so silicon interference (RDRAM, PI, CPU contention) remains the candidate.
- 15..40: split. K is measured from a fixed-size small command of arm C in the same session.
Structural gate: the stamped commands' tiles sum to the stage tile count exactly.

## 7. What this note does not claim

- Ares DMA timing is not authoritative for silicon; nothing here predicts the console. PHYS predictions stay as registered.
- Arms T and P (RDRAM traffic, placement) have no Ares table: Ares models no RDRAM contention for them.
- The model has two unmeasured knobs (chunk-start gap, poll granularity) with the stated ranges; the first Ares run of arm C will fit them, and any change must be appended here as an amendment with the run id; the tables above stay as written.
