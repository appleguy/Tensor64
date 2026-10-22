# CDB3-MoE (A2 arm) N64 SIM check + principal review of the A2 pre-registration (t64-codesign, 2026-10-21 23:4x PDT)

For t64-training's MoE+Engram goal (owner ~23:1x: "I bet we just haven't learned how to train MoE plus Engrsm long enough and with the
right techniques to see the win. Can you prioritize this idea, and distillation, above all other goals?"). Shape from principal notes
528b3e3; A2 row frozen in 660a5c0. Labels: MEASURED-PHYS (console), SIM (code run here), ANALYTIC (arithmetic from measured inputs).

## Verdict: AGREE with F640 x E=10 top-1. No objection.
- **ms/token (SIM):** 958.9 ms [957.0, 962.6] hold_steady, +4.9 ms over dense CDB3. Anchored to the measured dense value: 957.3 ms
  = **1.04 tok/s**, inside the 1.0 tok/s band. My ANALYTIC ~951 ms in 528b3e3 was 0.7% low.
- **SDRAM:** E=10 is the largest E at F640 that fits the 64 MiB cart: a ~63.6 MB ROM image (ANALYTIC), 3.4 MB spare. E=11 does not
  fit (-1.85 MB). So A2 already fills the SummerCart64 SDRAM, as the owner requirement asks.
- Top-2 (shared 704 + 2 of 20 x F320) costs about 2x the extra time (+9.9 ms SIM) at the same bytes. It stays the second arm.

## ms/token (SIM: `codesign/tools/cdb3_moe_predict_v1.py`, output `2026-10-21_cdb3_moe_sim_check_v1.json` sha256 e26c2d8490f7c079...)
Base = x5v6 phase model v3 (F1344, MEASURED-PHYS constants from x5 v4 traces) + the frozen MoE ROM terms of
`moe_stream_rom_predict_v1.py` (9550d04). Its PI/DMA terms matched the MoE-8/14 ROMs on the console: 93.37 vs 93.47 ms per load
(f0590cb). H-TAIL = 0 (704 = 11 and 640 = 10 RSP tiles). H-CALLS 0.5 ms/pass per extra FFN block (band 0.2-1.0). H-DMA2 per expert
DMA. **New H-ROUTER:** 2G x 512 x E FP32 MACs per token on the CPU at 4.3 MMAC/s (band 2.5-6). Engram: stand-in timing. Real
Engram v2 compute is hidden under PI on this shape (SOL11 CDB3 950.99 vs 952.4 ms stand-in, MEASURED-PHYS).

| shape | case | dense SIM | measured dense | resid | MoE SIM [band] | delta | anchored |
|---|---|---:|---:|---:|---:|---:|---:|
| A2 g5l2, s704 + 1 of 10 x F640 | p5_steady | 934.27 | 933.2 | +0.12% | 939.51 [936.7, 945.1] | +5.23 | 938.4 |
| | p5_sd8_hold_steady | 953.96 | 952.4 | +0.16% | 958.90 [957.0, 962.6] | +4.94 | 957.3 |
| top-2 g5l2, s704 + 2 of 20 x F320 | p5_sd8_hold_steady | 953.96 | 952.4 | | 963.84 [960.1, 971.3] | +9.88 | 962.3 |
| g4l2, s704 + 1 of 12 x F640 | p5_sd8_hold_steady | 767.12 | 765.2 | +0.25% | 772.40 [770.4, 776.5] | +5.28 | 770.5 |

The PI floor is 2G x 93.40 ms (933.98 for g5l2). The phase model absorbs only ~0-0.25 ms/pass of extra CPU before the wall moves.
The ring fence couples slot release to pass CPU time, so on CDB3 most of the router's 11.9 ms/token is visible. **Lever:** run
the 512 x 10 router on the RSP (then the delta is ~H-CALLS only). The measured MoE-8 up/gate stages, 2.82 vs 2.84 ms per half,
suggest H-CALLS 0.5 is a high point.

## Bytes
- **PI/token (ANALYTIC from builder receipts):** dense CDB3 10 x 1,378,688 = 13,786,880 B. A2 +1,280 B (+128 B per load, scale
  overhead, as measured on the MoE ROMs). Top-2 +2,560 B. 8 SD Engram reads unchanged.
- **SC64 SDRAM, ROM-image rule (ANALYTIC from a MEASURED build artifact):** the real CDB3 g5l2 ROM is 16,547,840 B, code included
  (`Tensor64-Private/working/heldout_x5_v6/build_sol11_r2_g5l2/real/g5l2/x5v6_g5l2.z64`). Per layer: -F1344 FFN +F704 shared
  +E x F640, at 522,240 B per F640 expert incl. scales (capacity-tool convention). INT8 router weights add 2G x 512 x E.
  | shape | ROM image | margin vs 64 MiB - 128 KiB SRAM save area |
  |---|---:|---:|
  | A2 g5, 10 x F640 | 63,600,640 | +3,377,152 |
  | g5, 11 x F640 | 68,828,160 | -1,850,368 |
  | top-2 g5, 20 x F320 | 63,651,840 | +3,325,952 |
  | g4, 12 / 13 / 14 x F640 | 59.80 / 63.98 / 68.16 MB | +7.18 / +3.00 / -1.18 MB |
  Primary source: SC64 `docs/01_memory_map.md:24,46-61` (n64-research mirror). All 64 MiB of SDRAM is ROM space. SRAM/FlashRAM
  saves use the last 128 KiB only when a save type is selected; the 64DD IPL takes 4 MiB only in DD mode.
- **SC64 SDRAM, capacity tool (SIM v2.3 memory model):** A2 = 72,384,224 B *with its 8 MiB code/ROM reserve*. That is 5,275,360 B
  over strict 64 MiB and inside the +10% stretch tier. Dense CDB3 reproduces the backlog's 25,355,424 B exactly. The 8 MiB reserve
  is far above what the real ROM needs: the whole dense ROM is 419 KB *smaller* than the tool's payload alone.
- **RDRAM (ANALYTIC from MEASURED-PHYS):** CDB3 model-relevant high-water 7,686,224 B (x5v6) + INT8 routers 51,200 B + 3 slots x
  128 B = 7,737,808 B: 140,328 B over strict and 619,420 B under the stretch limit. The ring slot size is unchanged (shared +
  expert = 1344).
- Engram tables stay on SD (427,819,008 B) and do not compete with experts.

## Capacity tool defect found (not used for ms here)
`capacity_candidates_v1.py` `_moe_v23_terms` charges `fetches = layers x top_k` with `layers = n_physical_layers` (per group).
For n_groups > 1 it counts 2 expert fetches per token instead of 2G, so PI bytes come out 10.31 MB vs dense 14.46 MB and ms is too low.
The W1 / v3 MoE rows are n_groups 1 and are unaffected. **Owed:** fix with a test (multi-group MoE fetch count = 2G x top_k);
until then, do not read multi-group MoE ms from the tool.

## Review of the frozen A2 ledger row (660a5c0)
- **The N64 gate is present:** widths % 64, capacity-tool SDRAM fit, tied prefetchable routing, plus seed 1997 before adoption.
  Arms, metric, rule (+-0.0079) and equal-token, own-WSD design match the review.
- **Gate wording (clarify before any result lands):** "capacity-tool SDRAM fit" fails A2 under the tool's 8 MiB-reserve convention
  (stretch tier) but passes on the ROM image. Proposed addendum: *SDRAM fit = built (or ANALYTIC from the built dense ROM) image <=
  64 MiB - 128 KiB*. This changes no arm and no threshold.
- prev_token_early routing is known one token ahead, so the expert DMA can go with the layer's ring load (constraint 3). Raw top-1
  gate needs only a 10-way softmax on the N64. Capacity 2.0 is not dropless; the drop fraction is reported, as the row says.
- **H4 upcycle script:** not posted at 23:4x; posted as 5da30ee and reviewed 23:5x (see the addendum below).
- Owed by me before adoption (0c): an N64 streaming ROM spec for this exact shape (704/640 tiles, expert DMA into the layer slot,
  router on the RSP), with a frozen SIM prediction (this file) and a strict console PASS.
- Capacity idea (HYPOTHESIS, not measured): SC64 "ROM extended" maps 14 MiB of Flash read-only at 0x1400_0000
  (memory_map.md:52). PI read speed from Flash and write endurance are unknown. A probe would show whether it can hold ~27 more
  F640 experts.

## Addendum 2026-10-21 23:5x PDT (restart #91): capacity tool per variant, Engram calibration versioned, H4 review

### Engram calibration (versioned in the capacity tool by this commit)
`capacity_candidates_v1.py --engram-calibration {v3-frozen, sol11}`: **v3-frozen = 8.070 ms** (L110 proxy, default, reproduces the
frozen v3 predictions and their test locks), **sol11 = 6.68 ms** (MEASURED-PHYS real Engram v2 compute, 6.674 g3l2 / 6.685 g5l2,
`2026-10-21_sol11_engram_real_physical_results_v1.md`). Every row records `engram_calibration` and the stage label names its source.
Test `test_engram_calibration_versioned`; codesign/tools 128 passed, 1 skipped.
The phase-model ms in the first table use **neither** constant: they are anchored on the measured dense CDB3 with the Engram
stand-in, and real Engram v2 compute is hidden under PI on this shape (SOL11 CDB3 950.99 vs 952.4 ms, MEASURED-PHYS).

### Capacity tool output per variant (SIM v2.3, run 23:5x; rows in `2026-10-21_cdb3_moe_capacity_tool_rows_v1.json`, input `..._candidates_v1.json`)
MoE rows carry the multi-group SIM gap (8f58da4): their ms, PI B/token and RDRAM come out **too low** (one-group expert model).
Read only the SC64 columns for MoE rows.
| row | ms v3-frozen (8.070) | ms sol11 (6.68) | PI B/tok | SC64 + 8 MiB reserve | over 64 MiB | expert pool | RDRAM hw | gap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dense g5 F1344 (CDB3) | 1107.7 | 1106.4 | 14,459,520 | 25,355,424 | 0 | 0 | 7,746,816 | no |
| A2 g5 s704 + 1 of 10 x F640 | 886.0 | 884.6 | 10,308,800 | 72,384,224 | 5,275,360 | 52,224,000 | 7,225,056 | yes |
| g5 s704 + 1 of 11 x F640 | 887.2 | 885.8 | 10,311,520 | 77,609,344 | 10,500,480 | 57,446,400 | 7,225,872 | yes |
| top-2 g5 s704 + 2 of 20 x F320 | 927.3 | 925.9 | 10,336,000 | 72,411,424 | 5,302,560 | 52,224,000 | 7,233,216 | yes |
| dense g4 F1344 (CDB1) | 890.0 | 888.6 | 11,567,616 | 22,463,520 | 0 | 0 | 7,681,280 | no |
| g4 s704 + 1 of 12 x F640 | 724.1 | 722.7 | 8,460,288 | 68,446,752 | 1,337,888 | 50,135,040 | 7,161,152 | yes |
| g4 s704 + 1 of 13 x F640 | 725.0 | 723.6 | 8,462,464 | 72,626,848 | 5,517,984 | 54,312,960 | 7,161,968 | yes |
| g4 s704 + 1 of 14 x F640 | 726.0 | 724.6 | 8,464,640 | 76,806,944 | 9,698,080 | 58,490,880 | 7,162,784 | yes |
The calibration change moves every tool row by -1.4 ms (the tool charges Engram on a serial compute lane). The tool's dense ms
(1107.7) is the old SOL5-stage SIM, 16% above the MEASURED-PHYS 952.4; the backlog's x0.902 in-sample factor exists for that reason.

### Numbers to use per variant (each labelled)
| variant | ms/token | PI B/token (+ 8 SD reads) | SC64 SDRAM | RDRAM model-relevant |
|---|---|---:|---|---:|
| A2 g5l2, s704 + 1 of 10 x F640 | 957.3 SIM anchored (958.90 [957.0, 962.6] raw) = 1.04 tok/s | 13,788,160 ANALYTIC | ROM image 63,600,640 ANALYTIC (+3.38 MB spare); tool 72,384,224 SIM (stretch) | 7,737,808 ANALYTIC from MEASURED-PHYS (+140,328 strict, -619,420 stretch) |
| top-2 g5l2, s704 + 2 of 20 x F320 | 962.3 SIM anchored (963.84 [960.1, 971.3]) = 1.04 tok/s | 13,789,440 ANALYTIC | ROM image 63,651,840 ANALYTIC; tool 72,411,424 SIM | 7,789,392 ANALYTIC (+191,912 strict, -567,836 stretch) |
| g4l2 (4x2x2), s704 + 1 of 12 x F640 | 770.5 SIM anchored (772.40 [770.4, 776.5]) = 1.30 tok/s | 11,030,528 ANALYTIC | ROM image 59.80 MB ANALYTIC (E=13 = 63.98 MB is the g4 max); tool 68,446,752 SIM | 7,649,360 ANALYTIC (+51,880 strict, -707,868 stretch) |
RDRAM = x5v6 MEASURED-PHYS model-relevant high-water (g5l2 7,686,224, g4l2 7,599,824) + INT8 routers 2G x 512 x E + 3 ring slots x
128 B per extra FFN block. **Principal verdict unchanged: AGREE with F640 x E=10 top-1 for A2.** The Engram recalibration does not
move it (phase-model ms do not use the constant; tool rows shift -1.4 ms uniformly). g4l2+MoE has ~230 ms of headroom to the 1.0
tok/s line and fits E=13: the natural arm if A2 wins and depth-for-experts is the next question.

### H4 upcycle script review (5da30ee reviewed 23:5x; v2 = 30ee617, committed 23:45 by t64-training, read as a working-tree diff 23:4x)
- 5da30ee: **approve**, with 3 changes. (1) A raw top-1 gate x E=10 can grow 5-9x as the router sharpens: log a flag and fall back
  to a straight-through or renormalized gate. (2) Fail closed on dense keys that are neither copied nor re-split. (3) Check expert
  cosine after training starts; if experts stay near-identical, switch to drop-upcycling (re-init a fraction of each expert).
  Q1 neuron split: yes. Q2: 1B tokens per arm, own WSD with the same re-warmup.
- 30ee617 (v2): (2) is done (`bad` keys raise). Q1 activation ranking added (`calib_perms`): it keeps the shared/expert split
  exact at init, because gate/up rows and down columns are permuted together. Open: (1) and (3). Notes: the calibration uses the
  first 2,048 contiguous tokens of one file, which is one document region; use >= 32 random windows across the shard. Rank by
  mean |act_j| x ||down[:, j]|| (output contribution), not mean |act_j| alone. The hook fires on both loops of a tied group, so
  the ranking sums over loops (intended).
