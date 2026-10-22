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
- **H4 upcycle script: not posted yet** (no commit or file matching "upcycl" on origin/main, 23:4x).
- Owed by me before adoption (0c): an N64 streaming ROM spec for this exact shape (704/640 tiles, expert DMA into the layer slot,
  router on the RSP), with a frozen SIM prediction (this file) and a strict console PASS.
- Capacity idea (HYPOTHESIS, not measured): SC64 "ROM extended" maps 14 MiB of Flash read-only at 0x1400_0000
  (memory_map.md:52). PI read speed from Flash and write endurance are unknown. A probe would show whether it can hold ~27 more
  F640 experts.
