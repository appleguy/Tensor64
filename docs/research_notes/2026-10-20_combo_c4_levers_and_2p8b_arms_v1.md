# COMBO_C4 overshoot recovery levers + 2.8B-token wave arm list (2026-10-20 22:4x PDT, t64-codesign)

Asked by t64-lead 22:3x after G2 wave 40 (ledger 'G2 WAVE 40 SCORED'). Labels: MEASURED-PHYS (console), MEASURED-HOST-GPU
(WRX80 training), SIM, ANALYTIC, HYPOTHESIS. The repaired G2-val verdict (zd f684) is still pending; nothing here pre-empts it.

## 1. COMBO_C4 overshoot: the SIM numbers are superseded by the console

The 672 ms / +18,264 B overshoot is SIM v2.3 (`codesign/results/g2_wave_sim_v1/g2_wave_sim_table_v1.txt`, row
G2COMBO_3x2x2_e12x_f1344_sd_ring_cr). The x5 v4 held-out ROM ran the same schedule (P5 ring, 3x2x2, F1344, 8 SD reads/token,
Engram stand-in) on the console (`2026-10-20_x5v4_physical_results_v1.md`, 3872ed4):

| Quantity | Value | Label |
|---|---|---|
| F1344 p5 ring, no SD | 556.2 ms/token | MEASURED-PHYS (last-token window) |
| F1344 + 8 SD reads, deferred placement | 617.4 ms/token | MEASURED-PHYS (window) |
| F1344 RDRAM high-water | 7,587,008 B (10,472 B under the strict 7,597,480 B limit) | MEASURED-PHYS (probe ROM) |
| Steady state with next-token loads queued | PI-bound >= 560.8 ms; hold placement ~578; deferred [568.6, 617.5] | ANALYTIC (fb853b1 phase model v2 + my hand check, cursor #50) |
| Real Engram v2 compute (not in the probe) | up to +26 ms | SIM v2.3 delta |

So COMBO_C4 sits at ~568-604 ms steady state (1.66-1.76 tok/s), inside 667 ms, and fits the strict RDRAM limit as probed. The x5 v5
console run (in flight under my goal) measures the hold placement and the steady state directly; it replaces the ANALYTIC row.

Open risks: the real Engram v2 compute and buffers (the probe uses a 512x512 INT4 stand-in GEMV), and production text I/O buffers,
neither of which is in the probe's RDRAM figure.

## 2. Recovery levers if the real decoder overshoots (best evidence first)

1. **Hold L2 at the token boundary until the SD job ends** (`sd_hold_at_boundary`): ~-40 to -50 ms vs deferred in the window
   (ANALYTIC; x5 v5 measures it).
2. **SD service point inside pass 0** (e.g. inside the RSP-wait loop): steady-state SD cost +10 ms or less instead of ~+17 (HYPOTHESIS, v6).
3. **Slight FFN detune at the end** (owner 23:5x 10-19 / 20:3x 10-20: allowed): per-load DMA is linear in width. MEASURED-PHYS
   76.67 ms (F1024) vs 93.46 ms (F1344) per load -> 0.0525 ms per FFN unit per load, x6 loads = **~0.31 ms/token per unit** in the
   PI-bound steady state; RDRAM (6,838,256 vs 7,587,008 B) = **~2,340 B per unit** (ANALYTIC, linear from the measured pair).
   F1344 -> F1280 (structured prune of 64 FFN units + short heal) = ~-20 ms/token, ~-150 KB. Quality cost <= 20% of the C4 lift
   (C4 vs noC4 -0.0167 nats on the fixed old-corpus val -> <= +0.0033, ANALYTIC linear upper bound).
4. **Async SD read** (SC64 fills its buffer while the CPU computes): removes most of the 6.8 ms CPU spin per token (HYPOTHESIS;
   blocked on the SD -> SDRAM path, `2026-10-19_sd_tail_probe_physical_results_v1.md` finding 5).
5. **Small, already measured**: VI off -1.4 ms/token (fe432a2, MEASURED-PHYS); code placement / CDE 0.3-1.0 ms (ab789dd, ANALYTIC).
6. **RDRAM only**: the owner's +10% stretch tier (<= 8,357,228 B) covers up to ~770 KB more if the real build needs it.

## 3. 2.8B-token wave arm list (L255 scale, G2 data, wave 40 recipe apart from token count)

Priority order. Primary metric: the fixed-set rescore (G2 val view n1024, seed 1996) from the start, plus the old-corpus fixed val as
continuity; not the receipt final_val (per-seed val sets, wave 40 finding (2)).

| # | Arm | Why | N64 cost | GPU-h at wave 40 tok/s (MEASURED-HOST-GPU) |
|---|---|---|---|---|
| 1 | COMBO_C4 s1996 (3x2x2, Engram 12x, F1344) | lead candidate if the repaired verdict keeps C4 >= f over noC4 (old-corpus val: -0.0167, beats f) | 617.4 window MEASURED-PHYS; ~568-604 steady ANALYTIC | 2.8B / 229.5k = 3.4 h |
| 2 | COMBOnoC4 s1996 (F1024) | fallback that fits both limits strictly | 522.1 window MEASURED-PHYS (1.92 tok/s) | 3.4 h |
| 3 | X0 s1996 (L255 arch, Engram 1.5x) on G2 | matched control (L255 was the old corpus) | 454.5 SIM | 2.8B / 289k = 2.7 h |
| 4 | X0 s1997 | seed floor f at this scale (the rule needs an X0 pair) | as 3 | 2.7 h |
| 5 (optional) | COMBO_C4 s1997 | second seed on the deciding comparison (C4 vs noC4 is ~3.2 s at 650M) | as 1 | 3.4 h |

Arms 1-4 = ~12.2 GPU-h (~6.1 h on two 4090s); with 5 ~15.6 GPU-h. NorMuon: a paired COMBO_C4 + NorMuon arm only after the L18
adoption scope covers Engram / 817M / INT4 export (your 21:0x scope findings); your call.

Not in this wave: C3' alone (additive check held: observed -0.1261 vs predicted -0.1305 on the fixed old val); MoE (two ladders
worse); Engram above 12x (12x = 3,145,728 rows x 4 heads x 64 = ~805M INT4 params = ~403 MB of the 512 MB SD, ANALYTIC; GPU peak
already 18.8 GB of 24 GB).

Request (not blocking): the wave 40 COMBO_C4 final.pt path, so a later probe can measure the real Engram v2 compute on the console.
