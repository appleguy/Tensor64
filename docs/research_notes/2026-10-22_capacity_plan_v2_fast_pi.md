# Capacity plan v2 after fast PI: the largest model at 1.0-1.5 tok/s (principal plan, t64-codesign, 2026-10-22 15:1x PDT)

Written on Opus before the lane moves to Sonnet xhigh (owner selector 3:0x PM). Labels: MEASURED-PHYS (console, strict verifier),
SIM (event sim, with its own label), ANALYTIC, HYPOTHESIS. Owner goal: largest, most capable model the physical N64 runs at
1-1.5 tok/s, using CPU, RSP, RDRAM, cart SDRAM and SD as fully as is worth it; every speed claim from strict console runs; the
simulator within 10% on held-out runs; tradeoffs to the owner as they appear.

## 1. What changed today
- PI DOM1 (5,4,15,0) streams cart SDRAM x1.314 faster, byte-exact (MEASURED-PHYS, dc2eb8a2). On the real CDB3 token (g5l2 F1344 +
  real Engram on SD): hold 835.4 ms/token = 1.197 tok/s, p5 821.9 (MEASURED-PHYS; v3 ROM fv3_r1 n=1, v1 n=2). Merged 3e1ce996.
- The event simulator predicted that ROM before it ran: 836.2 / 822.5 (frozen 5d450d4b). Held-out record: A -7.996 vs -7.976,
  B +0.028 err, C router placement, shape g4l3 provisional, pifast v2 n=1 HIT (registry `codesign/event_sim/heldout_registry.json`
  on agent/codesign-eventsim bcfaa4d8).
- At fast PI every dense shape is COMPUTE-bound: CPU 358 + RSP 472 run one after the other, PI busy 713, SD 7 (SIM split).
  Fast-PI dense + real Engram (SIM EXTRAPOLATED except G5; `2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv`):

| shape | hold ms/token | tok/s | trunk params | RDRAM tier |
|---|---|---|---|---|
| G3x2x2 F1344 | 524 | 1.91 | 23.1M | strict |
| G4x2x2 F1344 | 680 | 1.47 | 29.4M | strict |
| G4 F1600 | 746 | 1.34 | 32.5M | stretch |
| G5x2x2 F1344 (CDB3) | 836 (MEASURED 835.4) | 1.20 | 35.6M | strict |
| G5 F1600 | 918 | 1.09 | 39.5M | stretch |
| G6x2x2 F1344 | 992 | 1.008 | 41.8M | strict |
| G4 F1792 | REFUSED (RDRAM > stretch) | | | |

- Quality (MEASURED-HOST-GPU, 650M screen vs dense 3-group): +1 group -0.026, +2 groups -0.052, a 3rd loop +0.002 (no gain);
  MoE at equal base -0.031; Engram 12x rows beat 1.5x by -0.033. A2 MoE-vs-dense on the CDB3 base at 3B: verdict ~4:10-4:30 PM.

## 2. Binding constraints in order (fast PI)
1. CPU and RSP serialized: the CPU waits ~471 ms/token on the RSP; the RSP waits on the CPU for its 358 ms. Biggest lever.
2. PI bytes per token: once overlapped, the token floors at PI busy (713 ms for G5 dense, scales with active weight bytes).
3. Cart SDRAM 64 MiB minus prefix: bounds MoE experts (A2 fills it at G5).
4. SD capacity: the ROM's 128-B slot layout (4 rows/sector) holds only the 1x Engram table (134 MB). The trained 12x table needs
   ~1.6 GB in that layout, ~434 MB packed 15 rows/sector, same 8 reads/token (ANALYTIC). Without the repack, the 10B run's Engram
   cannot run on the console.
5. RDRAM 8 MiB: F1792 refused; F1600 rows sit in the stretch tier (owner allows +10%).

## 3. Levers, ranked by params or ms per unit of work
| # | lever | expected (label) | next proof | owner of work |
|---|---|---|---|---|
| L1 | Engram SD repack 15 rows/sector (x5v6_engram_real.h LBA map + builder image) | +~700M params at ~0 ms (ANALYTIC) | strict PASS with the 12x table image; ms unchanged | new bounded task (spec'd, test finish line -> agy Flash via zd while the brake holds; ChatGPT once a slot frees) |
| L2 | CPU/RSP overlap (W7 head + FFN-chunk pipelining) | W7 analog -38.6 at 430 ms; at fast PI up to ~-120 (floor = PI busy) (HYPOTHESIS) | event-sim overlap model (turn 10) freeze, then console | ChatGPT 7dac inc 1 (ROM), 0ef0 turn 10 (sim) |
| L3 | A2 router chunks inside RSP waits | SIM -55.6 at fast PI (P3p fast 911.1 -> 855.5 base) | A2 fast batch must first confirm 911 (wA:t39) | 7dac inc 2 |
| L4 | RSP GEMV kernel efficiency (0.54 VU ops/cycle, stalls 14.6%, ares a776c509) | 10% RSP = -47 ms (ANALYTIC) | ares profile -> kernel change -> console | Sol/ChatGPT thread with the ares profiler (after a slot frees) |
| L5 | Shape: G6 builder + MoE generalisation in the sim (E, Fe, G6) | G6 dense 992 SIM; MoE adds params at ~+19 ms base | predict rows then ROMs | 7dac inc 3 + 0ef0 turn 11 |

## 4. Candidate tiers to carry (HYPOTHESIS until built; numbers are SIM where given)
- T1.5 (<= 667 ms): G4x2x2 F1344 + 12x Engram (+ A2-style MoE if L3 lands). Dense SIM 680 is 13 ms over: needs L2 or L4 margin.
- T1.2: CDB3 G5 + 12x Engram + A2 MoE (shared 704 + 10 x F640). SIM 911 -> ~856 with L3 -> lower with L2.
- T1.0 (largest): G6x2x2 + MoE filling the cart (dense G6 uses 19.3 MB; ~45 MB left for experts, about E=7 x F640 per layer:
  compute with predict once L5 exists) + 12x Engram: ~42M trunk + ~90M experts + ~805M Engram ~= 0.94B unique params near 1.0
  tok/s after L2/L3 (HYPOTHESIS). This is the answer to "largest" if quality per param holds (A2 verdict, then panel).
- Rule (owner): never drop a big quality win (Engram on SD, MoE) for a small ms overshoot; list overshoot + recovery levers.

## 5. Order of work and gates (for the Sonnet successor)
- G0 (now-16:45): score v3 n=3 (`score_paired_batch_v1.py --a cv3 --b fv3 --kind pifast`, frozen v2) -> set registry pifast_v2
  PASS/FAIL; score the A2 fast batch (`--a a2c --b a2f`, frozen f14850cc) -> registry a2_pifast_v1; ledger both. A2 verdict ->
  fill the one VERDICT line in the panel brief, freeze (commit + sha), tell the owner, dispatch the 4 arms on per-panelist
  exports of bcfaa4d8+ (re-read the selector descriptions verbatim before each paid run; GLM = Flash, route
  `ops/fleet/local_job.sh --model wrx80-glm/glm-flash --variant high`, 65k ctx, outputs under /Volumes/NVM/AI_Agent_Runtime/tmp/t64-panel/glm/).
- G1: integrate agent/codesign-eventsim into main after its tests + my review (75 tests at bcfaa4d8); keep frozen/ immutable.
- G2: L1 Engram repack task (smallest, biggest params win); then L2 review (concurrency diffs: use an Opus subagent review
  with one comparison model, owner rule 15:3x) -> sim overlap model -> freeze -> console. Then L3, L5, L4.
- G3: Pareto v4 final = MEASURED anchor per tier + SIM rows with registry labels; hand the tier picks to t64-training as
  pre-registered backlog rows (ranked, stale_if).

## 6. Open risks
- Overlap may expose RDRAM contention the sim does not model (bands only); keep the strict verifier and per-case traces.
- 15-rows/sector packing puts 34-B rows at unaligned offsets; check the CPU extract cost and the SD image builder byte layout.
- A2 at fast PI may miss the SIM if the route gate behaves differently on hardware; that is a held-out test, not a refit target.
