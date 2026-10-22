# Tensor64 event simulator v1: increment 4, held-out C (A2 router placement)

**Acceptance 5: PASS for judged P2G and P3p; P3 remains report-only NO-LAYOUT-MODEL.** All 14 required strict-PASS captures (P1G n=5, P2G n=3, P3 n=3, P3p n=3). No push, console, WRX80, canonical writes or paid inference. Worktree `agent/codesign-eventsim`.

## Pre-freeze chronology and ROM source authority

- Four immutable build snapshots were examined in order: `heldout_x5_v6_a2moe/build_p1_gap_v1/g5l2` (ROM SHA prefix `55bc4288`); `build_p2_gap_v2/g5l2` (`100c0a3f`); `build_p3_defer_v1/g5l2` (`b173a034`); `build_p3p_v1/g5l2` (`560002b6`). Manifest and source SHA-256 hashes are recorded in the frozen JSON. Stage-check OFF; g5l2, MoE E10, 10 loads/token, router FP32 GEMV only for P2G/P3/P3p. P1G and P2G `x5v6_main.c` snapshots are byte-identical, as are P3 and P3p mains. P3p differs in `x5v6_router_defer.h` default-chunk guard and `X5V6_TEXT_PAD=12288`, not active placement. P3p's default remains 128.
- Source controls: P2G invokes all ten 512-element FP32 expert scores synchronously after g0 r0 l0 shared FFN. P3/P3p `x5v6_router_begin` at the same seam initializes the next-token job; a fence pending loop calls `router_chunk` (128 FP32 elements) once per polling iteration; each layer requires 10 experts × four chunks = **40 chunks**, with a per-layer route-issue gate. `token_end` forces any still-active chunks. The 10 layers total **400 chunks/token**. No P3 or P3p trace was opened during this policy derivation.
- Generic event hooks and source-derived router extension committed **before freeze** as `3f6a2ffd6728ac82b29db18e21eea6433ef098c0` (**2026-10-22 11:55:36 PDT**). P1G/P2G-only router synthetic tests; **29 pytest tests passed**. A exact original SIM outputs and frozen A/B hashes remained unchanged.
- Calibration uses **only P1G** `p5_steady` + `p5_sd8_hold_steady` for all non-router durations (r1–r5), and **only P2G** the same two cases (r1–r3) for the incremental FP32 router block. Same ordinal CPU program in P1G/P2G. Extra CPU block at the g0 r0 l0 seam from **hold calibration**: 632,412 / 632,452 / 633,155 / 634,533 CP0 ticks across four timed tokens, median **632,804 ticks** per token; steady-only cross-check median **637,750 ticks**. Each of the 400 fixed 128-element chunks receives 1,582 ticks, with four 1-tick integer remainders. **ASSUMPTION**: the P2G aggregate includes quantization/setup overhead not separately visible; allocate this uniformly, do not invent a per-layer measured duration or hidden fitted setup parameter.
- **P1G in-sample 0.5% gate:** SIM `p5_steady` **936.145397 ms/token**, worst MEASURED-PHYS r1–r5 input error **0.010916%**; SIM hold **956.385440 ms/token**, worst input error **0.001761%**. Both PASS.
- Separate C freeze committed at `42117c1970f83ec4630f290d9b12e3055b7af317` **2026-10-22 11:58:04 PDT**, **before opening any P3/P3p captures or reading the physical-result note**. `codesign/event_sim/frozen/heldout_c_a2_router_prediction.json` SHA-256 **`2bf8510edcc6fc3b7703f7f266c5b8e66ab0a8eb82461584fb54d02d47b2a86c`**, committed alongside matching `frozen/SHA256SUMS`, with unchanged original A/B entries. Model and source hashes, input hashes, 15 per-session sensitivity combinations, policy and the per-token job ledgers are all inside the frozen artifact.

## Frozen SIM predictions and independent physical scores

Physical metric: mean `TOKEN_BEG` 1→2 and 2→3 periods for each strict-PASS `p5_sd8_hold_steady` capture, then median of paired round differences r1–r3. P1G median hold uses **five** runs. The old `docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md` currently describes an earlier one-session campaign, so scoring uses the specified newer captures as authority, not its stale table.

| Case | Frozen SIM hold ms/token | MEASURED-PHYS hold median ms/token | SIM absolute hold-wall error | 0.5% wall check |
|---|---:|---:|---:|---|
| P1G | **956.385440** | **956.384544** | **0.000896 ms, 0.000094%** | PASS |
| P2G | **969.885259** | **969.603499** | **0.281760 ms, 0.029059%** | PASS |
| P3p | **956.385440** | **956.499093** | **0.113653 ms, 0.011882%** | PASS |
| P3, **NO-LAYOUT-MODEL** | **956.385440** | **962.419371** | **6.033931 ms, 0.626954%** | OUTSIDE 0.5%, *not judged* |

| Paired comparison | Frozen SIM delta ms/token | MEASURED-PHYS paired delta per round ms/token | MEASURED-PHYS median delta | Pre-registered verdict |
|---|---:|---|---:|---|
| P2G − P1G, **SEMI-HELD-OUT** | **+13.499819** | +13.218955, +13.174389, +13.239787 | **+13.218955** | **PASS**, 0.280864 ms error = **2.125%** of physical delta, within 10% |
| P3p − P1G, **HELD-OUT** | **0.000000** | +0.128939, +0.107947, +0.048821 | **+0.107947** | **PASS** ≤0.25 ms error; **FAIL separate strict 10%-of-delta** threshold 0.010795 ms |
| P3 − P1G, **NO-LAYOUT-MODEL** | **0.000000** | +6.079904, +6.028224, +5.972672 | **+6.028224** | Report only, not judged |

The frozen descriptive sensitivity bands were: SIM P1G hold **[956.282933, 956.578795]**, SIM P2G−P1G **[13.393440, 13.606581]**, SIM P3p−P1G **[−0.102176, +0.102176]** ms/token. **The observed P2G and P3p paired deltas lie outside these bands, despite their primary PASS verdicts.** This reveals undercovered *cross-build systematic* differences, not a valid frequentist confidence interval.

## Where the router work lands (SIM from source, frozen before physical scoring)

- **P2G**: one unoverlapped block after first shared FFN, **632,804 ticks** per token, with SIM hold delta **+13.499819 ms/token**. No split router chunks.
- **P3/P3p**: **400/400 chunks** execute in the long PI-fence polling intervals for each of four modeled timed tokens; **0 forced** in `token_end`; no extra token-period wall time from the router. The source-defined route for each of 10 layers becomes issuable after each successive 40 chunks. Identical P3 and P3p SIM numbers were frozen because the simulator has **no instruction-cache/layout input**; P3 cannot be rescued by a post-hoc constant.
- The meaningful post-token-boundary PI idle interval is from the **preloaded L1 PI completion to the next L2 PI issue**, **SIM P1G and P3p 22.732 and 22.958 ms** on steady tokens 1/2, versus **SIM P2G 36.232 and 36.458 ms**. These values are in the per-case frozen record. This is distinct from the tiny ISR reissue gap between the final two in-flight loads.

## RETRO only: P3's quantized instruction-cache alias

P3's own `p5_steady` traces, opened **only after the freeze**, reveal **240** per-static-instruction `STAGE_END(2,quant)` durations. Replacing those in the P1G hold program by token/quant occurrence order (no changes to RSP, PI, SD, routes, or frozen prediction) increases CPU quant work **+19.831957 ms/token** (MEASURED-PHYS steady stage-derived SIM input). P3p's steady quant timing remains close to P1G, consistent with the text-padding fix.

- **RETRO SIM** P3 with only P3 quant durations: hold **960.349184 ms/token**, **+3.963744 ms/token** over frozen P3p. All 400 chunks remain in PI-fence waits, zero token-end forced.
- **MEASURED-PHYS** P3 − P3p, paired three rounds: **+5.923851 ms/token**. **RETRO SIM−PHYS error −1.960107 ms/token; DOES NOT fully reproduce magnitude.**
- **RETRO SIM** L1-complete→L2-issue gap rises from frozen **22.732/22.958** to **26.703/26.887 ms** on steady tokens. **MEASURED-PHYS** gap medians P3 **28.529003**, P3p **22.924139**, P1G **22.963125** ms. The physical P3−P3p gap grows **+5.604864 ms**, versus about **+3.95 ms in retro SIM**. This identifies extra exposed quant work during the token-boundary PI idle gap, but leaves an unexplained ~1.96 ms/token relative P3−P3p.
- No fabricated layout correction was applied. This is **RETRO** diagnostic only; the registered C forecast, main acceptance verdicts and A/B freezes remain intact.

## Integrity and next step

Post-freeze scorer `codesign/event_sim/score_c.py` first compares C JSON against Git commit `42117c19` and its committed SHA before reading physical traces. Score output `codesign/event_sim/results/heldout_c_a2_router_score.json` includes per-run hashes, strict flags, paired deltas, individual model-wall checks, physical PI gaps and retrospective quant evidence.

**Summary:** resource/event scheduling predicts the P2G router cost and the near-free P3p overlap within the registered tolerance. The stricter tiny-delta check fails for P3p, the sensitivity band is undercovered for cross-build effects, and the P3 alias retrospective still misses ~1.96 ms/token. The next improvement is explicit quant/cache/PI interaction at the token boundary, held out against a new capture or emulator cycles; do not recalibrate C post-freeze.

STATUS: CONTINUE
