# G3 replay gap (b-7bk.8.14)

Reference 777.092 ms/token = 128-token timed mean, steady cadence, KV 128..255 (mean 191.5), 3x3 ring.
Replay (single token, cold start, `token_triage --expanded --overlap --conservative`): 824.143 ms (+47.05).

## Per-unit replay timeline (single token)
PI 708.26 ms busy, one contiguous run from t=0 (pi_weight x20); RSP 395.09 (rsp_scaled_i4_group 353.22, attention chunks 41.78);
CPU 304.57 (softmax 148.80, activation_quant 62.06, norm_quant 48.20); SP DMA 57.92. PI idle only after t=708.26: 115.88 ms tail (last group's RSP 63.7 + CPU ~50 not hidden).
Replay is PI-bound plus an exposed tail. Gap classes:

| class | effect | evidence |
|---|---|---|
| cold-start single token vs steady cadence | -20.0 ms (824.14 -> 803.20, `analyze_ring_prefetch`) | capture shows PI load active at token entry (TICK_BOUND_SCOPE.md ring mismatch) |
| softmax priced at n=256 smooth worst (43,595 ticks/head) vs the run's mean | -2.4 ms cadence (803.20 -> 800.82); CPU service -16 ms but mostly off the PI critical path | in-situ lever8 capture: 38,937 ticks/head mean (0.8306 ms x 20480 calls), kv mean 191.5 |
| remaining | +23.7 ms (+3.05%) | not closed |

## Applied
`price_graph(softmax_kv_positions=n)`: in-situ physical mean level x measured affine kv shape (`softmax_weight_calibration.json: in_situ`, provenance PHYSICAL in-situ, software bracket). `analyze_ring_prefetch --softmax-kv n`.

## Result (cross-token cadence, prefetch FIFO)
kv=191.5: 800.817 ms vs 777.092 (+3.05%, outside +-2%). Held-out slope: kv 135.5 -> 795.25, 247.5 -> 806.38 (+11.1 ms) vs physical A windows 0-15 776.72 -> 112-127 801.64 (+24.9 ms); model under-predicts kv slope by ~14 ms, i.e. other kv-dependent classes (value reduce, attention DMA/RSP padding) are not scaled. Not within +-2%; not claimed.

## Next
Remaining 47 ms/token PI idle in the prefetch run is dependency stalls behind RSP/CPU in the compute chain; needs an overlap probe (CPU softmax concurrent with RSP K/V command) under sc64_session, not run (console unavailable to this pass). 80.64 ms long tail: not the gap (priced-only replay already overshoots).

## Pass 2: PI arbitration is the dominant uncertainty (bracket, not a fit)
Two-token prefetch replay (kv=191.5 softmax, `analyze_ring_prefetch`): the whole 92.6 ms PI idle gap sits before t1.load03.shared, waiting for t1.p02 retire.
Cause: t1.token.sd_usb (needs PI) is ready at 821.1 ms but ring phases chain back-to-back on PI (each becomes ready at the instant PI frees),
and replay breaks arbitration ties by event id ('t1.load..' < 't1.token..'), so sd_usb/input_pi starve until all three prefetched loads finish (920.7 ms).
Physical capture (TICK_BOUND_SCOPE.md: PI window of relative load 2 active at token 127's first WQ enqueue) says input handoff does not wait behind all 3 loads.
New opt-in `replay(pi_fifo=True)` / `analyze_ring_prefetch --pi-fifo`: oldest-ready PI request first (default unchanged).

| arbitration | cadence ms | vs 777.092 |
|---|---|---|
| event-id ties (default, starves input) | 800.817 | +3.05% |
| PI FIFO | 729.998 | -6.06% |

Reference lies inside [730.0, 800.8]. FIFO leaves 22 ms PI idle vs ~63 ms physical (PI busy 714 of 777); the ~47 ms difference is exposed compute/IRQ work that is still unpriced (zero in replay: rsp_submit/syncpoint/flush/cache/q6, 14k events) or serial CPU-after-RSP waits, not yet separable. FIFO kv sweep (135.5/191.5/247.5: 724.4/730.0/780.9) is non-monotone, i.e. PI-stall dynamics, not trusted. Physical default-ROM arbitration order (sd/input vs ring phase) needs an IRQ-chain trace or probe: next console step.

## Pass 3: physical token-127 PI timeline vs replay (`compare_pi_timeline.py`)
Physical (instrumented run, 783.705 ms/token, CPU-observed PI windows, load 2 in flight at first WQ): PI busy 714.31 ms; one 44.38 ms idle gap after load 2
(waiting for p02 retire); load 3..9 then next token's loads 0,1 run back-to-back, next token's load 2 starts ~783.7 ms after this one (tail 167.6 ms after load 9's PI end, partly filled by prefetch).
Replay, token 127 geometry (softmax kv=255, two-token prefetch): 
| arbitration | cadence ms | gap after load2 | vs physical 783.705 | vs 777.092 |
|---|---|---|---|---|
| event-id ties | 807.13 | 98.9 ms | +2.99% | +3.87% |
| PI FIFO | 781.68 | 73.4 ms | -0.26% | +0.59% |
FIFO + kv=255 lands within +-2% of the *instrumented token-127* cadence and of 777.092, but components do not match (startup gap 73.4 vs 44.4 physical), so this is partly compensating error and is NOT claimed as validated.
Held-out fails: FIFO kv=135.5/247.5 cadences 724.4/780.9 (slope +56.5 ms) vs physical A windows 0-15/112-127 776.7/801.6 (+24.9 ms); at low kv replay is PI-bound (~724) while physical keeps ~69 ms PI idle at every kv.
=> the missing piece is a roughly kv-independent ~45-50 ms of exposed work not in the replay (unpriced CPU/IRQ/RSP submit-sync-flush on the passes feeding PI retire), plus a kv slope that is too steep when compute is off the critical path.
Next: per-callsite pricing of rsp_submit/syncpoint/flush (the lever8 six-capture evidence is unsegmented) or a console probe of those classes on the p00-p02 passes.

## Pass 4: pricing the unpriced CPU classes does not close it
`in_situ_unpriced.py` (`compare_pi_timeline --in-situ-unpriced`): lever8 in-situ means for cache (0.00365 ms/call), q6 (10.09 ms/token), rsp_submit 2.46, syncpoint 1.50, flush 0.29 ms/token = ~16 ms/token, conditional (software spans, not per-callsite). Added to the replay they move cadence only +2..+5 ms (mostly off the PI critical path):
| softmax kv | id-tie | PI FIFO | physical A window |
|---|---|---|---|
| 135.5 | 797.76 | 726.94 | 776.72 |
| 191.5 | 803.33 | 732.50 | 777.09 (default run mean) |
| 247.5 | 808.89 | 783.44 | 801.64 |
Neither arbitration matches all three; id-tie slope (+11) and FIFO slope (+56) bracket physical (+25). Physical differs from replay in tail: after load 9's PI end the physical token needs 167.6 ms to reach next token start; replay 119 ms (kv 191), i.e. the pass 18-19 compute backlog is ~48 ms longer physically, while the startup gap is shorter (44 vs 73 ms at kv 255). Replay prices are contention-free (RSP group 'synthetic-resident', DMA 'no contention'); the missing ~48 ms tail is most plausibly RSP/PI/SP-DMA contention on the last passes, which needs an in-situ per-pass RSP window measurement (physical gemv windows are only enqueue-to-complete, 180 of 7,680 groups).

## Pass 5: console per-pass probe (t64-tick-calib, ROM lever8-evidence `rom-passprobe`, run physical-sc64/t64-tick-calib-passprobe-r1, 128/128 T75 exact)
Probe = per-(16-token kv window x pass x callsite class) CPU-span sums + per-pass wall + first PI issue/complete per token (`tick_evidence.h`, `pass_probe.py`, `PASS_PROBE_SUMMARY.json`). RSP group start/done are not CPU-visible and RDRAM has no room for raw per-group timestamps, so contention is read as sync_wait vs contention-free service.
- rsp_sync_wait is ~2.27 ms/pass in every pass (0-2 and 17-19 alike) and does not grow with kv (w0 vs w7): passes 17-19 show no extra RSP contention versus passes 1-2. The ~48 ms physical tail is not in sync waits.
- Per-pass submit 0.13-0.16, syncpoint 0.13-0.17, flush 0.03-0.04, cache 0.45-0.9 ms: the ~16 ms/token of pass 4 is spread uniformly, none concentrated at the tail.
- softmax is the only kv-dependent class: pass 1 6.7 -> 12.4 ms (w0 -> w7), x20 passes = +112 ms/token CPU, of which the replay's +25 physical slope shows most is hidden behind PI.
- Pass 19 wall 145 ms vs ~35 ms for passes 1-2/17-18 (it includes the post-pass token tail); pass 0 59.5 ms.
- PI startup: first PI issue ~8.0 ms after token start, first completion ~79.7 ms (71.7 ms window, replay 73 ms; the 44 ms 'gap' of pass 3 is a different quantity). Pass 0 begins 8.9 ms after token start, i.e. before the first load completes.
- Caveat: sum of the 20 pass walls (845 ms w0, 951 ms w7) exceeds the 777 ms physical cadence; wall accounting of this probe is unresolved (instrumented-token event 83..84 spans 820-922 ms), so absolute walls are not yet used for repricing.
Replay repricing/arbitration choice NOT done this pass.

## Pass 6: wall accounting settled; arbitration vs the PI window lines (`pass_compare.py`, `PASS_COMPARE.json`)
- Wall accounting: passes do not overlap. sum(20 pass walls) - mean `total_ticks` of the same window = 51.5..54.6 ms, flat in kv (the post-token SD/CRC/sampler work that lands in pass 19's wall; pass 19 = 145 ms vs ~35). So walls = per-pass chain time.
- The probe ROM itself is perturbed: its token cadence is 793.6..896.2 ms per 16-token window vs 778.8..810.2 for the clean lever8 `route` capture (same ROM, no pass aggregates). The +15 (kv low) .. +86 (kv high) ms is kv-dependent (likely D-cache/layout from the +15 KB BSS), so the pass walls are an UPPER estimate and the 777.1/776.7/801.6 references stay the clean ones. Flat figures (sync_wait 2.27 ms/pass, PI load durations) are unaffected; softmax per-pass is not trustworthy from this run.
- PI window lines (each token, k = ring load; load 2 of the previous numbering is in flight at token entry): load duration 71.7 ms flat (replay 70.8); pass 0 begins 0.9 ms after the load-2 issue; load 3 issues after a gap of 53.2/54.3/56.4/.../67.3 ms (windows 0..7, grows ~0.13 ms/kv); load 3 -> load 4 back-to-back (0 gap).
- Replay vs those lines (gap load2->load3, pass-0 start): kv 135.5: id-tie 89.6 / +70.9 ms, FIFO 18.7 / 0; kv 191.5: 95.1 / 24.2; kv 247.5: 100.7 / +70.9, FIFO 75.2 / +45.4. Physical 53 / 0.9 (kv~135), 67 / 0.9 (kv~247). Id-tie starves the token-entry input handoff (pass 0 delayed 71 ms; physical 0.9) so it is rejected by the probe; FIFO matches the pass-0 start at low kv but its gap is 35 ms too short at low kv and flips regime at kv 247.5 (pass 0 +45 ms, gap 75), i.e. neither is the physical arbiter. FIFO is the better of the two and is kept as the working choice, not claimed.
- Per-pass chain time (kv 135.5 / 247.5): physical wall 35.8 / 41.0 ms (p1) vs replay span 30.3 / 34.0; pass 0 59.5 / 64.6 vs 30.3 / 34.0; so the replay chain is short ~5.5-7 ms/pass (~18%) in every pass plus ~26-30 ms in pass 0 (upper estimates, probe perturbation). The probe's attributable per-pass CPU classes (submit+syncpoint+flush 0.33, sync_wait 2.27, cache ~0.5 ms) cover ~3 of the ~5.5 ms.
- Not applied: adding the per-pass deficit as a price would be a fitted constant (perturbed source), so replay prices are unchanged. kv 135.5/191.5/247.5 remain 797.8/803.3/808.9 (id-tie) and 726.9/732.5/783.4 (FIFO) vs 776.7/777.1/801.6.

## Pass 7: control run, layout test, arbitration variants
- Control (clean lever8 `route-v2` ROM, rerun today, 128/128 exact): per-16-token cadence 779.1/778.4/779.9/782.5/785.5/791.1/800.4/810.4 ms = the earlier capture, so there is no hardware drift.
- Probe r2 (aggregates in one 32 KB block, a multiple of the D-cache way, so later .bss symbols keep their cache sets): 794.3..896.6 ms, identical to r1. The +15..+86 ms kv-dependent perturbation is therefore not BSS layout; it comes from the probe code (per-call class accumulation in `g3_tick_end` is the prime suspect). Per-call accumulation is now behind `G3PP_CLASSES` (default off); r3 (pass walls + PI lines only) was built (`rom-passprobe-v4`) but the console run was stopped by the lead for the profiler flash, so its cadence is unmeasured.
- `replay(pi_fifo='input_first')` (SD/input before ring loads, FIFO within class) gives the same cadences as FIFO at kv 135.5/191.5/247.5 (726.9/732.5/783.4; pass 0 still +45 ms at 247.5): the kv-247.5 flip is not an input-vs-load tie.
- Physical load-2 issue is token start +8.0 ms at every kv (PI window lines). `compare_pi_timeline.replay_phases(entry_gate=True)` adds that boundary gate. Gating loads 0-2 (all three) is wrong (cadence 818/824/829 ms, loads 0-1 are prefetched before the boundary); load-2-only result: see RESULT.md / PASS_COMPARE_gate.json if present.
- Load-2-only `entry_gate` (PASS_COMPARE_gate.json): cadence 726.9/732.5/783.4 ms, gap 18.7/24.2/75.2, pass 0 +0/+0/+45.4 ms: identical to ungated FIFO, so the token-boundary gate is not binding; the kv-247.5 regime flip has another cause (not input-vs-load, not boundary gating).
- Clean-capture per-pass deficit: the clean captures (lever8 route/cpu runs) have per-token cadence only, no pass walls, so a per-pass price is not supported by them. Cadence deficit vs FIFO is 49.8/45.4/18.2 ms (non-uniform in kv); filling it with a constant would be a fit and is not applied. Needs the r3 (rom-passprobe-v4) walls once the console is free.

### Offline causal replay: pass-poll slot issue and token-input PI fence (unverified)

- Source mechanism (codesign/event_sim/g3_pi_poll.py, opt-in): firmware x5v6_ring_sched.h:ring_pass_start retires a recycled load's shared/whole slot only at the following pass-entry poll (x5v6_main.c:chain_pass_start), whereas the graph's pNN.shared_retired is a computation completion marker, not a hardware issue authorization. In cross-token prefetch, t1.load02.shared must not overtake t1.token.input_pi; the real PI windows put load02 issue ~8.0 ms after token start and p00 begin ~0.9 ms after load02 issue. No duration was added, rescaled or chosen by KV.
- Reproduced previous FIFO 726.94/732.50/783.44 ms and id-tie 797.76/803.33/808.89 at KV 135.5/191.5/247.5, vs independent clean physical 776.72/777.09/801.64. FIFO's 247.5 pass00 +45.4 ms offset is exactly one 45.37 ms shared PI transfer: the missing input-before-load02 fence lets the load overtake input when the previous token's longer KV delays handoff. With the firmware issue fences + FIFO: 730.693/736.260/741.831; p00 offset 0 at all KV, load02-to03 gap 22.43/28.00/33.56 vs physical ~53–67 ms. This explains the regime flip, NOT the outstanding physical gap (-5.93/-5.25/-7.46%); do not claim a within-2% prediction.
- Independent physical PI+SP transfer service measurements (g3_sp_dma_occupancy_calibration.json) are occupancy bounds from synthetic paired probes, not real G3 RDRAM arbitration. In the mid-KV replay, switching idle/lower to stream/lower adds 0.77 ms, stream/upper + concurrent PI numerics adds 2.56 ms, in-situ RSP attention chunk +0.65 ms; all far below ~41 ms. These measurements rule out simply swapping those isolated service prices as the full explanation. Live RSP DMEM buffer stalls, K/V stream vs weight PI ordering, CPU writeback bursts and page/bank conflicts have no low-perturbation per-pass physical decomposition, so none is asserted as a cause. The 128-token r1/r2 probe perturbs cadence by 15..86ms; do not use its per-pass walls as fitted residuals.
- Counterfactual checks: input gate alone changes FIFO long-KV 783.44 to 738.07 ms but leaves short/mid 726.94/732.50 unchanged; next-pass poll alone adds 3.76 ms at all KV without fixing long pass00. With *both* causal edges, FIFO and id-tie replay converge at every KV within 0.008 ms (id-tie 730.700/736.267/741.831). Thus the original opposite 2–6% errors cannot identify the physical arbitration order; they are largely two different arbitrary tie resolutions with a missing input boundary.
- A minimal <=1% perturbation physical confirmation/falsehood test is specified verbatim in lanes/t64-tick-calib/INBOX.md: load02/input ordering; load03 eligibility/issue vs pass03 slot-retirement poll, SD hold, PI_BUSY and K/V SP-DMA state, with probe-on/off identical-layout ABBA per-16-token windows. No console, flash or lock access by this lane.

## Pass 8: console ABBA of r3 and a layout-clean light probe (t64-tick-calib; raw: Tensor64-Private/physical-sc64/t64-tick-calib-passprobe-{r3-abba2,v5-light-abba,v5-pad0-abba})
- Clean A (rom-off-wrapper) 784.0 ms/token in four runs (783.99-784.01), all 128/128 T75 exact, 255/255 guards. Windows 0-7: 777.0 776.3 777.7 779.4 782.3 785.2 792.3 801.8.
- r3 (rom-passprobe-v4; route edges + hooks + pass walls) B1=B2=789.2 ms: per-window vs A +0.30 +0.30 +0.31 +0.44 +0.46 +0.94 +1.23 +1.31 %. FAILS the 1% gate at kv ~239.5/247.5 (it equals the old route-v2 control, so the route edge capture itself costs ~1% at long kv).
- Light build (`T64_G3TK_LIGHT=1`: no per-call hooks, no detail edges, pass walls + PI lines only) at the default --text-pad 4096: 840.9 ms, +1.8..+11.5% rising with kv, the same shape as r1/r2. Cause is TEXT LAYOUT, not probe work: the attention function lands at I-cache offset 0x2c00 (clean), 0x3000 (route-v2), 0x3400 (r3), 0x3c00 (light; its 2340 B wrap past 16 KB onto the vector/ISR region). Disproves "probe code is the perturbation" of pass 7.
- Light + `--text-pad 0` puts attention at 0x22c00 like the clean ROM: B1=785.96, B2=785.97 ms, per-window +0.13 +0.14 +0.14 +0.19 +0.19 +0.27 +0.46 +0.47 % (<=0.5%, gate passed, 128/128 exact). A2 of that session failed bank verification before upload (A1 only for its gate).
- Passes do not overlap: sum(20 walls) - window cadence = 51.5/54.1/54.6 ms (post-token tail booked into pass 19), flat in kv. Pass walls (kv 135.5): 57.0 33.0 31.5 32.5 | PI-wait passes 4/8/12/16 = 33.9/45.5/46.1/46.0; (kv 247.5) 60.5 36.6 35.0 36.0 | 37.3 each.
- Against the poll-fenced FIFO replay (`pass_stall_probe.py`, `PASS_STALL_PROBE.json`), physical minus replay span per pass: pass 0 +23.3/+23.4/+23.0 ms (kv-flat); the 15 non-PI-wait passes +2.2..+3.5 ms each (kv-flat, ~+3 total/pass); PI-wait passes 4/8/12/16 are -7.8/-7.5/-6.9/-7.0 (kv 135.5) to -0.6/-4.5/-4.6/-4.5 (kv 247.5), i.e. the replay over-stalls them and less so at high kv. Net +34/+35/+46 ms. Load03 issues 44.4/50.2/54.6 ms after load02 completes (replay lags by the same ~23 ms of pass-0 excess: 116.1/121.9/126.3 vs 93.2/98.8/104.4 after load02 issue).
- Not priced. Every excess above is a replay residual; the only independently observed per-pass CPU stalls are the r1 class spans (rsp_sync_wait 2.27 + submit/syncpoint/flush 0.33 + cache ~0.5 = ~3.1 ms/pass, flat in kv) which match the +3 ms/pass, but they come from the perturbed r1 build and the light ROM carries no class counters. Pass-0 +23 ms and the PI-wait overshoot have no independent observation yet. kv 135.5/191.5/247.5 stay 730.7/736.3/741.8 (-6.0/-5.2/-7.5%) vs 776.7/777.1/801.6.

## Pass 9: in-pass stamps on the layout-clean light probe (t64-tick-calib; raw: Tensor64-Private/physical-sc64/t64-tick-calib-passprobe-v6-ps-abba2; build rom-ps-v6-pad15k = G3TK_LIGHT + T64PS stamps, --text-pad 15360)
- Layout: attention/quantize_act/norm_quant/kv_store at the clean I-cache offsets mod 16 KB (0x2c00/0x1000/0x2240/0x3200). Gate vs A1 (784.00 ms, 128/128): B1 +0.10 +0.11 +0.09 +0.13 +0.14 +0.22 +0.42 +0.42 %, B2 +0.08..+0.42 %, both 128/128 exact (kv 135.5/191.5/247.5 = windows 0/4/7: +0.10/+0.14/+0.42 %).
- T64PS stamps (CP0 offsets from token start, mean of 16 tokens/window): pass-1 prepare (closes pass 0): sd_pass1_ready total 5.96 ms (sd_service 0.01 ms; the rest is engram), chain_pass_start 0.02, map 0.77, flat in kv. PI-wait passes 4/8/12/16: fence wait (EV_FENCE_END minus post-chain_pass_start) 0.01 ms at every kv/pass, map 0.77 ms.
- So the weight load has always finished when a PI-wait pass starts (observed zero PI wait): the replay's PI-wait passes 4/8/12/16 (excess -0.6..-11 ms) over-stall by a replay-side load schedule, not a hardware stall. Pass 0 (wall 57.1/59.0/60.5 ms, replay +23.3/23.4/23.0): only 6.7 ms of its tail is observed stall; ~17 ms is inside the pass-0 body (begin-of-pass 0 to prepare of pass 1 = ~50.3 ms vs ~33 ms for a normal pass) and is NOT yet localised. Engram events and pass maps are already in the replay graph, so these observed stalls do not close the residual.
- Not priced: no observed stall is both absent from the replay graph and large enough; the +3 ms/pass class counters were not run.
