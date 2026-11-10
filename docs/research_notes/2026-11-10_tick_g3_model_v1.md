# Tick G3 runtime discrete-event model v1
2026-11-10 | b-7bk | t64-floor-tick | Model: `codesign/event_sim/g3_sim.py`

## Decision and validation result

**EXTRAPOLATED, not HELD-OUT-VALIDATED.** A single pass-26-calibrated, source-driven event model reaches **817.800 ms/token** by construction, but **0/7** prior physical variants meet the required 3% relative-error threshold. The requested gate was at least 3/7. This implementation does **not** pass that gate; it must not replace the refusal in `codesign/event_sim/predict.py` or assert a predictive hardware floor. Its useful output is an auditable dependency/overlap accounting and a prioritized list of *conditional upper bounds*, not a speed promise.

The source records provide **no exclusive CPU, RSP, SP DMA and PI service traces** for this configuration; many schedules are observationally equivalent. Physical run-to-run binaries also differ in text padding, I-cache alias placement, allocation and instrumentation. A scalar calibration on pass 26 cannot honestly price those differences. The seven published totals were supplied in the assignment and are therefore **not a prospectively blinded experiment**; only the fitting exclusion and fixed configuration mappings are enforced in code.

## Source and geometry

Opened: `benchmarks/n64/g3_champ16k_runtime_v1/{README.md,SPEED_PROFILE.md,attention_pipeline.h,ffn_overlap.h,tile_epilogue.h,guest_binding.h,input_row.h,rsp_scaled_i4_paired.S,run_sustained_physical.py,stage_sustained_profile.py,stage_sustained_guest.py}`; scheduler state in `benchmarks/n64/heldout_x5_v6/{x5v6_ring_sched.h,x5v6_chain.h,x5v6_main.c}`; `benchmarks/n64/e2e_decoder_v1/e2e_core.c`, `codesign/event_sim/g3_runtime.py` (pinned pass-26 telemetry); `codesign/event_sim/sp_dma_phys_v1.json`; `docs/research_notes/2026-10-22_pi_timing_sweep_physical_results_v1.md`. Earlier runtime revisions were checked with `git log -- benchmarks/n64/g3_champ16k_runtime_v1` and the SPEED_PROFILE physical receipts.

A token is **five groups, two layers/group, two recurrent visits per layer**. Each logical layer is streamed **once** and reused on its second visit. Exactly **10 logical ring loads** consume **20 weight PI phases**:

| Component | Bytes/group | Bytes/layer load | Mechanism |
|---|---:|---:|---|
| Attention Q/K/V/O | 660,480 | 330,240 | Shared-prefix PI; paired GEMV and key/value RSP attention |
| Shared FFN | 1,089,792 | 544,896 | Shared-prefix PI; tiled gate/up and down |
| Norm/step | 16,384 | 8,192 | Shared-prefix PI; CPU normalization and residual/step |
| Routed expert | 990,720 | 495,360 | Expert-rear PI, held until entire prior occupant retires |
| **Total** | **2,757,376** | **1,378,688** | **13,786,880 weight PI bytes/token** |

Shared prefix = **883,328 B/load**; selected-expert rear = **495,360 B/load**. Separately, one **272 B** input row and **4,096 B** SD Engram job per token; the 4 KiB SD job is **not** counted again as weight PI. `input_row.h` permits a split at a 64 KiB cartridge boundary; the model represents the common one-piece row (not a weighted probability of splits). `g3_runtime.py` is reused for immutable geometry, not for unearned physical timing labels.

The event graph contains roughly **11,135** integer-tick events. Each has named prerequisite edges, exclusive resources and a deterministically recoverable critical-parent edge; all event start/end times are integer **46.875 MHz CP0 Count ticks**. The exclusive resources are **PI**, **RSP**, **CPU**, **SP_DMA** and **SD/USB**. SD/USB additionally holds PI. Simultaneous CPU and PI or RSP and PI are permitted. The SP_DMA resource is a modeled **exposed penalty proxy**, not a measured N64 bus-occupancy trace.

Key dependency contracts implemented:

1. **Chain and ring:** one in-flight cart PI DMA, serialized shared then expert phases; load `k` occupies slot `k mod 3`. New shared prefix for load `k+3` can start after occupant `k`'s **last shared-down completion** if split ring is enabled; its expert rear still waits for the prior occupant's full pass retirement. Other modes wait for whole-pass retirement. `x5v6_chain.h` has a separate post-shared expert phase and a deferred expert completion state.
2. **Input/SD ownership:** input-priority mode holds new weight issues until deferred SD service and row PI read finish; a previous in-flight DMA cannot be canceled. Legacy mode conservatively permits one outstanding weight load before quiescing for SD/row. SD/USB and row PI exclude weight PI on the shared cartridge bus. A cache-hit path and boundary-straddled input row have no independently measured token distribution.
3. **RSP GEMV:** per 32-row × 64-input tile, RSP arithmetic, then exposed SP-DMA penalty and a fence. Under tile mode the RSP publishes output-complete counters only after each output SP DMA is idle, enabling in-order CPU tile conversion while later RSP tiles run. The final syncpoint remains required. Legacy mode does one CPU epilogue after the full command.
4. **Attention:** `attention_pipeline.h` submits the first two key jobs; after key `h` completes, CPU softmax/weights may run, and key `h+2` can be queued. A separate value output buffer is used for every head. All value work joins before attention finish. RSP key/value work and CPU softmax are explicit, not one monolithic stage.
5. **FFN:** shared gate/up GEMVs and their tiled CPU epilogues precede shared SwiGLU. Expert gate/up projections can be enqueued independently and overlap the shared SwiGLU, using separate output scratch. Its original activation must still match the cached activation. Expert SwiGLU and expert down wait for the correct inputs. Shared-down retirement precedes full-expert retirement.
6. **Head/Engram:** real fused Engram projection GEMV and final rank-128 A/B factors have RSP and CPU work. Rank A must finish, convert and requantize before rank B. A hypothetical tiled in-order rank-B logit/argmax CPU overlap is explicitly counterfactual and requires the existing 32-row output fence.

This is a source-derived **coarse causal DAG**, not instruction-by-instruction PI/SP/CPU arbitration or a guarantee that all event costs are independent.

## Service pricing and identifiability

| Term | Price | Evidence and identifiability |
|---|---|---|
| Cart PI | 19.46 decimal MB/s at DOM1 `(5,4,15,0)`; **708.473 ms/token** for logical weight payload | Physical 64 KiB read sweep; byte rate measured; extrapolation to long shared/expert DMA and concurrent RDRAM activity **not** validated |
| PI fixed cost | **0.22 ms/PI DMA × 20** = 4.400 ms; **712.873 ms** weight total | Sweep observed ~0.22–0.23 ms excess at 64 KiB, **not separately established as a setup intercept** on 883/495 KiB DMA. Input PI adds 0.234 ms under the same extrapolated intercept |
| Paired RSP arithmetic | **514 Ares cycles** per 32×64 2,048-MAC body at nominal 62.5 MHz; old scheduled **803** cycles | Measured Ares **body-only**, no actual on-console RSP execution/queue trace; physical paired end-to-end A/B was not fully controlled |
| SP DMA exposed term | **118.09 RSP cycles/tile** from the production-faithful `sp_dma_phys_v1.json` arm over no-DMA | Measured on **older tile shape**; transfer/issue/stall penalty, **not SP DMA occupancy**, and its transfer to the paired kernel is extrapolated |
| Attention key/value RSP | **0.170 / 0.175 ms/head** | Approximate old profile key/value wait divided by 20 passes ×8 heads; queue wait is **not** standalone RSP execution |
| CPU normalization / quantization / softmax / activation / epilogue | Historical stage walls 34.756, 38.399, 126.750, 74.333, 29.381 ms/token, apportioned by passes and output rows | Older **unoptimized** G3 physical stage walls, including waits/interference. Not exclusive CPU service. Per-head and shared/expert splits are structural assumptions |
| Engram and SD | Engram CPU surrogate **6.591 − 3.962 = 2.629 ms**, SD/USB job **6.722 ms** | Older profile, not isolated pass-26 resource timers; 3.962 ms was RSP **queue wait**, not measured execution |
| Rank head | Historical stage 44.152 ms minus queue wait 17.805 = **26.347 ms CPU proxy**; **20% pre-rank-B**, 80% post-rank-B assumed | Rank ordering from `rank_head.h`; CPU split is **unidentifiable** absent phase counters |
| Miscellaneous | 0.35 ms input decode, 0.15 ms first-visit map, 0.12 ms full retirement per visit | Explicit **unmeasured model assumptions**, not fitted per variant |
| **Only fitted parameter** | **0.565597495 common CPU-wall proxy multiplier** | Bisection on pass-26 **817.8 ms/token** ONLY. This is *not* measured CPU efficiency or utilization. All hardware rates, byte geometry, ordering, SD cost, matrix shapes are fixed |

No second parameter is fit, and **no held-out total affects calibration**. The runtime-specific map/cache, IRQ, SP-DMA arbitration and instruction-cache penalties cannot be separated from the available totals. Fitting seven per-variant residuals would satisfy a score but would not produce a predictive model, so this was deliberately not done. The new PI timing v2 JSON explicitly contains **predictions, not physical measurements**, and was not used to tune a service price.

**Independent pass-26 consistency check, not a calibration target:** pinned `t75_pass26_combined_run_v2` physical G3_BUSY_CHAIN bins yield **69.563/34.024/494.371/219.841 ms/token** (inactive/nonqueue, inactive/queue, active/nonqueue, active/queue). Active chain **714.213 ms** vs model weight PI resource **712.873 ms** (1.340 ms apart). These bins indicate an observed **weight-chain interval**; they do not measure independent bus service or exclusive RSP occupancy. Physical PI bytes captured were **13,765,338 B/token** vs logical **13,786,880 B**, due to token-window boundaries, so a floor from measured bytes is **707.366 ms** vs **708.473 ms** from logical bytes. This proximity does **not** independently validate the total-event DAG or CPU attribution.

## Frozen held-out variants and errors

Predictions below are from `simulate(HOLDOUT_CONFIGS[id], cpu_scale=calibrate())`, with no per-run timing fit, total inspection, pad/link adjustment or score-dependent configuration change. **Signed error = (predicted − observed)/observed.** Runs are the named synthetic **physical-console, 128-token CRC-exact** receipts in `SPEED_PROFILE.md`; observed numbers were supplied by the task.

| Held-out physical case | Source config distinction | Predicted ms | Observed ms | Error ms | Error % | ≤3%? |
|---|---|---:|---:|---:|---:|---|
| Pass 22 tile fence | Old 803-cycle RSP; fence; no input priority, guard or regions | 842.956 | 939.440 | −96.484 | **−10.27%** | No |
| Pass 24 guarded compact | Old RSP, input priority/fence, guard; pad 26624 | 842.956 | 898.690 | −55.734 | **−6.20%** | No |
| Pass 25 split-ring | Old RSP; guarded; regions; pad 22528 | 842.956 | 880.930 | −37.974 | **−4.31%** | No |
| Pass 23 input priority | Old RSP; fence and priority; no guard/regions | 842.956 | 877.090 | −34.134 | **−3.89%** | No |
| Paired unfenced | Paired 514-cycle RSP, expert overlap, no fence/priority/guard/regions | 822.428 | 858.900 | −36.472 | **−4.25%** | No |
| Paired + tile fence | Paired, tiled output fences and input priority; no shared-FFN tiling/guard/regions | 818.471 | 788.760 | +29.711 | **+3.77%** | No |
| Paired + shared FFN tile | Above plus shared gate/up tile epilogues; no guard/regions | 817.800 | 783.900 | +33.900 | **+4.32%** | No |

**Pass count 0/7. Status: EXTRAPOLATED.** The equal ~843 ms predictions in distinct old-code configurations are informative: the PI chain dominates this simplified scheduler and any CPU/slot scheduling differences become hidden, but the physical results differ significantly. The missing mechanism could be I-cache alias/layout, IRQ/PI/CPU interference, per-kernel command cost, RSP/SP queue blocking or other unobserved work; the data cannot identify one unambiguously. Comparing the very fast unfenced paired run with later guarded pass26 is also *not* a clean same-ROM incremental comparison.

## Pass-26 model resources and critical path

| Resource | Modeled busy ms/token | Busy fraction of 817.8 ms | What it means |
|---|---:|---:|---|
| **PI total** (weight + SD + row) | **719.829** | **88.02%** | Exclusive modeled cart PI resource |
| **PI weight only** | **712.873** | **87.17%** | Subset of PI total, not additive |
| **RSP compute** | **284.416** | **34.78%** | Modeled arithmetic + attention jobs, not console occupancy |
| **CPU** | **209.783** | **25.65%** | After fitted CPU stage scale, not measured CPU occupancy |
| **SP DMA exposed proxy** | **52.686** | **6.44%** | Exposed tile penalty, **not actual bus-busy time** |
| **SD/USB** | **6.722** | **0.82%** | Shares PI; never add to PI total |

Fractions of different resources **overlap**, and PI weight is a subset of PI total; they must not sum to 100%. For a pass26 simulated **11K-event** DAG, the 817.800 ms critical-parent chain contains **712.873 ms weight PI + 6.722 ms SD/USB + 0.234 ms row PI + 44.589 ms RSP + 10.009 ms exposed SP-DMA penalty + 43.373 ms CPU**. Zero-duration joins contribute no wall. Dominant chain: token-start SD/row ownership, ten serial shared/expert PI phases as ring slots free, then trailing rank-128 factor and logit processing. Exposed time **above weight-stream PI service** is **104.927 ms**, including the token-start job, final head tail, remaining RSP/CPU and their waits. This is **model-specific**, not proof that 104.927 ms is removable.

## Top five independent overlap / service counterfactuals

One change at a time from the calibrated pass26 configuration. **These are idealized upper bounds**, with the same fitted CPU factor; they are **not additive**, not claimed bit-exact and not calibrated physical savings.

| Rank | Assumed change | Predicted wall saving | Constraint / smallest useful test |
|---:|---|---:|---|
| 1 | Fully hide currently modeled SP-DMA exposed tile penalty | **10.009 ms/token** | Measure real paired-kernel RSP side instruction/DMA counters, then try additional overlap of async SP DMA with vector work; zero exposed time is an unattested limit |
| 2 | In-order logit conversion/argmax on completed **rank-B** tile outputs while later tiles compute | **7.614 ms/token** | Preserve rank-A normalization/quant before rank B and CRC/argmax tie order; only logit-side 80% of historical head CPU proxy is tentatively movable; requires tile-fence-safe consumer |
| 3 | Have token-dependent SD Engram rows staged before this token's current SD/PI handoff | **6.722 ms/token** | Depends on previous token completion/token identity, real SD/PI arbitration and buffer room; cannot simply prefetch arbitrary unknown next-token rows |
| 4 | Eliminate modeled PI per-DMA fixed intercept across 20 loads (hardware sensitivity) | **4.620 ms/token** | Long-DMA fixed intercept is unproven; a physical large-size PI DMA cost sweep is required. This is service elimination, not a demonstrated overlap optimization |
| 5 | Hide all remaining CPU completed-tile epilogue exposure | **0.783 ms/token** | Further exact in-order CPU work under RSP; only safe on DMA-idle fenced tiles. CRC / physical microprofile gate required |

Two additional modeled reorderings produce **0.000 ms** under current bottleneck: swapping attention key/value job submission priority and permitting expert-rear overwrite before full retire. Zero estimated benefit is not evidence of general impossibility, merely a bottleneck property of this simplified model.

**Next measurement to make this useful as a predictor:** on a single pinned ROM instrument per-command RSP start/finish, SP DMA issue/idle, tile-fence wait, ISR/PI completion, exclusive CPU phase intervals and instruction-cache conflict counters or controlled padding sweeps. Capture those timestamps in one common CP0 timebase and record same-ROM A/B counterfactuals. Only then attempt independent fit/validation. The untrained synthetic checkpoint, exact 128/128 token IDs/CRCs and sampled RDRAM high-water do not establish trained-weight or worst-case memory performance.

## Reproduction

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m pytest codesign/event_sim/test_g3_sim.py
# Dependencies: simpy==4.1.2, pytest (codesign/event_sim/requirements.txt)
python3 - <<'PY'
from codesign.event_sim.g3_sim import simulate, opportunities, score_heldouts
r = simulate()
print(r.total_ms, r.busy_frac, r.critical_path[-3:])
print(opportunities()[:5])
panel = {"pass22_fence": 939.44, "pass24_guard": 898.69,
         "pass25_regions": 880.93, "pass23_priority": 877.09,
         "paired_unfenced": 858.90, "paired_fence": 788.76,
         "paired_ffn_tile": 783.90}
print(score_heldouts(panel))
PY
```

No new ROM was built, no SD bank checked or modified, no SC64 activity requested, and no model server contacted. The prior event-simulator refusal has deliberately **not** been relaxed.
