Incomplete: Tick certificate remains blocked by 2,152 unpriced services and nine graph omissions; the sparse RSP command-stamp ROM is built but lacks physical device clocks.
Changed: Ingested all six 128-token CPU/route captures into conditional Tick prices, recomputed VSum/ring counterfactuals, and added opt-in RSP DP-clock/null ROM and protected capture RUNBOOK (e4a66955).
Verified: --certify correctly returns false; 34 focused host tests pass; RSP overlay 2,544-B IMEM / 3,376-B DMEM, active and null host 128/128 exact, default-off ROM byte-identical.
Measured: 320 new CPU candidates, replay 817.463 vs 783.779 ms; lever3 re-predict -0.519 vs +1.881 (error -2.400), lever7 +49.172 vs +120.623 (error -71.451), zero-loss route owner gap 65.268 ms/two late tokens.
Next: Authorized hardware seat uses sc64_session --hold-timeout 3600 for RSP off/null/clock capture, physical DP-rate bridge, then bounds SP-DMA in/out before another certification attempt.

## Lever8 physical CPU/route ingestion and exact certification status

Six source-matched captures from private working b-7bk-lever8-v2-20261112-174528 all passed 128/128 T75, guards 255/255, lost_main=0, lost_irq=0, actual high-water 7,588,896 B. Their merged capture hash is read and verified against all six individual receipts, not accepted from a summary alone. The strict 7,597,480-B cap leaves 8,584 B of observed headroom. The source can be loaded by optional tick.py --certify --cpu-evidence /absolute/path/to/MERGED_TICK_PRICE_INPUTS.json; when omitted the former baseline remains unchanged.

Of 2,472 prior unsupported service events, only 160 ordered softmax and 160 checked ValueDot reductions match the measured per-token CPU-call counts exactly. Those **320 conditional CPU-bracket prices** enter Tick without claiming exclusive CPU utilization (IRQ and probe overhead remain). Mixed RSP-submit, syncpoint, flush, Q6 and cache-site aggregates are deliberately *not* divided across different geometries. Original catalog priced 69,775, prior conditional overlays 19,590, and exact matched CPU adds 320, leaving **2,152** service events without defensible new prices. Nine graph omissions remain; certificate_valid and certified are both false.

### Residual by resource

| Resource | Unpriced events | Largest classes |
| --- | ---: | --- |
| CPU | 1,888 | rsp_submit 503; cache_writeback 326; rsp_syncpoint_issue 200; rsp_flush 160; cache_invalidate 154; unpack_dots 103; q6_to_float 100; other 342 |
| SP DMA | 182 | short sp_input_dma_sums 182 |
| RSP | 80 | counter_init_complete 40; rsp_command_done 40 |
| PI (including SD/USB) | 2 | input_pi 1; sd_usb 1 |
| **Total** | **2,152** | **Nine graph omissions remain** |

The conditional full-token replay is 817.463168 ms against the separately measured uninstrumented 783.779-ms baseline (+33.684168 ms); this worsened aggregate fit must not be adjusted away with an artificial residual or misrepresented as validation. Full source-class ledger is codesign/tick_e2e/LEVER8_CERTIFICATION_SUMMARY.json; the Tick report is codesign/tick_e2e/lever8-cpu-certify-v2/report.json.

### The two console sign/magnitude misses

Validated route-only source stamps identify 65.267797 ms across TWO late-token ring-owner refusal/release gaps (44.098240 and 21.169557 ms), plus 7.780587 ms sampled SD hold. CPU eligibility observations precede the PI issue by at most 0.026496 ms. The large timestamp difference between route publication and a future issue is **route age**, not an exposed dispatcher wait. These are 3x3 baseline topology stamps, NOT measured 4x2 rear-slot or changed ValueDot kernel stamps.

Lever7 split ring: original conditional Tick +2.793899 ms/token, CPU-overlay replay **+49.172309**, physical ABBA +120.622823, revised underprediction 71.450514 ms/token. Physical PI software-bracketed occupied window increased 172.784923 ms/token and PI wait aggregate 96.428883 ms/token; model-stage time changed only +0.284018 ms/token. Reusing two expert rears (k+2 leases) can stall the PI chain, but variant-specific route/owner timestamps are absent. The exact +120.623-ms cause is not established by the baseline route trace. The posterior replay remains an uncertified hypothesis.

Lever3 VSum: original conditional Tick -0.789952, new CPU-overlay re-prediction **-0.518592**, physical ABBA +1.881368, revised sign miss -2.399960 ms/token. The code collapses two 128-token ValueDot commands to one 256-token command, moves KA/KO scratch, removes a CPU checked sum and a short output DMA but changes command/DMA timing. Physical model-stage +0.554367 ms/token, PI software window +0.134786 ms/token, and unchanged weight bytes show why CPU-only removal was insufficient. Exclusive RSP/SP DMA and their overlap remain unmeasured; no cause-specific residual is fitted.

### RSP device-side probe and safety

Default-off opt-in --g3-rsp-command-stamp and null-clock control are isolated in lever8-evidence/rsp_command_stamp.py and its header. The real RSP KeyDot/ValueDot command reads COP0_DP_CLOCK at start (before activation DMA) and after its normal output DMA, writes a 16-byte record to proven-dead KW0 DMEM and emits one extra DMAOut after the bracket. The CPU retains 16 sparse tokens x 2 commands in small isolated mailboxes and dumps only after timing. The clocked/null linked overlays are identically sized: **2,544-B text IMEM / 3,376-B data DMEM**. The full guest ELF adds +336 text, +216 data, +656 BSS = **+1,208 linked bytes** against off. Both active and null images compile and host replay 128/128 T75 exact; the no-flag wrapper ROM is byte-identical to the direct canonical builder at the same path/revision. These host replays do NOT execute the actual RSP kernel; a physical same-bank parity, guard, DP-rate and overhead capture is mandatory.

RSP_STAMP_LOCK.json pins the linked section sizes and SHA-256 ROM/host receipts. The next hardware-seat capture uses **--hold-timeout 3600** (not just wait timeout), tests off/null/stamp images in fresh sc64_session outputs, requires 32 lossless K/V stamp records and a physically verified DP clock. This measures *inclusive RSP command wall*, not exclusive RSP versus SP-DMA occupancy; the next rung for DMA issue/last-busy/first-idle bounds and clock bridge is codesign/tick_e2e/RSP_SP_DMA_NEXT_STAMP.md. The parser codesign.tick_e2e.ingest_rsp_command_stamp refuses incomplete records or ambiguous DP clock wraps.

### Exact commands (Mac Pro host, no hardware)

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3
    E=/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json
    $P -m codesign.tick_e2e.tick --spec codesign/tick_e2e/g3_reference_arch.json --certify --cpu-evidence "$E" --out codesign/tick_e2e/lever8-cpu-certify-v2
    $P -m codesign.tick_e2e.reprice_console_variants --cpu-evidence "$E" --out codesign/tick_e2e/LEVER8_VARIANT_REPRICING.json
    $P -m codesign.tick_e2e.route_ownership_evidence /Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/route/guest_usb.log --out codesign/tick_e2e/LEVER8_ROUTE_CAUSALITY.json
    $P -m unittest -q codesign.tick_e2e.test_physical_cpu_pricing codesign.tick_e2e.test_rsp_command_stamp codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.test_merge_tick_evidence codesign.tick_e2e.test_heldout_preregister codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 codesign/binding_chain_750/lever8-evidence/test_rsp_command_stamp.py -q
    python3 codesign/binding_chain_750/lever8-evidence/test_lever8.py -q
    cmp codesign/binding_chain_750/lever8-evidence/rom-rsp-off-v1/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever8-evidence/rom-rsp-off-v1-wrapper-archive/g5l2/x5v6_g5l2.z64

See the ACTIVE RSP capture steps near the top of codesign/binding_chain_750/lever8-evidence/RUNBOOK.md. No console, SC64, WRX80 or model server was touched by this coding seat.

---

## Prior results retained verbatim below

## Changed
- Commit `edfe6499`: `certify_trace.py` exhaustively partitions the full expanded G3 graph into catalog-priced, measured-source candidates, and unsupported event services by operation, resource, source, and geometry; adds diagnostic replay with resource-busy union and four tests. `tick.py --certify` now includes this evidence audit and cannot mark conditional sources as a certificate.
- Commit `578f72b6`: `CERTIFICATION_AUDIT.json` contains exact counts, all 22,062 original unpriced events grouped, the 2,472 residual event IDs, reason for each group, and calibration provenance for each conditional candidate; `HOLDOUT_PREDICTIONS.json` freezes model predictions and source SHA-256s for lever3 and lever6; `heldout_preregister.py` evaluates future strict A-B-B-A matched hardware captures. Three more tests pass.
- Both commits touch only `codesign/tick_e2e/`; source lever3/lever6 files and private console data were read-only. No console, SC64, WRX80, or model server operation occurred. Lead notified via the `tensor64-lead` inbox with pinned pre-ABBA predictions.

## What is and is not priced
The exact expanded token graph has **159,983 events**, of which **91,837** have service references and **68,146** are structural events with no service (not physical zero-duration estimates). The strict existing catalog prices **69,775**. The *full-profile* baseline leaves **22,062** without catalog prices. Existing synthetic/physical-source overlays price **19,590 more conditional candidates**, with evidence classes: 11,270 observed-poll upper envelopes, 7,680 in-situ attention chunk candidates, and 640 isolated RSP vector/result estimates. **2,472 still have no justified exclusive service price**. These partitions sum exactly to 91,837, with no missing or double-counted IDs.

Largest originally missing groups: 7,680 attention RSP chunks (in-situ body observations, not exclusive resource occupancy), 6,721 128/256-B SP input DMAs (no catalog fit for that source/shape), 3,908 128/256-B SP output DMAs, 640 short attention vector DMAs, 503 CPU RSP submits, 326 cache writebacks, 320 RSP attention vector loads, 320 RSP result initializations, 200 RSP syncpoints, 183 short SP sum DMAs, 160 softmax, 160 ordered sums, 160 flushes and smaller remaining groups. See `CERTIFICATION_AUDIT.json.catalog_unpriced_groups` for exact geometry and source counts.

Largest unsupported residue: 503 CPU `rsp_submit`, 326 cache writebacks, 200 syncpoint issues, 182 short SP sum DMAs, 160 each checked ordered additions / softmax / flush, 154 cache invalidates, 103 unpack, 100 Q6-to-float, plus smaller CPU, counter and terminal services. The apparent **138.371-ms attention softmax stage** is RSP-*outstanding* wall, not 160 exclusive CPU softmax prices. The **7.402-ms V unpack/sum stage** includes already-catalog-priced cache/unpack time and cannot be transferred wholesale to checked additions. Short SP DMA issue-to-poll time is not exclusive bus busy; the 16.878-ms ring PI fence includes waits and must not be invented as CPU service. The 9 graph omissions include guest IRQ/cache behavior, cross-token ring ownership, physical SP DMA contention and other buffer/overlap semantics.

No residual was fitted to the aggregate 783.779-ms token. That is intentional: a total-token fit is insufficient evidence to certify individual event prices or previously omitted shared-resource scheduling.

## Replays and uncertainty
| Scope | Modeled ms/token | Residual vs 783.779 untraced console | CPU busy | RSP busy | PI busy | SP DMA busy |
|---|---:|---:|---:|---:|---:|---:|
| Strict catalog, 22,062 unknowns diagnostic-zeroed | 794.083285 | +10.304285 ms | 108.717888 ms / 13.6910% | 353.311061 ms / 44.4929% | 708.197120 ms / 89.1842% | 57.921579 ms / 7.2941% |
| Catalog plus 19,590 *conditional* candidate prices, 2,472 still diagnostic-zeroed | 801.698048 | +17.919048 ms | 108.717888 ms / 13.5610% | 395.247275 ms / 49.3013% | 708.197120 ms / 88.3371% | 72.757205 ms / 9.0754% |

These are **diagnostic replay** utilization values, not physically exclusive CPU/RSP/PI device utilizations. The candidate overlay adds **+7.614763 ms** of modeled critical-path wall, not an observed penalty. There is **no defensible finite ±ms statistical interval** or certified residual while unknown work, inclusive DMA polls and graph omissions remain. The preceding CPU-fit 788.34-ms result (reported in commit `43f2b53f`) is a *different, stage-fitted scenario* and is not a pricing certificate. The console stage-acc run is hook-instrumented: **806.3410825 ms/token**, 308.100586 CPU-only stage ms, 498.2404965 RSP-outstanding stage ms (not RSP utilization). Lever6's 126-token ring trace measures **795.023873 elapsed**, **716.722964 ring transfer** and **78.300909 ring-nontransfer** ms/token; the latter cannot be classified as free PI without owner/route stamps.

## Held-out preregistration before hardware ABBA
- **Lever3 VSum:** on-minus-off **−0.789952 ms/token** *conditional Tick critical-path sensitivity* from a frozen pre-hardware source model (780.960405 -> 780.170453); corresponding physical-anchor scenario **782.984568 ms/token** and nominal removable CPU work **5.266347 ms/token** if fully exposed. Actual physical sign, effect and variance remain unknown. Reject mismatched CRCs, memory guard failures or non-matched ABBA.
- **Lever6 route-wakeup:** **point prediction unavailable**, not zero. This change adds a guarded CPU poll after route publication; the existing trace lacks exclusive poll/eligibility/PI-idle attribution. The documented seven gap-recovery scenarios are assumptions, **not** forecasts. The previous zero ring3→ring4 Tick gain is not a route-wakeup prediction. The output includes a strict ABBA evaluator.
- Source files and hashes, exact assumptions, and ABBA acceptance contract are pinned in `HOLDOUT_PREDICTIONS.json`.

## Verification commands (Mac Pro; no hardware access)
```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
P=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3
$P -m pytest -q codesign/tick_e2e/test_tick.py codesign/tick_e2e/test_analyze_path_2toks.py codesign/tick_e2e/test_study_unpriced_pricing.py codesign/tick_e2e/test_certify_trace.py codesign/tick_e2e/test_heldout_preregister.py
$P -m pytest -q codesign/tick_e2e --ignore=codesign/tick_e2e/test_tick.py --ignore=codesign/tick_e2e/test_analyze_path_2toks.py --ignore=codesign/tick_e2e/test_study_unpriced_pricing.py --ignore=codesign/tick_e2e/test_certify_trace.py --ignore=codesign/tick_e2e/test_heldout_preregister.py
$P -m codesign.tick_e2e.certify_trace --out codesign/tick_e2e/CERTIFICATION_AUDIT.json --stage-acc /Volumes/NVM/Tensor64-Private/working/b-7bk-stage-acc2-run1/stage_acc.json --pi-timeline codesign/binding_chain_750/lever6/PI_TIMELINE.json
$P -m codesign.tick_e2e.heldout_preregister --out codesign/tick_e2e/HOLDOUT_PREDICTIONS.json
$P -m codesign.tick_e2e.tick --spec codesign/tick_e2e/g3_reference_arch.json --out codesign/tick_e2e/certify-cli --certify
jq '{certified,certification_reason,coverage:.certification_audit|{catalog_priced,candidate_priced,remaining_unpriced,graph_omissions}}' codesign/tick_e2e/certify-cli/report.json
```
Direct `--certify` CLI: **process ran successfully, but `certified=false`**, `optimality_gap=null`, physical held-out aggregate error +1.315%; source audit correctly refuses a genuine certificate. Certification, priced-replay, DMA evidence, zero-PI anchor and held-out targeted suite: **37 passed, 49 subtests passed in 313.50s**. The zero-PI anchor remains meaningful: two-token cadence **774.559509 ms/token** with normal PI becomes **459.871509 ms/token** when weight PI cost alone is removed; decoded CPU/RSP services remain priced and the original logical traffic geometry is unchanged. Four audit tests and three held-out tests also passed individually. All 299 collected Tick tests were verified in two non-overlapping partitions: **37 passed + 49 subtests** (targeted calibration, Tick entry point, zero-PI, evidence and held-outs) plus **256 passed, 6 skipped + 32 subtests** (all remaining tests), for **293 passed, 6 skipped, 81 passed subtests** in total. An initial one-shot full-suite run hit an artificial 240-second cap without a reported failure; split runs completed successfully.

## Single next step
Have the authorized hardware measurement seat obtain *exclusive, semantically mapped* CPU dispatch/IRQ/cache, RSP/SP-DMA and route-publish-to-PI ownership/eligibility service traces, including 128-token repeated control/variant ABBA parity, so the 2,472 missing event prices and nine incomplete graph semantics can be discharged without aggregate fitting. Then rerun the ledger and `--certify`. This lane must not touch hardware.
