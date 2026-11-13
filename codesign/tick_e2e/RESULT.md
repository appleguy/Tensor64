Incomplete: Tick cannot certify: 2,152 unpriced services (CPU 1,888; SP DMA 182; RSP 80; PI 2) and nine graph omissions remain.
Changed: Ingested physical 32-sample inclusive RSP command duration into Tick, re-predicted VSum/ring, built default-off SP-DMA input/output clock probes with matching nulls (d848e015).
Verified: 40 focused host tests pass, four new ROMs host T75 128/128 each, same-root default-off ROM byte-identical, max overlay 2,568 B IMEM / 3,376 B DMEM.
Measured: RSP K 0.080011 / V 0.086233 ms inclusive; replay 817.509 vs console 783.780 (+33.729); lever3 -0.519 vs +1.881 (miss -2.400), lever7 +56.428 vs +120.623 (miss -64.195).
Next: Authorized hardware seat captures guarded SP-DMA input/output/null call bounds under --hold-timeout 3600; then measure actual SP busy/idle and fused ValueDot variant clocks.

## Physical RSP command evidence, Tick re-certification and new SP-DMA probe

This continuation uses *actual* guarded console receipt
/Volumes/NVM/Tensor64-Private/working/b-7bk-rspcmd-20261112-194235/
RSP_COMMAND_CANDIDATES.json, not a synthetic counter. The coding seat did
not touch console, SC64, WRX80 or any model server. The authorized hardware
seat's off/null/stamp arms were 783.783542 / 785.420429 / 785.416811
ms/token, exact 128/128 full-logit T75, guards 255/255, SP/PI errors
zero, high-water 7,579,584 / 7,580,800 / 7,580,800 B. The 32
physical RSP CP0 DPC_CLOCK samples (16 K + 16 V, lost 0) used the
measured 62,500,000-Hz physical clock rate. Mean *inclusive* command
wall: K=0.080011 ms, V=0.086233 ms. Stamp-minus-null was -0.003618
ms/token, noise sized, NOT a negative probe service cost. The physical
ROM/guard/T75 evidence is re-read and checked against the original
source JSON. Source SHA and pricing method are pinned in
codesign/tick_e2e/RSP_COMMAND_CERTIFICATION_SUMMARY.json.

### Conditional Tick price, not exclusive double counting

codesign/tick_e2e/physical_rsp_command_pricing.py adds a STRICT opt-in
--rsp-command-evidence path to tick.py --certify and certify_trace.py.
It verifies the 32 RSP stamps against raw device USB, physical results,
control/null results, full 128-token trained oracle, and high-water caps,
then applies command-wall **ENVELOPES** to exactly 320 original KeyDot
and 320 original ValueDot commands per G3 token. It replaces prior
conditional prices on 5,120 K and 2,560 V already-priced RSP chunks.
It does not add 640 full inclusive command walls on top of the existing
SP-DMA/vector/chunk prices. The nested DMA/setup candidate sum is
subtracted under an explicitly labeled *assumed serial-service model*,
and the remaining envelope is distributed by the older measured
chunk weight. This is a conditional sensitivity calculation, NOT
evidence of exclusive RSP compute or SP-DMA bus occupation.
No newly unpriced event becomes certified.

Rerun verdict: 159,983 graph events, 91,837 service references,
69,775 catalog-priced, 19,910 conditional candidates (including 320
previous CPU exact-count matches), and 2,152 unsupported services.
The new physical command envelope replaces 7,680 existing candidates
but adds **zero** new exclusive service prices; nine graph omissions
still block certification. Breakdown of remaining unpriced events:

| Resource | Unpriced | Notable missing classes |
| --- | ---: | --- |
| CPU | 1,888 | rsp_submit 503; cache_writeback 326; rsp_syncpoint_issue 200; rsp_flush 160; cache_invalidate 154; unpack_dots 103; q6_to_float 100 |
| SP DMA | 182 | short sp_input_dma_sums 182 (32/40/44-B and related geometry), not measured by baseline Key/Value vector probes |
| RSP | 80 | counter_init_complete 40; rsp_command_done 40 (completion milestones, not inclusive command service) |
| PI | 2 | input_pi 1; sd_usb 1 |
| **Total** | **2,152** | **9 source graph omissions** |

The diagnostic replay with CPU-only envelopes was 817.463168
ms/token. With the physical inclusive RSP command wall it is
**817.509120 ms/token**, a +0.045952-ms critical-path change, against
the independently measured uninstrumented reference 783.780 ms/token:
**+33.729120 ms/token** discrepancy. No missing device service is
backfilled from this total-token residual. The actual Tick report is
codesign/tick_e2e/lever8-rsp-certify-v1/report.json. Its
certification_audit.certificate_valid=false and top-level certified=false.

### Lever3 and lever7 counterfactuals after RSP source re-pricing

- **Lever3 VSum** original preregistered model -0.789952 ms/token,
  CPU/RSP-inclusive revised model **-0.518592**, ABBA actual
  **+1.881368**, signed model error **-2.399960 ms/token**.
  The baseline measured 128-position ValueDot K/V command service
  changes neither A nor the unmeasured fused-256 B service in the
  existing graph. Therefore **0.000 ms of the 2.400-ms miss is proven
  causally explained by a measured variant RSP command difference**.
  The source code merges 320 original ValueDot 128 commands/token to
  160 fused ValueDot 256 commands. To explain the full miss solely
  by fused-command wall, each fused command would need an *additional*
  ~0.014999747 ms beyond twice the baseline V mean, i.e. ~0.187466 ms
  inclusive per fused 256 command. This is a hypothesis/threshold,
  not an observed or fitted price; physical fused 256 command timing,
  SP DMA geometry and PI contention are missing.
- **Lever7 ring split 4 shared / 2 expert** original Tick +2.793899
  ms/token, source-repriced two-token conditional replay from
  3x3 **797.144384** to 4x2 **853.572416**, or **+56.428032**
  ms/token; actual ABBA regression **+120.622823**, revised error
  **-64.194791 ms/token**. Previous CPU-only re-prediction was
  +49.172309. The new envelope explains an additional modeled
  ~7.255723 ms, not the remaining 64.195. Physical B PI
  window increased +172.784923 ms/token, PI wait +96.428883,
  but baseline 3x3 route samples cannot identify variant 4x2
  expert-rear busy duration or exclusive bus overlaps.

All re-prediction outputs are DIAGNOSTIC and use zero placeholders
ONLY on a clearly named unpriced sensitivity replay, not on the
physical service ledger. The detailed locked results are
codesign/tick_e2e/LEVER8_RSP_VARIANT_REPRICING.json and
RSP_COMMAND_CERTIFICATION_SUMMARY.json.

### New opt-in SP-DMA call-wall input/output probe

The missing 182 short SP-DMA-sums services and actual in/out busy
occupancy still block certification. To collect bounded physical
information without changing default ROM behavior, the lane adds
rsp_dma_bound.py and two active plus two null-clock flags:
--g3-rsp-dma-input, --g3-rsp-dma-input-null,
--g3-rsp-dma-output, --g3-rsp-dma-output-null.
They relocate only the clock begin/end reads from the previously
physical-validated 16-byte command-record probe to the existing
initial DMAIn (K 128 B/V 256 B) or final normal DMAOut
(K 512 B/V 256 B) RSP library calls. The output telemetry DMA
comes *after* the measured bracket; the single 16-byte KW0 dead
DMEM scratch record and CPU mailboxes are unchanged. No RSP
DMA_BUSY/IDLE transition is recorded, nor are asynchronous bank
fetches or short GEMV SP-DMA sums; these are inclusive **call-wall**
bounds and not exclusive physical bus service prices.

All four opt-in ROMs built; all four full trained host T75 replays
were **128/128 exact**. Linked Key/Value RSP overlays:
input active and null = **2,568 B IMEM text / 3,376 B DMEM**;
output active and null = **2,544 B IMEM text / 3,376 B DMEM**.
All fit under 4,096-B hardware limits. The default-off wrapper
and direct canonical builder generated **byte-identical ROMs at the
same output root/source revision**. RSP_DMA_BOUND_LOCK.json pins
the five ROM SHA-256 values, T75 hashes, exact ELF sections,
all build identities, and the explicit NOT PHYSICALLY TESTED gate.

The bounded two-phase physical capture procedure is in the **active**
lever8-evidence/RUNBOOK.md. It includes the guarded
run_sustained_physical.py sc64_session lease, exactly
--hold-timeout 3600 and --wait-timeout 3600, verified SD bank,
32 RSP in/out sparse records per arm, physical 128/128 T75,
255 guards, SP/PI error=0, and high-water <=7,597,480 B.
The new codesign.tick_e2e.ingest_rsp_dma_bound parser rejects lost
or ambiguous-clock samples, wrong phase/geometry/scope and failed
physical parity. It refuses to assign device-exclusive service.
The next rung for real SP DMA issue/last-BUSY/first-IDLE bounds
and GEMV sum shapes is RSP_SP_DMA_NEXT_STAMP.md.

### Host verification commands (no console)

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    P=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3
    E=/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json
    R=/Volumes/NVM/Tensor64-Private/working/b-7bk-rspcmd-20261112-194235/RSP_COMMAND_CANDIDATES.json
    $P -m codesign.tick_e2e.tick --spec codesign/tick_e2e/g3_reference_arch.json --certify --cpu-evidence "$E" --rsp-command-evidence "$R" --out codesign/tick_e2e/lever8-rsp-certify-v1
    $P -m codesign.tick_e2e.reprice_console_variants --cpu-evidence "$E" --rsp-command-evidence "$R" --ring3 codesign/tick_e2e/lever8-rsp-ring3-expert3.jsonl --ring4 codesign/tick_e2e/lever8-rsp-ring4-expert2.jsonl --out codesign/tick_e2e/LEVER8_RSP_VARIANT_REPRICING.json
    $P -m unittest -q codesign.tick_e2e.test_physical_rsp_command_pricing codesign.tick_e2e.test_ingest_rsp_dma_bound codesign.tick_e2e.test_physical_cpu_pricing codesign.tick_e2e.test_rsp_command_stamp codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.test_merge_tick_evidence codesign.tick_e2e.test_heldout_preregister codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 codesign/binding_chain_750/lever8-evidence/test_rsp_dma_bound.py -q
    python3 codesign/binding_chain_750/lever8-evidence/test_rsp_command_stamp.py -q
    python3 codesign/binding_chain_750/lever8-evidence/test_lever8.py -q
    cmp codesign/binding_chain_750/lever8-evidence/rom-rsp-dma-off-v1/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever8-evidence/rom-rsp-dma-off-v1-wrapper-archive/g5l2/x5v6_g5l2.z64

The focused suite passed **32 Tick tests and 8 lever8 probe tests,
40 total**. Builds and 4x 128/128 host replays were run on
Mac Pro; no SC64 or physical console action was performed by this seat.

Next single step: authorized hardware seat captures the
input/output/null SP-DMA call-bound arms under --hold-timeout 3600
and returns physically guarded, zero-loss sample and clock receipts.
A subsequent real DMA_BUSY bound for the outstanding small-sums
geometry remains necessary for exclusive-service certification.

---

# Previous handoff preserved below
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
