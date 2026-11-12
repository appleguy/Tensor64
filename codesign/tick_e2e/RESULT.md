Incomplete: No truthful G3 certificate yet: 2,472 services unpriced and nine graph omissions remain.
Changed: Exhaustive evidence ledger, `--certify` audit, and preregistered lever3/lever6 ABBA checks; commits `edfe6499`, `578f72b6`.
Verified: 293 passed, 6 skipped across 299 collected tests; 81 passing subtests; zero-PI anchor unchanged.
Measured: 794.083 ms catalog / 801.698 ms conditional vs 783.779 ms console; conditional CPU 13.56%, RSP 49.30%, PI 88.34%; residual +17.919 ms with no defensible interval.
Next: Authorized console seat must capture exclusive service and route-to-PI evidence, then rerun certification.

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
