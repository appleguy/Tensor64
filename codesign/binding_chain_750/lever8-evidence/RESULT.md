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

## v2 class-selected capture fix and evidence

The first physical B1 (read only:
  /Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-capture-20261112/B1)
proved the old 704-main/192-IRQ journal insufficient. The main writer
lost 1,714 events, IRQ lost 33, while stamp_calls=2,207. One first timed
token produced 1,548 hot poll BEGIN/END marks and hundreds of cache
marks. This is not a missing parser feature: the raw evidence was
truncated and the previous fail-closed ingester was correct to reject it.

- build_optin.py now supports --g3-evidence-classes=route (default when
  --g3-tick-evidence is present), or exactly one/two named CPU classes
  from poll,isr,submit,sync,flush,softmax,reduce,wait,q6,cache. Invalid,
  duplicate, over-wide, or off-path class flags are rejected.
- Stage/header gating is compile-time for detailed tracing only. Route
  mode keeps physical software-observed publish/eligible/issue/programmed/
  done/retirement/refusal, excluding duplicate event 2,65,90, hot CPU
  spans, unrelated stage and SD events. CPU-class modes exclude route
  detail and sample selected poll/cache 1:128, ISR 1:8, other CPU
  1:16. All ten service call/tick aggregates continue to count every
  event across 128 timed T75 tokens. The detailed journal remains the
  original 704+192 x 8 B = 7,168 B, two positions 126/127 only. No
  streaming USB or memory-buffer growth was introduced.
- Six staged ROMs compiled successfully with the normal guarded physical
  T75 builder. ROM_LOCK_V2.json pins all six full SHA-256s, 128/128
  T75 host hashes, per-mode mask, .text/.data/.bss section costs and
  previous B1 physical high-water. The 6 mask union is 1023, exactly
  all 10 CPU classes. Each host T75 emits 128 rows and byte-compares
  with the full-logit CPU oracle SHA b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd.
- The default-off wrapper rebuilt after the flag change and was
  independently compared with the canonical builder at the same
  output root and same source revision, byte-identical. New control
  ROM SHA: 7cd3762d2b1ad8132376c8c279327a6b24978782b444d71768bf8d878c4614aa.
  An older control binary had a different source commit embedded; it
  was NOT used as a same-revision identity comparison.
- codesign/tick_e2e/ingest_tick_evidence.py now checks schema2
  detail_mode and detail_class_mask, suppresses false cross-mode
  interpretation, still rejects nonzero lost_main/lost_irq, and outputs
  a validated COPY of physical result.json with top-level
  rdram_highwater_bytes, rdram_strict_limit_bytes and
  rdram_headroom_bytes. It leaves raw hardware runner result.json
  untouched. Merge tool merge_tick_evidence.py requires a physical
  route capture and disjoint nonempty CPU masks spanning all 10
  classes; each input must pass 128/128 CRC, 255/255 guards and
  strict RDRAM high-water. Merge never invents RSP/SP-DMA prices.

## Numbers, uncertainty and safety gates

Prior B1 ABBA, in ms/token: A1=783.785, B1=787.540,
B2=787.527, A2=783.761. Mean A=783.773, mean B=787.5335,
measured v1 probe overhead **+3.7605 ms/token (+0.4798%)**;
A drift -0.024 and B repeat drift -0.013 ms/token.
T75 CRCs 128/128 and memory guards 255/255 passed.
Physical B1 high-water 7,588,832 bytes versus strict cap
7,597,480, leaving 8,648 bytes. This is a real v1 physical
measurement, NOT a v2 high-water or overhead forecast.

v2 linked .text/.data/.bss minus same-revision off control
adds at most 9,312 bytes (route arm), and only 16 to 48
additional linked bytes relative to the v1 probe. The
RDRAM journal is still **7,168 bytes** and unchanged.
The old control's CPU-observed PI-active window was
716.36/783.77452 ms/token = 91.399%; it is not a physical
v2 utilization measurement. V2 physical B/A overhead,
RSP utilization, SP-DMA utilization, exclusive PI occupancy,
and zero-loss gate are **not measured** in this coding lane.
Software SP status points and RSP waits do not price those services.
The hardware seat must measure a new actual high-water and
zero-loss META, even though all host and link safety checks pass.

## Reproduce on the Mac Pro, no console or SC64

    cd /Volumes/NVM/AI_Coding_Projects/Tensor64
    L=codesign/binding_chain_750/lever8-evidence
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    python3 "$L/test_lever8.py" -q
    python3 -m unittest -q codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.test_merge_tick_evidence codesign.tick_e2e.probe_attn_chunk.test_probe
    cmp "$L/rom-off-wrapper-v2-current/g5l2/x5v6_g5l2.z64" "$L/rom-off-wrapper/g5l2/x5v6_g5l2.z64"
    for mode in route cpu-poll-isr cpu-submit-sync cpu-flush-softmax cpu-reduce-wait cpu-q6-cache; do
      test "$(wc -l < "$L/host-$mode-v2-t75.txt" | tr -d ' ')" = 128 || exit 1
      cmp "$L/host-$mode-v2-t75.txt" "$P/expected-t75.txt" || exit 1
      shasum -a 256 "$L/rom-$mode-v2/g5l2/x5v6_g5l2.z64"
    done
    python3 -m py_compile "$L/build_optin.py" "$L/stage_evidence.py" codesign/tick_e2e/ingest_tick_evidence.py codesign/tick_e2e/merge_tick_evidence.py

Build flags, the protected six-capture hardware sequence, exact
zero-loss acceptance, derived result.json, and the six-file
merger are in the **active v2 section at the top of RUNBOOK.md**.
Do not use its historical v1 procedure or the old rom-on image.

Next: the authorized hardware seat runs **route-v2** first,
requires lost_main=0, lost_irq=0, T75 128/128 and guards 255/255
plus high-water <=7,597,480, then runs the five class captures,
merges their receipts and supplies remaining exclusive device
clocks to Tick. No console use belongs to this lane.

---

# Historical v1 handoff follows (retained, superseded by v2)

## Delivery and source scope

Source commit ffb8a8cc contains only the new lever8-evidence lane and
codesign/tick_e2e ingestion/model-correction paths. No lever3, lever6, lever7,
production builder, SC64 console or WRX80 files were changed.

- build_optin.py adds opt-in --g3-tick-evidence; without that flag it
  runs the canonical builder directly. It intercepts only immutable source
  templates in-memory, validates anchors, and requires an output directory
  inside this lane. Generated main.c is patched **after** G3 stage code
  generation to start timing at the precise first sustained T75 token.
- stage_evidence.py and tick_evidence.h add default-off CPU service
  brackets for 10 classes: ring poll, PI interrupt dispatch, RSP enqueue,
  syncpoint issue, flush, ordered softmax/quant, ordered value reduce,
  inclusive RSP sync wait, expert q6-to-float, and CPU cache operations.
  Sampled start/end pairs are event IDs 96..115. SP_STATUS/SP_DMA_BUSY/FULL
  are **sampled** under codes 118/119, not physical DMA edges. Route
  publication, eligibility, register-programming and PI issue/retirement
  use explicit 90..93 plus existing ring evidence.
- CPU aggregate counters cover exactly 128 timed positions 127..254.
  Detail-only two-token windows are positions 126..127, retained until
  a post-run USB dump. Main and IRQ buffers are statically bounded at
  704+192 events (7,168 bytes). Poll/IRQ event pairs are sampled 1:4,
  other CPU spans 1:16; every invocation contributes to aggregate ticks.
- codesign/tick_e2e/ingest_tick_evidence.py emits
  TICK_PRICE_INPUTS.json and TICK_CAPTURE_INTERVALS.csv. It checks ten
  classes, lost-event counts, monotonic modular CP0 clocks, paired events,
  hardware runner result.json 128/128 IDs and CRCs, 255 guards and strict
  7,597,480-byte RDRAM cap. It never assigns exclusive RSP/SP-DMA/PI
  utilization from inclusive CPU brackets or register snapshots.
- codesign/tick_e2e/vsum_counterfactual.py plus
  VSUM_MODEL_CORRECTION.json preserve the frozen preregistration, mark
  unpriced RSP/SP-DMA/PI overlap as UNKNOWN rather than zero, and require
  an independent device-service delta before issuing another signed price.
  VSum merges 320 ValueDot commands/token to 160 but retains 2,560
  compute body chunks and changes output DMA geometry, RSP scratch and
  queue scheduling. The code makes a timing/model mismatch plausible, but
  does not establish a unique physical cause without more evidence.

## Reproducible verification (Mac Pro only; no console)

Run these from /Volumes/NVM/AI_Coding_Projects/Tensor64:

    python3 -m unittest -v codesign.tick_e2e.test_ingest_tick_evidence codesign.tick_e2e.probe_attn_chunk.test_probe
    python3 codesign/tick_e2e/vsum_counterfactual.py
    python3 -m py_compile codesign/binding_chain_750/lever8-evidence/build_optin.py codesign/binding_chain_750/lever8-evidence/stage_evidence.py codesign/tick_e2e/ingest_tick_evidence.py

    L=codesign/binding_chain_750/lever8-evidence
    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    cmp "$L/rom-off-wrapper-original/g5l2/x5v6_g5l2.z64" "$L/rom-off-wrapper/g5l2/x5v6_g5l2.z64"
    cmp "$L/host-on-t75.txt" "$P/expected-t75.txt"
    shasum -a 256 "$L/rom-on/g5l2/x5v6_g5l2.z64" "$L/rom-off-wrapper/g5l2/x5v6_g5l2.z64" "$L/host-on-t75.txt"

Build reproducer, with a **fresh absolute** output root and current source:

    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L="$PWD/codesign/binding_chain_750/lever8-evidence"
    python3 "$L/build_optin.py" --g3-tick-evidence \
      --trained-export "$P/exp-e1" --trained-checkpoint "$P/final-e1.pt" \
      --g3-architecture "$P/architecture.json" --ctx 256 \
      --g3-sustained --g3-physical --g3-t75 \
      --g3-sd-extents "$P/bank_extents.json" --prompts "$P/chat_prompt.json" \
      --allow-dirty --text-pad 4096 --moe-gap 4:1786048 \
      --output-root "$L/rom-on-reverify-$(date +%Y%m%d%H%M%S)"

Host T75 replay against the committed diagnostic ROM, with no console:

    P=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
    L="$PWD/codesign/binding_chain_750/lever8-evidence"
    cd "$L/rom-on/g5l2"
    T64_G3_ASSETS="$PWD/build/obj/fsroot" \
      ./build/host_engram_replay_f704_g5r2 \
      oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin \
      engram_norms.bin "$P/exp-e1/sol11_bank.bin" oracle/moe_experts.bin \
      > "$L/host-on-t75.txt"
    cmp "$L/host-on-t75.txt" "$P/expected-t75.txt"

Detailed hardware commands and physical capture gates are in
codesign/binding_chain_750/lever8-evidence/RUNBOOK.md; do not run them in
this coding lane.

## Reproducible numbers and limitations

The final **on ROM** SHA-256 is
df131dbdc214822be0e5037cfc352c0fb0d27c79ddc350ba6cb315f0a8055abf.
The **off ROM** SHA-256 is
afb941eb3106fb4acc67116f3fddd0e65b2c5b0a42378f8207df27f352ad8f8b.
Default-off wrapper versus canonical builder at the **same output-root**
passed a byte-for-byte cmp. The final on-image host replay produced 128/128
tokens identical to the SFT-A CPU oracle, SHA-256
b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd.
Six new focused tests plus ten existing sparse-attention-probe tests passed.

Linked sections of the G3 ELF, on minus off: .text +864 bytes, .data
+24 bytes, .bss +8,376 bytes, total +9,264 bytes. Of that, the journal is
704*8+192*8=7,168 bytes. Compared with a **different prior physical ROM**
high-water 7,584,320 bytes, a simple linked-footprint projection gives
7,593,584 bytes under the 7,597,480-byte strict ceiling, leaving 3,896
bytes. This is not a physical proof: relocations, stack, allocator peaks
and trace layout still require the guarded console high-water measurement.
An earlier 8-KiB text-pad variant was rejected by the I-cache alias check;
the final 4-KiB layout passes the checker and links.

Prior uninstrumented G3 console baseline (supplied by tensor64-lead) was
783.779 ms/token. Independently, lever6 measured a CPU-observed PI-active
window of 716.36 ms/token, 91.399% of its 783.774520-ms/token control;
the stream non-transfer intervals were primarily ring-ownership gated
(68.2 of 76.5 ms). These are **prior** measurements, not new probe
utilizations or proof of bus-exclusive PI activity. The current Tick
conditional graph estimated 801.698 ms against 783.779 ms console
(+17.919 ms), but its 2,472 unpriced service events and nine omissions
prevent certification. Physical VSum was +1.881 ms slower while Tick's
preregistered conditional model predicted -0.789952 ms (sign miss
+2.670952 ms). The revised model leaves the missing exclusive RSP/SP DMA
resource and PI overlap deltas unpriced rather than fitting a residual.

**No new physical milliseconds or RSP/SP-DMA utilization were measured.**
The instrumentation adds CPU CP0 reads, sampled register reads and bounded
journal writes; its runtime perturbation is intentionally uncalibrated until
the hardware seat's matched A1-B1-B2-A2 physical comparison. A physical
RSP command start/end and exclusive SP DMA in/out probe remains to be
implemented or supplied by independently gated device instrumentation.
Tick cannot certify on CPU wait or SP register snapshots alone.

**Single next step:** authorized hardware seat runs the protected two-window
trace with full 128-token guarded T75 and interleaved same-bank off controls,
then attaches exclusive RSP/SP DMA timings to the ingested candidates for
the next Tick certification attempt.
