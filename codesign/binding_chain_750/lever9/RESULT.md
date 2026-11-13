Incomplete: Built and committed a default-off earlier-release schedule; elimination of PI idle and <=750 ms/token are not demonstrated.
Changed: QKV3/tail4/expert3, final-Q prefix release and three-phase PI; code 1084ee7c; all deliverables in /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9/.
Verify: 18 focused tests, 32x60 sanitizer-checked scheduler loads, 100 real weight mappings, 128/128 T75 exact off/on; default-off ROM byte-identical.
Measured: Ring refusals 65.268 ms/two sampled tokens; conditional Tick 794.692->775.731 ms/token (-18.960), modeled weight PI 89.116%->91.294%; extra 685,552 B, projected high-water 8,265,136 B, hard margin 92,092 B.
Next: Authorized console seat runs pinned sc64-run --mode abba --lever lever9 per RUNBOOK.md; this lane did not touch the console, SC64 or WRX80.

## Outcome and scope

The earlier release is implemented, compiled and committed behind `--g3-ring-release`, default OFF. It removes the next shared load's dependency on the previous slot's final shared FFN-down by giving that late-use tail an independent fourth bank. The QKV prefix still waits for its actual last projection, so neither zero residual ring wait nor the 750-ms target is established. Arithmetic order, all weight bytes, trained routes, expert capacity and canonical sources remain unchanged. Everything this lane wrote in the Tensor64 repository is under `lever9/`; the only external coordination was Beads b-7bk.18 and the Tensor64 lead inbox. Nothing was pushed.

The five summary lines are the closing chat reply. Code commit: `1084ee7c`. This RESULT, pricing, ownership analysis and runnable ABBA entry point are committed in the subsequent path-limited documentation/pricing commit.

## Ownership and why lever7 regressed

`OWNERSHIP.md` records the exact capture ticks and source anchors. In the lossless v2 capture, load1263 waits on shared slot0 owned by load1260, and load1273 waits on slot1 owned by load1270. Both owners are group0/layer0 on their final recurrent pass. Final shared W_D is the old whole-front release fence. The sampled gaps are 21.169557 and 44.098240 ms, totaling 65.267797 across TWO late tokens. The route-only journal lacks consumer-stage stamps, so it cannot identify the exact arithmetic instruction executing at each refusal or establish the 128-token average exposure. Eligibility-to-issue is at most 0.026496 ms in this capture.

Lever7 retained four shared banks by reducing expert banks to two. Expert(k+2) then needs k's still-live rear; pending phase3 prevents the FIFO chain from issuing subsequent shared loads. Its pi_window_ticks begins before shared DMA and ends after expert completion, so it includes that ownership wait. The observed +172.784923-ms window increase is not an equivalent increase in physical bus occupation. The source explains the mechanism, while the +120.622823-ms wall regression still lacks a variant-specific causal decomposition.

## Implemented storage and release schedule

| Region | Bank bytes | Banks | Last-use fence |
| --- | ---: | ---: | --- |
| Q/K/V matrices |198,144|3|Final-loop synchronous Q GEMV returns; K/V were read only in loop0|
| W_O, shared FFN and CPU norm/step bytes |685,184|4|Final shared W_D returns|
| Routed expert matrices |495,360|3|Full final pass retires|

`ring_may_issue` requires both the next QKV prefix and next tail to be free before starting. The PI chain then executes **prefix -> tail -> expert**, preserving its single pending logical load. Deferred tail starts have their own state and cannot masquerade as completion or skip the expert phase. Expert ownership still uses three generations. CPU invalidation follows the real tail address; matrix pointers use allocation-relative offsets. Norms and step embeddings were already copied into model arrays at mapping time.

The schedule transfers the same 13,786,880 weight bytes per token. It adds 10 tail descriptors/IRQs and 10 final-Q release callbacks per token: 30 weight PI phases instead of 20. The guest's successful sustained completion enforces the new transfer count, unchanged bytes, max_in_flight=1 and in_flight=0. Its post-timing G3_RING_RELEASE_ACCOUNT record lets the runner verify that accounting, including prefill.

## Memory and build identity

| Quantity | Bytes |
| --- | ---: |
| Original ring |4,136,064|
| New ring |4,821,248|
| Extra ring |685,184|
| Measured change in linked static extent, same-source off/on ELF |368|
| Total additional allocation plus linked extent |685,552|
| Historical measured control high-water |7,579,584|
| Projected candidate high-water |8,265,136|
| Hard limit |8,357,228|
| Projected hard margin |92,092|

The lead explicitly allowed the opt-in to exceed the strict 7,597,480-B tier, keeping the hard cap unchanged and requesting ms saved per additional RDRAM kB. The projection is not a physical high-water measurement. BUILD_LOCK.json includes both ELF section inventories and the exact projection; actual hardware guards remain decisive.

Control A ROM: `ad66a3d8ffbd080df2868b089ad96a9ffba35db405d7262235517bac4fed572a`.
Candidate B ROM: `f551ba4d59b3ec8c19241f5e643ac1f68825b18010172aef8fced54e43ee90de`.
Both host T75 outputs: `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`.

The off wrapper and direct canonical build used the SAME output root at the same source revision, with the direct result archived first. They are byte-identical. Different output roots or a changed embedded source revision can change the ROM hash. No hardware parity or speed claim is inferred from the host replay.

## Tick price and trust

`PRICING.json` contains six-token ownership replay, covering the common three/four-slot rotation. All scenarios use the same catalog and lever8 CPU overlay; there is no fitted wall-time residual.

| Topology | Conditional cadence, ms/token | Modeled steady weight PI utilization |
| --- | ---: | ---: |
| Baseline 3 shared/3 expert |794.691861|89.115940%|
| Selected prefix3/tail4/expert3 |775.731499|91.294104%|
| Failed lever7 shared4/expert2 |843.864171|83.923118%|

The selected conditional saving is 18.960363 ms/token, or 0.028320844 ms/token per additional KiB including linked overhead. This is not measured savings. Candidate modeled PI transfer service is 708.197120 ms/token; inclusive logical-load residence is 711.589547 ms/token. Their 3.392427-ms difference is modeled CPU dispatch arbitration, not tail ownership wait or a measured ISR cost. The model retains 64.141952 ms/token of between-load FIFO gaps.

**Tick is trusted here for explicit ownership constraints, not for the physical timing claim.** Its Graph validator checks acquire/read/release and generation nonoverlap. Regression tests reject a later W_O reader placed in a released prefix and a missing wrap fence. That structural representation is backed by the actual staged C mapper and scheduler tests. Timing remains uncertified: the direct catalog-plus-CPU sensitivity has 21,762 zero-placeholder service events/token, including new descriptors and callbacks, plus missing RSP/SP-DMA/cache/IRQ/RDRAM interactions. This count is distinct from the 2,152 residual in the separate certification report after additional conditional assumptions.

The same replay still predicts lever7 +49.172309 ms versus +120.622823 physically observed: **71.450514 ms underprediction**. The held-out timing check therefore fails. No honest <=750-ms promise follows from this model, and subtracting the conditional saving from the physical control is not a hardware prediction.

A bounded follow-up evaluated whole shared4/expert3 before spending the remaining RAM on separated Q/KV banks. It returned 797.485760 ms/token, 21.754261 ms slower than the selected model. ALTERNATIVE_LIMIT.json labels this a diagnostic alternative, not a mathematical bound; greedy arbitration and omitted services can reverse it. It did not justify another build. The verified lower-memory candidate remains selected.

## Exact local verification commands

Run from the repository root. These commands do not contact hardware.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
L="$PWD/codesign/binding_chain_750/lever9"
TICK_PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3
"$TICK_PY" -m unittest -v codesign.binding_chain_750.lever9.test_stage codesign.binding_chain_750.lever9.test_pricing codesign.binding_chain_750.lever9.test_run_abba
clang -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -I "$L/build-on/g5l2/source/benchmarks/n64/e2e_decoder_v1" "$L/test_schedule.c" -o "$L/test_schedule"
"$L/test_schedule"
python3 "$L/verify_build.py"
PYTHONDONTWRITEBYTECODE=1 python3 "$L/run_abba_physical.py" --output-root "$L/abba-preflight-$(date +%Y%m%d-%H%M%S)"
"$TICK_PY" "$L/price_schedule.py" --tokens 6 --out "$L/PRICING.json"
"$TICK_PY" "$L/price_schedule.py" --tokens 6 --alternative-limit-out "$L/ALTERNATIVE_LIMIT.json"
```

The 18 focused Python tests pass: 3 source/mapping, 6 pricing/accounting and 9 ABBA validation checks. The mapping test compiles the actual before/after C mapper and compares all 100 trained group/layer/expert records. The C state-machine test passes 32 independent schedules of 60 loads with AddressSanitizer and UndefinedBehaviorSanitizer; it checks all three phases exactly once, late/redundant IRQs, refused starts, SD holds, route boundaries, retained readers and generation reuse. The ABBA tests use explicitly synthetic records; they do not fabricate physical receipts.

To repeat the 128-token numerical replay for either arm:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
L="$PWD/codesign/binding_chain_750/lever9"
for arm in off on; do
  (cd "$L/build-$arm/g5l2" && T64_G3_ASSETS="$PWD/build/obj/fsroot" ./build/host_engram_replay_f704_g5r2 oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin oracle/moe_experts.bin > "$L/host-$arm-t75.txt" 2> "$L/host-$arm.err")
  cmp "$L/host-$arm-t75.txt" /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
done
cmp "$L/off-reference.z64" "$L/build-off/g5l2/x5v6_g5l2.z64"
```

Exact candidate build command used (the existing output must be preserved; choose a fresh lever9 output path for reproduction):

```sh
python3 codesign/binding_chain_750/lever9/build_optin.py   --trained-export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1   --trained-checkpoint /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/final-e1.pt   --g3-architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json   --ctx 256 --g3-sustained --g3-physical --g3-t75   --g3-sd-extents /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/bank_extents.json   --prompts /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/chat_prompt.json   --allow-dirty --text-pad 4096 --moe-gap 4:1786048 --g3-ring-release   --output-root "$PWD/codesign/binding_chain_750/lever9/build-on"
```

Build and host logs are local ignored artifacts, while source, immutable pins, compact validation and pricing are tracked. The earlier experimental pre-accounting build is archived and is not pinned for hardware.

## Single next step

The authorized console seat executes the exact pinned **sc64-run --mode abba** command in RUNBOOK.md, then reports 128/128 physical CRCs, 255/255 guards, actual high-water, wall/last 32-token latency, and measured ms saved per extra RDRAM kB. The runner records both nominal extra allocation and observed high-water efficiency. Default remains OFF. This lane has not operated the console, SC64, WRX80 or a model server.

Recorded UTC: 2026-11-13T05:03:38Z
