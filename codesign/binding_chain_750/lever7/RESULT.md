Incomplete: Built the safe-to-test opt-in 4-shared/2-expert ring; physical PI continuity and ≤750 ms/token are NOT demonstrated, so default stays unchanged.
Changed: Added staged-only `--g3-split-ring-4x2`, disjoint DMA/reader leases, exhaustive bank-byte tests, guarded N64 ROM, host replay, pricing, and console ABBA RUNBOOK in lever7/.
Verify: `python3 -m unittest -v codesign.binding_chain_750.lever7.test_lever7` (4 PASS); `clang -O2 -std=c11 -Wall -Wextra -Werror -I codesign/binding_chain_750/lever7/build-on2/g5l2/source/benchmarks/n64/e2e_decoder_v1 codesign/binding_chain_750/lever7/test_split_ring.c -o codesign/binding_chain_750/lever7/test_split_ring && codesign/binding_chain_750/lever7/test_split_ring` (PASS); host `cmp` T75 128/128 exact; off-ROM `cmp` exact.
Measured: Physical A=783.774520 ms/token, PI window=716.360000 ms (91.399%); two-token probe ring wait=68.231146/76.480042 ms; 4×2 ring +387,968 B, conditional high-water=7,967,552 B; Tick 3×3=774.560 vs 4×2=777.353 ms/token (+2.794, 22,062 unpriced events/token).
Next: Authorized console seat runs two interleaved 128-token A/B/B/A pairs (A `af9184ea`, B `ae29e73e`) with 128/128 logits CRC, 255/255 guards, PI/expert-slot gaps and RDRAM checks; reject B unless paired physical wall ≤750 ms/token and faster than A.

## Causal ownership: the 68.231146-ms sampled refusal

Read-only sources: `lever6/RESULT.md`, `lever6/PI_TIMELINE.json`, `lever6/probe_cause.py`, `/Volumes/NVM/AI_Agent_Runtime/tmp/lever6-cause/{CAUSE_SUMMARY.json,CAUSE_INTERVALS.csv}`, `benchmarks/n64/heldout_x5_v6/{x5v6_ring_sched.h,x5v6_chain.h,x5v6_main.c}`, G3 builder and staged core. No console, SC64, WRX80 or model servers touched.

The two late cause-probe tokens report **39 gaps / 76.480042 ms** total. The cause classifier observed `ring_slot_occupied` at the issue decision in **two intervals totaling 68.231146 ms**, with a matching later ring-retirement event. Other primary tags: SD hold 7.427179 ms, shared→expert issue handoff 0.322219 ms and unresolved scheduler/compute 0.499498 ms. The sample does not continuously observe hardware PI, and cannot assign an exclusive physical PI-off time to the full interval.

| Probe interval | Wait requested by PI | Ring owner holding it | Consumer/fence |
|---|---|---|---|
| **22.863509 ms**, expert DMA load1262→shared DMA load1263, token126 | Logical k1263 uses **shared slot 0** (k mod 3) | **load1260**, group0 / layer0 of token126 | Its **last loop's shared FFN-down/RSP reader** has not retired. Event81 releases shared front and PI immediately issues load1263; load1260's expert rear remains protected until full retirement |
| **45.367637 ms**, expert DMA load1272→shared DMA load1273, token127 | Logical k1273 uses **shared slot 1** | **load1270**, group0 / layer0 of token127 | Last visit's **attention** keeps the shared consumer path busy before output and FFN-down. Context length lengthens attention, hence the dominant 2→3 interval grows ~45→57 ms; event81 releases it and PI issues load1273 |

These exact intervals are from the two-token instrumented capture, NOT additive to the 783.774520-ms uninstrumented physical baseline. In particular PI window 716.36 ms/token was measured separately. The physical 128-token run is **128/128 trained T75 exact** with **7,579,584 B** previous high-water. This lane did not repeat physical timing.

## Design and implemented opt-in

Existing firmware *already* has 3 shared/front and 3 rear/expert regions; ISR chaining issues the next PI DMA on safe opportunity, and the G3 `shared_retire` callback marks the shared bank free after the **last shared W_D GEMV**, before the routed-expert FFN-down completes. That is the last proven shared RSP reader. Retiring the entire shared bank at attention end would overwrite the still-live W_G/W_U/W_D matrices, violating DMA/RSP ownership; a finer per-matrix RSP consumption fence is required before further safe release. Merely adding a poll is not a 45-ms fix. On G3 the next layer expert DMA is already dispatched immediately after its shared phase by `w7_chain_advance`, provided the expert rear is safe and route known, so there is no free eager-expert shortcut.

The implemented **opt-in `--g3-split-ring-4x2`** changes only staged C in the isolated output root. It creates **four 883,328-B shared fronts** indexed by `load k%4`, and **two 495,360-B routed-expert rears** indexed by `load k%2`. Split DMA destinations are 64-byte aligned; the expert segment in `map_stream_layer` points at its dedicated rear, while the existing named weight records preserve offsets and arithmetic. Ring shared `shared_finished[k%4]` releases a front after W_D; the expert `finished[k%2]` retains a rear until the complete last pass. `ring_slot_free` now tests **only rear ownership** when issuing its expert PI phase. Ring `next_load` remains FIFO, ISR remains unique PI writer, no numerical operations or cartridge bytes change. This **reindexes loads to a shared slot not held by the previous k−3 owner**, allowing PI to address the fourth front on a possible open window. It does NOT reorder physical bank data or permit simultaneous weight PI DMAs.

**Crucial risk:** under a two-rear topology the expert phase for load k+2 may now wait for k's rear (e.g. expert load2 waits for load0). That can simply move the old 2→3 shared stall into a 1→2 expert stall and leave the cartridge idle. Tick's negative model result is consistent with that risk. **This ROM is a measurement vehicle, not a verified fix, and not evidence of a continuous PI stream.**

Rejected/not-built alternatives and constraints:

- **4 complete slots (4 shared + 4 rear):** +1,378,688 B, exceeds measured hard headroom 777,644 B by **601,044 B**. Unsafe without reclaiming additional proven live RDRAM.
- **4 shared + 3 rear:** +883,328 B, exceeds that same headroom by **105,684 B**. More promising expert capacity than 4×2, but also cannot pass present hard guard; no build or runtime claim.
- **More eager full shared release/reordering cartridge experts before their routing is known:** unsafe. Full shared matrix contents are read by RSP after attention, and dynamic elected experts occupy distinct cartridge offsets; moving PI address or overwriting a live bank before the fence is a race. A route-aware record duplicating experts or scatter/gather bank redesign needs new manifest and cache-line proof. No unconditional 128/128 exact result exists for such a redesign.
- **Finer per-matrix front retirement / next layer expert during attention:** architectural follow-on after recording last SP DMA and RSP consumer for Q/K/V/O, W_G/W_U/W_D, and routed expert separately. A split-front or paired expert prefetch with safe scatter buffer must fit physical memory, preserve CPU cache invalidation, and avoid introducing phase3 stalls. Not mislabeled as implemented.
- **Direct RSP PI writes:** SP DMA cannot substitute for the CPU's PI-register writer or allow two simultaneous cartridge PI DMAs.

## Exact memory and guard budget (bytes)

| Item | Bytes |
|---|---:|
| Old ring, 3 × (883,328 shared + 495,360 expert) | 4,136,064 |
| New ring, 4 × shared + 2 × expert | 4,524,032 |
| Additional contiguous heap allocation | **387,968** |
| Measured baseline physical RDRAM high-water | 7,579,584 |
| Projected B high-water if *only* ring delta changes | **7,967,552** |
| Active hard RDRAM policy limit | 8,357,228 |
| Conditional remaining hard margin | 389,676 |
| Stricter policy limit, which this candidate exceeds | 7,597,480 (over by 370,072) |

Host estimate is not physical guard certification. All 5 trained group images × 2 layers × 10 expert choices reconstructed the canonical contiguous `shared+expert` records byte for byte from separated ring regions in a host test (100 checks), and C lease tests demonstrate front recycling while the expert rear is still fenced. The C test exercises the actual generated header; it does not emulate a real SP/PI bus.

## Pricing: hardware evidence, incomplete Tick, and conditional model

The matched previous baseline is **783.774520 ms/token**, PI occupied window **716.360000 ms/token**, outside-window 67.414520 ms/token, **91.3987%** PI-window fraction. Conditional target if that window is constant: ≤33.64 ms outside PI, requiring ≥33.774520 ms net wall saving. The **late two-token** probe's 68.231146/76.480042 ratio transfers to an *illustrative*, **not observed**, baseline ring exposure of **60.143403 ms/token**. This assumes the instrumented last-two-token cause mix represents the uninstrumented 128-token average; that is unproven.

`price_scenarios.py` writes `PRICING.json`. With **0** added exposed overhead, 50% removal of that hypothetical ring exposure yields **753.703 ms/token**; 60% removal plus 1 ms overhead yields **748.688 ms/token**, 32.328 ms outside PI (95.682% occupied ratio); 75% removal plus 3 ms overhead yields **741.667 ms/token**. A net ≥56.157% recovery would be needed for 750 without overhead. These are assumption-driven arithmetic scenarios, **not physical predictions for B**: B can introduce new rear stalls and PI contention. They do not constitute a trustworthy win.

The two-token **priced-only** Tick comparison using `codesign.tick_e2e.analyze_ring_prefetch` is:

| Diagnostic model | Cadence ms/token | Modeled PI utilization | Completeness |
|---|---:|---:|---|
| Original 3 shared/3 rear, previous `lever6/tick-ring3.jsonl` | **774.559509** | **90.294%** | No |
| 4 shared/2 rear, `lever7/tick-r4e2-complete.jsonl` | **777.353408** | **90.134%** | No |
| Delta | **+2.793899 (slower)** | −0.161 points | Uncertified |

Each scenario has **22,062 unpriced events/token** including 7,680 `rsp_attention_chunk`, 6,721 `sp_input_dma_activation`, and 3,908 `sp_output_dma`. The event graph only models partial two-token ring ownership and substitutes zero placeholders for those operations; it does not price actual PI phase3 hold, RSP last-use retirement, cache coherency or SC64 behavior. Prior VSum Tick sign disagreed with hardware, so neither its apparent regression nor hypothetical savings are console measurements. **No measured new ms/token or physical PI utilization exists yet.**

## Build identity, exactness and reproducibility

Everything written or committed by this lane resides in `codesign/binding_chain_750/lever7/`; source `scripts/build_g3_stream_decoder_v1.py`, all canonical runtime headers, other levers and `codesign/tick_e2e/` remain unchanged. Staging applies only when passed `--g3-split-ring-4x2` together with `--g3-sustained --g3-physical --g3-t75`, and fails closed if the pinned main/ring code drifts. No-flag wrapper invokes unmodified builder.

- Guarded B ROM build **PASS**, path `build-on2/g5l2/x5v6_g5l2.z64`, SHA-256 `ae29e73e9a4ace3da2b2d5f850bbad229f3304cd6b847e51c8e587a58d50bc2a`; never flashed.
- Host replay output **128/128** token IDs and full-logit CRCs exact vs trained T75 reference; `host-on2-t75.txt` SHA-256 `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`.
- Four Python host tests PASS; host C ring-lease test PASS; source cannot be accidentally patched twice.
- Default OFF wrapper vs direct builder with the exact same output root: `cmp` exit 0, both ROM SHA-256 `af9184ea57d72e9d13096be1d678830651bf2d5b12d78c462b4f5e7ca74ce412`.
- Tick 4×2 model ran to completion; original 3×3 model reused from lever6. All source/JSON/Tick receipts tracked in the lever7 lane; large build products remain local and ignored.

Exact verification commands and the physical console acceptance/rejection gate are recorded in `RUNBOOK.md`. Re-running host CPU replay from the repo root:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.lever7.test_lever7
clang -O2 -std=c11 -Wall -Wextra -Werror -I codesign/binding_chain_750/lever7/build-on2/g5l2/source/benchmarks/n64/e2e_decoder_v1 codesign/binding_chain_750/lever7/test_split_ring.c -o codesign/binding_chain_750/lever7/test_split_ring
codesign/binding_chain_750/lever7/test_split_ring
(cd codesign/binding_chain_750/lever7/build-on2/g5l2 && T64_G3_ASSETS="$PWD/build/obj/fsroot" ./build/host_engram_replay_f704_g5r2 oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin oracle/moe_experts.bin > ../../host-on2-t75.txt)
cmp codesign/binding_chain_750/lever7/host-on2-t75.txt /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
cmp codesign/binding_chain_750/lever7/build-off-wrapper-archive/g5l2/x5v6_g5l2.z64 codesign/binding_chain_750/lever7/build-off/g5l2/x5v6_g5l2.z64
python3 codesign/binding_chain_750/lever7/price_scenarios.py
```

**Single next step:** hardware owner runs the constrained ABBA of A and B on the unchanged trained SD bank and reports 128 CRCs, guards, actual high-water and PI/main/expert wait timing, paired wall mean and long-context tail. This is required before asserting any cut in PI idle or making B the default.
