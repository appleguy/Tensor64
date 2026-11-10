# Sustained speed diagnosis (synthetic/untrained, physical)

Baseline: five v13 sessions, each 128/128 IDs and logit CRCs equal to the CPU replay; mean 1070.155 ms/committed token, SD 6.729 ms; sampled RDRAM 7,697,896 B, **100,416 B above strict**. Sampler (~145 ms) is extra. See README for runs and limitations. Profile ROM `bec08bb95abe257e4cd449b78abbffe5abbb64fd2f4f78d11d4d370a1dc4b189`, separate SC64 session `g3_sustained_profile_ctx256_run_v3`, reverified full bank SHA/extents and matched all 128 IDs/CRCs. Its mean 1070.537 ms agrees with baseline; instrumentation adds code/BSS and timer calls, so it is diagnostic, not a new baseline. Each logical layer below aggregates its two recurrent visits; layer 10 is token-global. Values are ms/token.

| layer | QKV GEMV | output GEMV | shared FFN GEMV | expert GEMV | attention key | softmax/weight | attention value | activation | all stage wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|5.52|4.45|17.93|16.29|4.21|12.71|3.63|7.42|85.54|
|1|5.47|4.45|18.03|16.33|4.19|12.70|3.64|7.42|85.72|
|2|5.56|4.46|17.95|16.35|4.24|12.70|3.65|7.43|85.72|
|3|5.53|4.47|17.94|16.34|4.24|12.66|3.65|7.43|85.76|
|4|5.53|4.46|17.98|16.35|4.23|12.58|3.65|7.44|85.67|
|5|5.49|4.46|18.04|16.34|4.21|12.68|3.65|7.44|85.84|
|6|5.56|4.46|17.94|16.34|4.24|12.67|3.67|7.44|85.70|
|7|5.54|4.47|17.94|16.34|4.24|12.69|3.65|7.43|85.80|
|8|5.53|4.46|17.98|16.34|4.23|12.64|3.65|7.44|85.73|
|9|5.49|4.47|18.04|16.34|4.21|12.71|3.65|7.45|85.89|
|global 10|0|0|0|0|0|0|0|0|137.79|

GEMV operation wall and stage wall overlap: do not add columns. Total stages: embed 95.332, norm 34.756, quant 38.399, GEMV 444.453, epilogue 29.381, RoPE 8.627, KV store 3.007, attention quant 13.770, key 42.244, softmax/weight 126.750, value 36.491, attention finish 3.463, activation 74.333, rank-head stage 44.152. Global streamed-input stage is 92.799 ms, **not** a 272-byte DMA bandwidth measurement: it quiesces the weight chain and services deferred SD before row DMA; its stage counter subtracts observed SD but can include waiting for in-flight weight DMA. Rank-head GEMVs take 23.274 ms (17.805 ms CPU waiting on RSP); remaining head work is CPU. Real Engram outside overlapping stage time 6.591 ms, including its fused projection GEMV 4.335 ms (3.962 ms CPU waiting on RSP); fusion epilogue is CPU. SD job 6.722 ms. GEMV calls for QKV/out/shared/expert are respectively 55.213/44.607/179.771/163.365 ms; corresponding CPU RSP queue waits are 50.217/40.474/167.012/152.086 ms. Attention key/value RSP waits 27.110/27.892 ms. These are observed **CPU wait durations**, not independently measured RSP busy cycles; queueing and PI contention may be included. PI chain moved 1,761,963,264 bytes / 128 = 13,765,338 bytes/token; PI chain window 840.483 ms/token and explicit PI wait 37.220 ms/token overlap CPU and RSP and cannot be added to stages. Profile remainder outside model-stage/Engram/SD is ~59.9 ms; no independent exclusive CPU-vs-RSP-vs-PI counter exists. CPU-heavy stage walls (not exclusive CPU measurements) include softmax/weight 126.750 and activation 74.333. Exact physical attribution of PI stalls versus useful RSP compute requires further instrumentation.

The requested 478 ms L110 capture is **unclean**, with incoherent text and mostly 0/128 host positional match; its report has no per-stage timing or per-token bytes. Do not treat it as a verified decode. A *different*, earlier short-context physical L110 control has an accepted strict verifier, 433.408 ms overall, and one 432.262 ms prompt reports embed .523, norm 21.392, quant 19.826, GEMV 268.942, epilogue 17.045, RoPE 4.654, KV store 2.922, attention quant/key/softmax/value/finish 7.996/13.283/10.547/10.782/2.074, activation 32.651, head 14.607, Engram 8.072 ms. It is not a stage breakdown of the unclean 478 run or matched sustained ctx256 geometry; QKV/out/FFN and PI bytes are not split in that receipt. The present G3 profiler identifies 13.77 MB/token of weight-stream PI traffic; available 100 KB negative strict headroom cannot accommodate a useful resident subset without first freeing memory. Exact L110 streamed-byte comparison is unavailable.

The two large actionable regions are (1) overlapping weight PI/FFN GEMV and (2) CPU softmax/attention work. The local low-risk experiment for (1) is the existing tested SC64 fast PI timing; exactness must still be verified on this build, and it uses no extra resident weights. The candidate for (2) is an audited, bit-exact CPU softmax/weight loop optimization; moving/reordering float operations is not automatically CRC-equivalent. Pinned x5v6 microcode has **no** `T64_RSP_OPP1/2/5` branches, and this build did not enable `--rsp-opt all`: merely passing those flags to these pinned sources does nothing. Current live kernels have opp1/opp2 conditional code but no opp5; adopting them requires source and bit-exactness audit, not just a flag.

Tick explicitly refuses timing for this exact real-Engram+MoE combination (ANALYTIC-ONLY); do not invent a same-geometry prediction or a softmax/opp saving. Closest available stand-in Engram with matching group/loop/MoE dimensions gives SIM-TICK control 956.385 and fast PI 911.128 ms/token, an indicative 45.257 ms saving, **not** a prediction for actual G3 real Engram/16K head. Its PI windows 933.29 vs 712.98 ms, RSP 472.43 vs 472.43, CPU 390.17 ms, and PI fences 100.96 vs 48.87 ms overlap; stand-in geometry and simulator calibration do not validate this physical decoder. No supported Tick knob estimates the bit-exact softmax change. Raw Tick outputs: `/Volumes/NVM/AI_Agent_Runtime/tmp/g3_speed_tick_standin_{ctrl,fast}_v1`; exact-real refusal `_ctrl_v2`/`_fast_v2`.

## Fast-PI follow-up (one physical session)

Runtime commit 263dfc19 switches to (5,4,15,0) for each generated step, checks held timing and restores normal timing before AUX polling; **both switches and their PI-idle waits are included** in elapsed time. ROM SHA `3615df0b8f808b2a0d4953a80c35525fd4d0c270b90ac2e2e26432be669e83f3`; session `g3_sustained_fast_ctx256_run_v1` reverified full file SHA/13 extents, read only its `/tensor64/` file, and parked. All 128 synthetic/untrained IDs and logit CRCs match the CPU oracle. Mean 1025.787 ms/token, min 983.879, max 1065.522, population sigma 22.320 (one run); 44.368 ms below the five-session control mean, not a five-run causal estimate. SD 6.716 ms, stage+Engram 980.424 ms, other 38.647 ms. Sampled RDRAM 7,698,088 B, **100,608 B over strict**, 192 B higher than baseline; sampled highwater is not fit proof. This remains above the ~850 ms decoder target and ~1.17 s/token including the estimated sampler. Full data `g3_sustained_fast_ctx256_run_v1/summary.json` and `result.json` under the private runtime-binding directory.

## Lean sampled PI-chain / queue-wait intervals (one physical run)

Synthetic lean T75 profile, ROM `da8fe7f4`, full bank SHA/extents reverified, parked, 128/128 IDs and CRCs match independent CPU replay. Mean 1035.674 ms/token including sampler and profiler overhead; not a controlled speed comparison to the 1031.59 ms unprofiled control. Raw receipt: `/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/t75_frozen_lean_busy_run_v3/telemetry.txt`.

The mutually exclusive buckets (ms/token): PI **weight-chain observed interval** inactive/non-RSP-queue-wait 173.518, inactive/queue-wait 149.908, active/non-queue-wait 375.877, active/queue-wait 336.376. Thus observed chain interval 712.253 and CPU queue wait 486.284 overlap by 336.376; total measured interval 1035.679. Completion is timestamped at interrupt or first idle poll, so delayed service extends intervals; this is not an exact PI bus utilization counter and excludes other PI traffic. Non-queue-wait includes other CPU stalls and waits. RSP execution, SP DMA, their overlap, and genuinely idle time are **not measured**; queue wait is not RSP busy. The next useful instrumentation needs RSP-side execution/DMA markers, not a reinterpretation of these buckets.

### Attention tail-clear experiment

The opt-in `--g3-attn-tail-clear` replaces the 256-position branch-per-element weight-code loop with the same per-valid-position FP32 calculation and clamp followed by a zero-fill of the unused tail. CPU replay exactly matched the preceding profile's full 128-token replay. A separate physical synthetic lean T75 session reverified the full bank SHA/extents, matched 128/128 IDs and logit CRCs, and parked: ROM `badee924`, mean **1033.712 ms/token**, versus **1035.674 ms/token** for the instrumented control above, one session each. The 1.962 ms difference is not a replicated speedup and both builds include profiler overhead. Receipt: `/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/t75_frozen_lean_tail_run_v2/telemetry.txt`. The observed chain/queue-wait buckets were 171.985 / 149.463 / 375.422 / 336.847 ms/token, in the same order and with the same limits as above. This small loop change does not establish the <=950 ms/token target.

### CPU/RSP overlap experiments

Single physical synthetic lean T75 sessions, all with the full bank SHA/extents reverified, 128/128 IDs and logit CRCs matching CPU replay, and console parked. They include profiling overhead; each difference is a single-run comparison, not a replicated estimate. Chain/queue-wait buckets are in the order inactive/nonwait, inactive/wait, active/nonwait, active/wait, and have the limitations above.

| Variant | ms/token | chain/queue buckets, ms/token | Receipt under runtime_binding |
|---|---:|---|---|
| tail-clear control | 1033.712 | 171.985 / 149.463 / 375.422 / 336.847 | `t75_frozen_lean_tail_run_v2` |
| per-head attention pipeline | 998.115 | 154.100 / 131.484 / 403.572 / 308.964 | `t75_attention_pipeline_run_v1` |
| independent expert projection overlap | 998.672 | 156.467 / 129.808 / 393.404 / 319.000 | `t75_ffn_overlap_run_v1` |

The FFN experiment overlaps shared SwiGLU with independent whole expert gate/up projections, not the requested gate/up chunking. It retains separate output buffers and checks that later requantized expert input is identical before using them. Both changes are opt-in and tested separately against the control; these figures cannot be added. The new paths bypass some legacy stage hooks, so their old per-stage timing breakdowns are not comparable. Timing excludes neither profiler costs nor sampler; source weights and prompts are synthetic, not a trained checkpoint.

With both opt-in changes enabled, one further session (`t75_both_overlap_run_v1`, ROM `103d66cc`) again reverified the bank and matched all 128 IDs/CRCs before parking: **965.115 ms/token**, versus 998.115 for attention alone (33.000 ms difference in single runs). The chain/queue bins were **143.915 / 108.482 / 419.460 / 293.262 ms/token**. Its sampled RDRAM highwater was 7,596,664 B, just 816 B below the 7,597,480-B strict threshold, not a fit proof. The standard I-cache alias gate passed, but an additional `g3_ffn_expert_cached:t64_swiglu` check reported overlap; this can affect timing. True gate/up chunking and completed-tile epilogues are not implemented or measured. The RSP lane's independent scheduled-kernel commit has not been combined with this ROM.

### Replicated overlap control

The same combined overlap ROM was run twice more, `t75_both_overlap_run_v4` and `_v5`: all three runs reverified the bank, matched 128/128 IDs and logit CRCs, and parked. Run means are 965.114643, 965.105424 and 965.114468 ms/token; mean 965.111511, range 965.105424–965.114643, population SD 0.004305 ms/token. This is synthetic, single-device repeatability, not an independent workload or deployment fit proof.

On top of the combined overlap, enabling both scheduled attention and scheduled shared GEMV/rank-head kernels (`t75_pass20_bothsched_run_v1`, ROM `cc6a7c38`) gave 957.164140 ms/token in one physical synthetic session, 128/128 IDs and CRCs exact, full bank SHA/extents reverified, parked. Bins: 140.878 / 103.313 / 421.958 / 291.020 ms/token. Sampled RDRAM highwater 7,596,600 B (880 B below strict; not a fit proof). This remains above 950 ms; the scheduled variants remain opt-in.

The both-scheduled ROM was repeated twice (`t75_pass20_bothsched_run_v4` and `_v5`), again bank-verified, 128/128 exact and parked. Three run means: 957.164140, 957.149712, 957.158417; mean **957.157423 ms/token**, range 957.149712–957.164140, population SD 0.005932. This is a 7.954 ms difference from the replicated overlap control's 965.111511, on the same synthetic workload/device, not generalization to trained weights. Completed-tile epilogue was not implemented: the current GEMV command exposes command completion, not a safe per-tile completion fence, and the group-major packed weights use the full matrix row stride. Splitting commands by rows without repacking or a stride-aware RSP interface is not valid. No new default was selected because the conditional <=950 ms target was not met.

### Pass 21 scratch reuse and tile-fence attempt

Expert raw gate/up DMA outputs now reuse cache-line-aligned `kdots` attention scratch after attention completes and before the next layer starts; a compile-time size guard and cache writeback/invalidate precede DMA. The standalone 5,120-byte raw-output array is gone. Scheduled combined synthetic ROM `76fd5dcb` (`t75_pass21_reuse_run_v1`) matched 128/128 IDs/CRCs after full bank SHA/extents verification and parked; one run measured 956.744 ms/token and sampled 7,591,480 B, 6,000 B below strict. The preceding build's map `__bss_end=0x8015d0a8`, this build `0x8015bca8`: exactly 5,120 bytes removed. This is **not** a static peak/fit proof: linked-library and allocator/stack peak bounds are not yet fully audited, and sampling is insufficient.

The opt-in completed-tile experiment was built but failed before the first prefill token completed, so there is no CRC mismatch point or valid timing. `t75_pass21_tile_run_v2` reverified the bank, then `tile_init_timeout,rows=512` at `pos=0`; diagnostic repeat `_v3` reported `sp_status=00003003,sp_pc=00000018` at the same point; both consoles parked. The RSP was at its wait-for-input break; the queued initial syncpoint did not complete. At that point the build option was fail-closed; see the pass 22 correction below. It was rebased on the CPU row-split lane's landed work and rejects combining the two experiments. The lean default was not changed without the requested static fit proof and default-build confirmation.


### Pass 22 completed-tile fence

The initialization timeout was caused by a queue framing error: libdragon embeds arg0 in the command word, so `rspq_write(scaled_overlay, 2, 0)` enqueues **one** word. The old 8-byte descriptor consumed the subsequent syncpoint as its second word. The corrected 4-byte descriptor makes the syncpoint execute. The RSP publishes its DMEM tile count only after the corresponding output DMA is idle; the CPU invalidates and converts each completed 32-row tile in original per-output order. No new RDRAM buffer; incompatible with the CPU row-split experiment.

Synthetic ROM `8f3a0086dacb` (`t75_pass22_fence_fix_run_v1` and `_v2`) independently reverified the full bank SHA/extents each session, matched **128/128 IDs and full-logit CRCs** against CPU, and parked. Measured instrumented mean latency **939.439391 / 939.436920 ms/token**, mean 939.438155; one prior same-workload scratch-reuse no-fence run was 956.744 ms/token, a 17.306 ms difference (not an interleaved replicated control). PI-chain/CPU-wait bins for run 1: 136.906916 / 89.535798 / 431.554731 / 281.450218 ms/token; run 2: 136.913475 / 89.527050 / 431.554066 / 281.450602. Both sampled 7,592,120 B RDRAM. The sampled value is **not** a static allocator/stack peak proof. The fence is opt-in `--g3-tile-epilogue`; lean defaults remain unchanged pending the strict proof and default-build confirmation. These results use one synthetic/untrained trace, not trained weights.

### Pass 23 input-row PI priority

Opt-in `--g3-input-priority` keeps new weight issues held at SD token start until the input-row read owns and releases PI. A cache hit releases the hold if no SD job remains; otherwise the existing SD deadline service owns it. A cache miss first drains any already-in-flight transfer, runs deferred SD while the chain is stopped, reads the row, and only then releases the weight chain. This does not cancel a transfer already in flight, and does not enable the unproven default.

With the completed-tile fence and both scheduled kernels, synthetic ROM `ac4a405e7d5d` (`t75_pass23_input_priority_run_v1` / `_v2`) reverified the full bank SHA/extents in each session, matched 128/128 IDs and full-logit CRCs against CPU, and parked. Mean instrumented latency **877.089244 / 877.090235 ms/token** (mean 877.089739), versus 939.438155 for the preceding two fenced control runs; the 62.348 ms difference compares different binaries, not an interleaved matched A/B or a trained workload. Busy bins: 95.898789 / 67.756945 / 410.094323 / 303.347403 ms/token, then 95.897606 / 67.755070 / 410.096601 / 303.349206. Both sampled 7,592,120 B against strict 7,597,480 B, a 5,360-byte sampled margin, **not** a static fit proof.

`audit_rdram_peak.py` checks ELF/map consistency, allocated sections, `-fstack-usage` records, direct disassembly call edges, indirect callers and candidate allocation sites, and binds any sampled value to the physical run's ELF SHA. For this ROM the linked prefix to `__bss_end=0x8015bf28` is 1,425,192 B; 285 direct call targets lack stack records and 39 functions contain indirect calls. The tool deliberately returns OPEN (exit 2): third-party/assembly and interrupt stack bounds/indirect targets, and allocator/library-internal sizes, alignment, fragmentation and simultaneous lifetimes remain unbounded. It does **not** establish a worst-case RDRAM or stack peak. Default and its physical confirmations remain conditional on closing those bounds.

### Paired-row GEMV (synthetic physical, 2026-11-10)

The centered paired layout measured 514 Ares body cycles/tile vs 803; production
RSP text is 3,808 bytes. Two guarded physical sessions on the scheduled-attention,
FFN-overlap configuration measured **858.905786** and **858.906127 ms/token**
vs the prior 957.157423 mean, with 128/128 IDs and logit CRCs matching the CPU
in each. The full synthetic SD bank hash and extent were verified each session;
both sessions parked the console. These builds used text pad 38,912 vs 34,816
in the baseline and predate the later tile-fence change, so the difference is
not isolated to the RSP kernel and is not a trained-checkpoint result. Sampled
RDRAM high-water was 7,583,224 B. Paired GEMV and the new tile-fence mode are
not yet combined; tile-fence builds retain the legacy layout.

Default-mode confirmation after rebasing through `742bb2f6`: **858.902759 ms/token**,
128/128 IDs and CRCs exact, bank reverified and console parked; same sampled
7,583,224 B high-water, not a strict worst-case RDRAM proof.

### Paired tile fence and shared-FFN epilogue (2026-11-10)

The existing 4-byte FenceInit and per-chunk DMA-idle counter work with the
paired Batch overlay; linked RSP text is 3,840 B. In the synthetic sustained
128-token configuration with input priority, attention pipeline and expert
FFN overlap, paired+tile fence measured **788.753556 / 788.765495 ms/token**.
All IDs and logit CRCs matched CPU, each bank was reverified, and each session
parked. The 128-token high-water sample was 7,587,896 B; this is not a static
allocator/stack fit proof. Both the streamed core (Q/K/V/O, shared and expert
gate/up/down), rank-128 head factors, and fused Engram projection use paired
Batch. The FP32 router is not an INT4 GEMV; explicit legacy and CPU-split/dense
overlap compatibility modes still use the old layout. ScaledGemv_Run remains
legacy and is not used by this G3 runtime; only Batch is paired.

A separate instrumented synthetic run of that configuration (different text
pad, trace allocation and counters; 128/128 exact, parked) measured 791.557
ms/token. Ranked **observed synchronous call buckets**, not pure RSP command
walls, are below; their waits overlap other work and cannot be added to obtain
RSP occupancy or a definitive all-kernel ranking.

| Measured bucket | CPU call wall ms/token | observed RSP queue wait ms/token |
|---|---:|---:|
| shared gate/up (the two synchronous calls) | 90.254 | 80.681 |
| rank-128 head factors | 18.906 | 13.409 |
| Engram projection | 3.328 | 2.924 |
| key vs value, tiled Q/K/V/O/down and queued expert gate/up | not separately measured | not separately measured |

The existing profiler assigns pipelined attention and tiled/overlapped work to
an undifferentiated stage, and tile-counter spins are not charged as queue waits;
it cannot recover individual command walls or separate key/value waits. Its
129.423 ms/token unclassified syncpoint/queue waits overlap the table. CPU
queue wait with observed chain PI idle was 25.145 ms/token; chain PI busy and
CPU waiting was 244.494. These bins cover chain DMA only, not all PI traffic.

The opt-in `--g3-ffn-tile` applies the fenced epilogue to shared gate/up in the
expert-overlap path. Two synthetic runs on the same text pad as the control
measured **783.899262 / 783.893065 ms/token**, 128/128 IDs and CRCs exact,
verified bank, parked; roughly 4.86 ms/token below the paired-fence control.
This is an observed end-to-end difference, not an isolated RSP cycle count.
### Pass 24 guarded default

Physical non-debug sustained builds now select the lean tile-fence and PI-input-priority configuration by default (override: `--g3-legacy-runtime`). The libdragon heap boundary is reduced by 64 bytes and canaries are checked at the heap/stack-reserve boundaries after every consumed token; init or corruption fails closed. The runner requires 255 successful guard checks. The guard does not close the allocator, library/IRQ/indirect stack static bounds above.

Synthetic ROM `e0a23aa9787d` with `--text-pad 26624` (`t75_pass24_guard_compact_run_v1` / `_v2`): **898.697246 / 898.683744 ms/token**, both 128/128 IDs and logit CRCs exact, each full bank SHA/extents verified and console parked; guard 255/255 heap and stack OK in each. Sampled RDRAM 7,593,528 B (3,952 B below 7,597,480 strict), not a static proof. The larger former `--text-pad 34816` layout produced exact guarded 881.197799 / 881.192952 ms but sampled 7,601,720 B, 4,240 B above strict; it is not the fitting configuration. These are different binaries/layouts on synthetic untrained weights, not a controlled A/B.

### Pass 25: guard timing and opt-in region retirement

One synthetic `--g3-guard-profile` ROM (`e9f83d81`, pad 26624) measured 255 paired local windows in the same ROM: empty timer control 131 ticks versus the active guard 138,763 ticks. The net **0.01160 ms/check** at 46.875 MHz cannot directly account for a 21.6 ms/token gap. Checks execute after the recorded `elapsed` interval, although indirect cache/scheduling effects are not excluded. This is a local on/off timing comparison, **not** a full-run guard-on/off A/B; the profiler's own differently linked ROM measured 951.620 ms/token, illustrating the large link-layout sensitivity. Pass 23 and pass 24 both measured the same sustained workload, not single-token versus sustained; pad/layout and guard-code placement remain confounded, so the entire gap is not isolated.

`--g3-ring-regions` allows a new shared prefix DMA after the previous occupant's final shared down finishes, retaining its expert rear until whole-pass retirement; the logical transfer remains pending until the expert DMA and finalization complete. Host scheduler tests cover the held/deferred phase; the path stays opt-in. Synthetic ROM `09486ac6edd9`, pad 22528 (`t75_pass25_regions_run_v1` / `_v2`) measured **880.936663 / 880.928938 ms/token**, each 128/128 IDs/CRCs exact, guard 255/255 OK, full bank SHA/extents verified and console parked. Both sampled 7,585,368 B, 12,112 B below strict, not a static peak proof. The differing ROM layout means this is not an isolated speedup against the pad-26624 guarded control.

### Pass 26: combined guarded sustained default

Combined paired Batch GEMV, tile fence, expert overlap, tiled shared FFN, input priority and split ring under the token-end guard. Synthetic ROM `cc2933a04998`, text pad 22528 (`t75_pass26_combined_run_v2` / `_v3`), measured **817.796197 / 817.775789 ms/token**, each 128/128 IDs and logit CRCs exact against CPU, 255/255 guard checks OK, full bank SHA/extents reverified, and console parked. Both sampled **7,585,560 B**, 11,920 B below the 7,597,480 B strict limit; sampling is not a static peak proof. This is faster than the prior 898.7 ms guarded default but not an isolated comparison of each component, and uses synthetic untrained weights.

These components are now the guarded physical non-debug sustained default. A separately built default ROM `170d1f2a39db`, with no component flags and the same text pad, confirmed **817.759069 ms/token**, 128/128 exact, all guards OK, identical sampled RDRAM, bank verified and parked. Its ELF `.text` exactly matches the twice-tested explicit configuration; embedded build identifiers differ. `--g3-legacy-runtime` and the documented per-component opt-outs remain available; opt-outs may require a different text pad to pass the existing I-cache alias check.

### Pass 27: sampled resource diagnostic (not the requested edge trace)

`--g3-resource-sample` is an opt-in diagnostic, not the sustained default.
It marks execution of the custom paired GEMV Run/Batch/FenceInit and attention
Key/Value commands with RSP SIG0 and samples that signal, hardware PI busy and
SP DMA busy from a nominal 2 ms CPU timer interrupt. The fourth bit means CPU
is **not in an instrumented RSPQ wait**, not CPU busy: other spins, interrupts,
and uninstrumented waits count in it. It excludes RSPQ internal execution. The
RSP has no available cycle counter in this implementation; each observation is
timestamped with the CPU CP0 timer, not the actual transition time. Markers can
rise and fall between observations. Interrupt masking and catch-up callbacks can
bias sample counts; there is no established timing error bound.

Synthetic diagnostic ROM `4675ebad152e`, pad 22528, capture
`runtime_binding/t75_pass27_sample_run_v1`: 128/128 IDs and logit CRCs exact,
255/255 guards OK, full bank SHA/extents verified, parked; **786.654150 ms/token**.
This is a differently linked, timer-instrumented ROM, not a speedup comparison.
Sampled RDRAM high-water was 7,594,040 B (3,440 B below 7,597,480 strict),
not a static peak proof. Across 50,343 observations, the PI, marked-RSP and
SP-DMA bits were set in 90.77%, 47.97%, and 15.16%; CPU-not-instrumented-wait
was set in 67.51%. These are biased point-sample proportions, **not measured
resource busy fractions**. The first token's 404 timestamped observations are
in `resource_samples.perfetto.json` beside the receipt; the file contains point
events, not inferred continuous intervals. Its 403 sample gaps range from
1.664 microseconds to 4.714 ms; 20 are outside 1.5–2.5 ms.

The first token has 48 PI-idle observations; the largest stage/layer tags are
unclassified stage 15 at layers 10, 0 and 1 (26, 10 and 8 observations).
They cannot distinguish head, sampler, token-start and boundary time, nor rank
serial segments in ms/token. Per-command start/end and SP-DMA issue/completion
records, real CPU running/ISR/spin attribution, a full per-token resource
timeline, ranked idle spans, and two exact tests of an overlap change remain
outstanding. Do not feed these samples to Tick as lossless edge data.

### Pass 28: same-ROM minimal-timer ABBA

Image L `660aaef3a0a4d5a198c2517961c16a6b17bbbb4face2a6d6eac3a120019fcc43`,
text pad 22528, `--g3-edge-trace`; timer selected at boot by a checked SRAM
configuration, not a ROM rebuild. A 2 ms timer callback has no logging. Four
independent synthetic bank-verified, parked SC64 sessions, in ABBA order:

| Timer | ms/token | observed chain inactive ms/token | sampled RDRAM B |
|---|---:|---:|---:|
| OFF | 785.843447 | 71.612 | 7,592,952 |
| ON | 787.329389 | 73.030 | 7,592,984 |
| ON | 787.312675 | 73.010 | 7,592,984 |
| OFF | 785.843650 | 71.620 | 7,592,952 |

Each passed 128/128 IDs and full-logit CRCs, 255/255 guards, and the same
1,761,963,264 chain PI bytes and 5,100 transfers. Sampled high-water is
4,496 B or more below strict, not a stack/heap peak proof. ON was **1.477 ms
slower** on average, not >=20 ms faster, on this instrumented image; a
minimal timer alone here does not reproduce the prior apparent 31-ms change.
It does not establish the cause of the previous differently linked,
SIG0/sampling ROM: code placement and logging perturbations remain different.
Chain-inactive is not physical bus idle or eligible-but-unissued time.

| PI-idle segment rank | ms/token | cause |
|---|---:|---|
| Not recoverable | unknown | Main trace lost 6,074–6,080 records and IRQ trace lost 6–12 per run; readiness transitions are incomplete. |

The first token's partial CP0-observed instant events are in
`t75_pass28_v4_abba_1_off/edges.perfetto.json` beside its physical receipt.
No span or causal ranking should be inferred across a loss. The ring captures
existing x5t sites plus two-phase chain callbacks, not every RSPQ command or
true bus/RSP execution edge. Cache and no-issue event frequency swamped its
capacity; a lossless capture requires filtering/aggregation or reclaimed space.
The first physical attempt used synchronous `dma_read`, which maps addresses
into ROM space; boot control failed closed. The corrected image above uses
`dma_read_async` for SRAM, and all four reported runs use that same image.

### Pass 28c: layout bisect and filtered edge capture

The earlier 817.759 ms default and 786.654 ms sampler ROM differed in more
than a timer: the sampler adds the SIG0 markers, timer and sample logging,
code and BSS, and alters placement. Pass 28's edge ROM adds chain/CPU/IRQ
hooks, ring and aggregate storage and runtime timer control instead; it also
changed attention alignment from 4096 to 1024 to pass the alias check. The
builds use the same text padding (22528) and link order, but linked sizes and
symbol PCs differ. Those earlier measurements cannot isolate a cause.

In a matched no-edge, no-timer build pair, the only intended staged source
change is attention alignment 4096 -> 1024; build flags, link order and text
padding are the same. Each line below is two independent full-bank-verified,
parked physical runs of the same ROM, synthetic/untrained, each 128/128 token
IDs and full-logit CRCs exact, 255/255 guards, 5100 transfers and
1,761,963,264 chain PI bytes:

| Attention alignment / ROM SHA256 | ms/token runs | sampled high-water B |
|---|---|---:|
| 4096 `c940996eea82ff704fd32ec4343c0c14bb42d071cc5ec89d57c98a1c0e777592` | 813.798122, 813.792083 | 7,585,560 |
| 1024 `21e8b016b31b69f4f42f72f9a74e1d1b537a5ddcddead4749cc6f9f9b1257c47` | 777.097163, 777.102643 | 7,581,464 |

Mean improvement is 36.695 ms/token for **alignment and resulting linked
layout**, not an isolated measurement of I-cache misses. For example,
attention moved 0x80023000 -> 0x80022400, `t64_quantize_act` 0x80025000 ->
0x80024000 and `e_step` 0x800277e0 -> 0x800267e0. Both pass the existing
alias gate; changed cache behavior, code generation or PI scheduling are
plausible but not identified by a cache-miss counter or continuous eligibility
trace. ROM metadata and other addresses also change. Sampled high-water is
below 7,597,480 B strict but is not a static stack/allocator peak proof. The
1024 alignment is now the guarded physical non-debug sustained default;
`--g3-no-attn-align1024` restores the older alignment.

A separate same-ROM capture OFF/ON/ON/OFF test, timer OFF, used diagnostic
ROM `df38803c4815559c91321685eddd13fc04e85f2acb97cb8c34ada2432d6618b3`:
779.727883, 778.535000, 778.522303, 777.684243 ms/token respectively. All
passed the same exactness, guard and bank checks. This diagnostic differs
from the matched no-edge pair in ring/hooks/aggregates and runtime-control
code and is not a same-ROM comparison to them. Capture-on token 0 had 590 main
and 140 IRQ records, zero recorded loss in each capture-on run. Cache event
kinds were filtered and optimized RSPQ coverage remains incomplete, so zero
loss is only for enabled events, not full execution coverage. The first
capture is `t75_pass28c_edge_abba_2_on/edges.perfetto.json` under the private
runtime binding directory; it contains point observations, not bus spans.

Ranked **single token** closed software-observed chain completion to next
issue intervals (Count at 46.875 MHz); these are not per-token averages,
physical PI-idle measurements, or necessarily eligible intervals:

| Rank | ms | completion -> issue | first observed no-issue reason |
|---:|---:|---|---|
| 1 | 41.994389 | expert 1272 -> shared 1273 | shared slot blocked |
| 2 | 7.779691 | expert 1271 -> shared 1272 | SD hold (includes eight SD reads) |
| 3 | 0.039552 | 1277 -> 1278 | none recorded |
| 4 | 0.039040 | 1280 -> 1281 | none recorded |
| 5 | 0.038976 | 1278 -> 1279 (tied 1274 -> 1275) | none recorded |

The 20 closed gaps sum to 50.291072 ms; initial and terminal unclosed
intervals are excluded. Completion is CPU/ISR-observed, not a cartridge bus
edge, and a no-issue reason is only an observation at a decision point, not a
continuous blocked-state or eligibility proof. No recorded reason does not
mean eligible. Thus no eligible-but-unissued duration or definitive physical
bus-idle cause can be inferred here.

The rebuilt default ROM `3ceabcfba7370b635c4b6bb438931f76129ce6db16fb37bcef1cf98a8a25447c`
was separately bank-verified and run on console: 777.092261 ms/token,
128/128 IDs and full-logit CRCs exact, 255/255 guards OK, parked. Its linked
`.text` bytes are identical to the twice-tested 1024-alignment opt-in image;
ROM build identifiers differ. `rdram_ledger.py` ran against this ELF and
physical receipt; it does not supply a complete library/interrupt/stack
bound and therefore does not prove strict worst-case fit.
