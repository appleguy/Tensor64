# Tensor64 × GLM Flash/Full — WRX80 and Mac Pro eval v1

**Status: GLM_EVAL_PROGRESS. Both useful Mac answers are complete and coordinator-reviewed. Flash optimization GPU/model qualification remains pending; WRX80 is a separate newly coordinated handoff.** WRX80 sections below are historical evidence. No completed matched T1–T5 suite or Full/Flash performance ratio is claimed.

## WRX80 4090 window results — 2026-10-18 (GLM-WRX80 Lead)

One RTX 4090 (cuda:0) plus CPU/RAM/NVMe on WRX80, colibri 5d02dd9 (sm_89), through llama-swap eval entries. Window: 2026-10-17 21:17 → 2026-10-18 08:47 PDT, plus a T64-granted Full slot 08:55–09:46 PDT. Request settings match Mac Full r1: max_tokens 12288, thinking, effort high, T 1.0 / top_p 0.95, client-side final-answer cap (3500 for 402c235, 3000 for P1/P2).

### Completed runs

| Model | Prompt (doc@commit) | Prompt / completion / final tok | TTFT s | Decode tok/s | Wall s | Peak WS | Stop | T64 grade |
|---|---|---|---|---|---|---|---|---|
| Flash | bounded 402c235 | 1209 / 5801 / 2043 | 556 | 1.55 | 4288 | 145 GB | stop | useful, on par with Mac Full r1 at ~3× lower wall |
| Flash | P1 bounded_prompts_v2@2c4374f | 858 / 7268 / 1563 | 532 | 1.57 | 5159 | 166 GB | stop | useful (superseded) |
| Flash | P2 bounded_prompts_v2@bca62a9 | 681 / 2396 / 1005 | 296 | 1.76 | 1659 | 141 GB | stop | useful |
| Flash | P1 bounded_prompts_v2@bca62a9 | 989 / 3644 / 1436 | 431 | 1.74 | 2530 | 141 GB | stop | useful (supersedes old P1) |
| Full | P2 bounded_prompts_v2@bca62a9 | 681 / 1724 / 1061 | 545 | 0.72 | 2952 | 176 GB | stop | useful, slightly below Flash P2 (scale error; MC guard adopted) - `2026-10-18_glm_full_wrx80_p2_grade_v1.md` |

Mac reference (Full r1, bounded 402c235): 1209 / 5768 / 2264 saved final, 12487 s, decode 0.47 tok/s. Answers: NVM `benchmarks/colibri-optimization-20261014/wrx80-owner/wrx-results-20261018/`. Grades: Tensor64 5df9fba `docs/research_notes/2026-10-18_glm_flash_wrx80_*_grade_v1.md`.

### Performance findings

- **Flash fits entirely in memory at the default settings.** It has 42 MoE layers × 288 experts = 12,096 experts: 10,954 in the RAM cache (155.1 GB) plus 1,142 in the 4090 hot tier. Disk reads were 19 s of a 4288 s run. Raising the RAM budget (expert 180 GB, ram 205 GB) changed nothing.
- **Flash is latency-bound, not compute- or I/O-bound.** During decode the engine kept ~3.3 CPU cores busy (OMP 10 allowed) and the GPU averaged ~11%. Time splits into CPU expert matmul (~52%) and "attention" (~34%). Only ~10% of the attention time is the GPU MLA kernel: Flash is hybrid (34 KDA linear-attention layers, 11 full MLA layers). The rest is roughly 1,000 small GPU matrix calls per token, each with Windows driver launch/sync latency, plus the KDA recurrence on CPU.
- **Flash A/B tests** (1209-token prefill + decode probe; same-config run-to-run spread ~7%):
  - KDA projections batched per prefill chunk (isolated build copy, `GLM53_KDA_BATCH=1`): prefill −4.6% versus the same rebuilt binary without it, greedy output byte-identical, decode unchanged.
  - `OMP_WAIT_POLICY=ACTIVE`: slower. `COLI_CUDA_GLM53_CHAIN=1`: slower (decode 1.58 vs 1.89). `GLM53_PREFILL_CHUNK=512`: slower, and greedy output changed.
  - Next lever is engine work: fuse or graph the per-token GPU calls, and a chunked KDA kernel.
- **Full is disk-read-sensitive.** The 23:21 qualification measured 0.204 tok/s decode while expert reads ran at only 0.84 GB/s; that cancelled the long run. On an idle disk, short tests gave 0.64–0.68 tok/s with reads at 4.2 GB/s, and the P2 run averaged 0.72 tok/s. `PIPE_WORKERS=16` and `DIRECT=1` made no difference. The RAM cache holds 102 experts per layer (162 GB) plus 1,122 pinned; the 4090 holds 1,006 hot experts (21.4 GB).

### Caveats

- Request seed is discarded by 5d02dd9; there are no native phase caps, so the final cap is enforced client-side as on the Mac.
- WRX Full has no indexer keys in its checkpoint, so it runs a dense fallback; Flash has 12 DSA layers.
- Prefill tok/s and decode tok/s come from client TTFT and token timing, not native counters.
- Full launches with `--gpu 0`: its planner ignores `CUDA_VISIBLE_DEVICES` and otherwise plans across both 4090s.
- Flash and Full did not run the same prompts except P2. Mac Full r1 and WRX Flash used 402c235, and the long WRX Full run was P2 only.

## Completed useful Mac runs and WRX80 handoff — 2026-10-18T02:12:53Z

Full completed naturally at2026-10-18T01:11:09Z, before the Mac reboot at01:17:42Z. Saved final: `strategic-review/full-bounded-r1/request/answer.md`; reasoning, raw events, result, native log and `completion-summary.json` remain alongside it. The answer uses2,264 saved final tokens, below3,500; all three question word caps passed a whitespace-count check (585/379/319 words).

| Descriptive completed-run metric | Flash R4 | Optimized Full bounded r1 |
| --- | ---: | ---: |
| Native input /completion tokens | 9,313 /43,352 | 1,209 /5,768 |
| Request wall hours | 11.39 | 3.47 |
| Native prefill tokens/s | 3.575 | 5.226 |
| Native decode tokens/s | 1.129 | 0.471 |
| Applied RAM ceiling /expert cache, decimal GB | 151 /128.4 | 135 /87.6 |
| Sampled peak RSS GiB | 131.22 | 95.18 |
| Coordinator usefulness review | Moderate | High |

These are different prompts, lengths, sampling, effort and completion budgets; the table does **not** establish a controlled model speed or quality ratio. Full native phases were231.361s prefill and12,255.291s decode, total12,486.652s; client wall12,486.794s. Its earlier32-token qualification rate0.868tok/s is not its sustained useful-run average. Swap decreased from1.987 to1.643decimalGB. Full’s checkpoint still lacks DSA indexers: the complete prompt-plus-generation reaches6,977 tokens, so a short1,209-token prompt does not establish sparse-reference equivalence throughout generation.

The Tensor64 coordinator reviewed both outputs in `2026-10-17_glm_flash_r4_review_triage_v1.md` and `2026-10-17_glm_full_bounded_r1_triage_v1.md`. Full’s bounded review was judged more useful, with streaming probes, Engram-sweep metrics and falsifiable KD targets accepted into existing work. This is a qualitative, changed-task review; N64 claims require the coordinator’s physical evidence checks. No model rerun is needed to review these answers.

After reboot, Full and Flash queue process handles are absent and native Mac admission is idle. Flash’s saved queue JSON is stale; its GPU output directory is absent. No Flash GPU qualification is claimed. The new native-budget-proof stage contains copied source and hashes only: its worker hit quota before implementation/build/tests. Preserve the stale queue and explicitly reconcile a fresh attempt before launching.

The owner requested a separate WRX80 GLM optimization agent. Current coordinator/serving-owner allocation: both4090s remain training-only; native Colibri GLM must use the existing llama-swap serving lane on3090/cuda:2 after a coordinated idle window. Windows build is `C:\src\colibri-overnight-optimized\c` at5d02dd9; native models under `E:\z-models\`. E: is now writable for model/build work with a50GB free floor; T: small logs, F:/second990EVO read-only pending inventory, Disk2/P5800X untouched for owner recovery. These are coordinator-verified handoff facts, not Root-run WRX benchmarks. Recheck live ownership and exact sizes/quantization before loading. The current Mac optimization goal remains Mac-only.

## Qualified native Full pair and useful review — 2026-10-17T21:51:43Z

The actual owner prompt was tested in two fresh native servers, **1,209 input /32 generated tokens**, high thinking with greedy qualification sampling. Server capacities stayed32,768 context /12,288 completion. Final and reasoning bytes matched exactly; the32-token trace is a qualification prefix, not a completed capability answer. Both variants used135 decimal GB ceilings, cache55, fixed0.5GB history pin, residency sets, PIPE/6, direct reads, chunk1536 and the same R6 binary; only the single-row decode flag differed.

| Actual-prompt qualification | Baseline flag0 | Optimized flag1 |
| --- | ---: | ---: |
| Native prefill seconds | 216.659 | 227.100 |
| Native prefill tokens/s | 5.580 | 5.324 |
| Native decode seconds,32 tokens | 214.939 | 36.850 |
| Native decode tokens/s | 0.149 | 0.868 |
| Native total seconds | 431.597 | 263.949 |
| Sampled peak process RSS GiB | 95.39 | 95.18 |

Decode was about**5.8× faster in this bounded pair**; no general Full/Flash ratio follows. Prefill was4.8% slower in this pair; its source/chunk path is unchanged by the decode flag, and no prefill gain is claimed. Swap did not grow; the post-context short return also matched all63 completion tokens, in78.177 seconds. The measured results and reviewed proof are under `full-upstream-v2-r6-single-row/owner1209-pair-r1/` and the real admission check completed successfully.

One fresh useful Full run is live in**Moshi fleet w9:p1X**, controller6688/native7004. Source `fb120792`, binary `764add62368d…`; all prior R5 holds remain. It sends the exact two-message bounded prompt@402c235, with **12,288 combined completion /high /saved final≤3,500 /24h /no compaction /partial retention**. Native32K/12K capacities and actual135GB/cache55/pin0.5/residency1 were verified before the request. Useful sampling istemperature1.0/top_p0.95; FlashR4 wasgreedytemperature0/xhigh with a different prompt and65,536 cap. Per-request fixed-seed control is not claimed for the current Full engine. Raw outputs are in `strategic-review/full-bounded-r1/request/`; no completed useful Full answer is claimed yet.

**Attention compatibility scope:** Full’s converted checkpoint has no indexer tensors in any of its141 safetensors headers, and the native engine reportsDSAoff. The loader disables DSA when required indexer keys are absent (`colibri.c:2693–2700`). Qualification above establishes parity with the current C engine, not original-model sparse-attention equivalence beyond its configured2,048-token threshold. The completed source audit confirms deliberate dense causal fallback: through2,048 keys the selected set is the same; beyond that it attends the full prefix, so reference-equivalent logits are not guaranteed. Quality/speed effects remain unmeasured. The local converter defaults to skipping indexers; its optional `--indexer` mode can emit them. The audit initially inferred that a `q` classification quantizes `indexer.k_norm.bias`, but full-path review found that `convert_shard` explicitly preserves every non-matrix tensor asF32 (`convert_fp8_to_int4.py:435–436`). A CPU-only synthetic FP8/BF16 safetensors test then confirmed the original emitsF32 bias without a `.qs` sidecar; original and candidate serialized tensors matched exactly in indexer and default modes. The classification-only patch is unnecessary and is not promoted. Full-checkpoint expected key/dtype verification remains needed before indexer restoration; original FP8 shard availability isUNKNOWN. No new engine path is indicated by the audit. The run is preserved and labeled with this fallback. No checkpoint or live dependency was changed. Evidence: `LUNA-FULL-DSA-COMPATIBILITY-20261017.md` in the R6 stage, with source locators and official upstream links.

| Memory / storage observation | Completed FlashR4 | Current Full configuration / qualification |
| --- | ---: | ---: |
| Safetensors files /bytes | 62 /194,727,335,256 | 141 /419,296,541,560 |
| Applied RAM ceiling, decimal GB | 151 | 135 |
| Expert LRU slots per layer /capacity decimal GB | 216 /128.4 | 55 /87.6 |
| Sampled peak RSS GiB | 131.22 | 95.18, optimized qualification |
| Completed native prefill /decode tokens/s | 3.575 /1.129 | Useful-run counters pending |

Both use native Colibri converted packed INT4/group64 experts withF32 scales; dense/auxiliary tensors may differ. The copied upstream config’sFP8 hint is not the converted expert format. File sizes exclude metadata and Full’s preserved3,578,325,316-byte `.coli_kv` cache. RSS and Metal shared-memory counters overlap and must not be added; sampled peaks are not lifetime peaks. The Flash native rates describe9,313 input /43,352 completion tokens, whereas Full’s useful task is different. Inventory and exact native counters are preserved in `strategic-review/model-file-size-inventory.json` and Flash’s `memory-manifest.json`/server log.

The existing Flash model-free qualifier now has a distinct owner-bounded completion gate; **seven CPU-only checks passed**. A cheaper agent built an isolated fixture reusing the frozen test helpers, adding borrowed-allocation swaps and selected-KV-NaN atomic failure cases. Original binaries/source were hash-preserved. The new fixture has not executed. Its GPU A/B queue is waiting in**w9:p1Y**, PID9143, and can run only after exact successful Full completion and native admission; partial/failed Full is withheld pending review. No second model or competing GPU work was launched. WRX80 remains excluded.

## Current owner-bounded Full qualification — 2026-10-17T21:24:28Z

This section supersedes the old strategic-request and 9K-tail next-run plans below; dated older sections remain historical. The next useful Full run uses only the System/User blocks of `2026-10-17_glm_full_bounded_prompt_v1.md` at **402c235**, with **1,209 rendered input tokens**, no source appendix. The owner accepts a changed-task comparison with completed Flash R4. Limits: **32,768 context, 12,288 combined completion, high effort, saved final ≤3,500 tokens, 24-hour wall, no compaction, preserve partial text**. The owner’s 24-hour override replaces the coordinator’s six-hour suggestion. This distinct bounded-task profile preserves the previous long-context defaults.

The isolated client passed seven model-free contract tests, including final clipping, wall expiry and partial retention. Native separate thinking/final counters are unsupported: the saved final-text limit is enforced by checkpoint tokenization in the client, while raw SSE is retained. Live native context/output verification remains mandatory. Profile SHA: `755522c292bf6167cb95589543447f86751aba160f53dd24515d57984fc61345`; evidence: `strategic-review/full-bounded-prepared-v1/` in the existing Mac benchmark root.

Recent current-host checks have not reproduced the earlier R6 short throughput. The 159.462-second per-response screen remains unchanged; timed-out outputs are partial, with no completed native decode rate. No useful Full run has been admitted.

| Short-check configuration | First content seconds | Sampled peak RSS GiB | Outcome |
| --- | ---: | ---: | --- |
| Residency off, automatic cache/pin | 29.652 | 119.66 | Response-time gate failed |
| Same, existing GPU keep-alive on | 81.501 | 122.42 | Gate failed; keep-alive rejected |
| Residency off, cache55, automatic pin | 29.427 | 121.64 | Gate failed; pin rose to29.5GB |
| Residency off, cache55, fixed0.5GB pin | 25.564 | 94.59 | Response-time gate failed |

Swap did not grow in those completed probes. Complete model-free backend tests passed with residency on/off in56.179/51.492 seconds; these do not qualify the model. Live stack evidence shows Metal command-completion waits and MoE pipeline yield, without proving a root cause for the current regression.

A source audit found a coupled memory policy: reducing LRU capacity permits more automatic history pinning, so a smaller cache can retain a similar footprint. The earlier successful R6 run pinned about**0.5GB**. The fixed-pin check held `PIN=auto`, `PIN_GB=0.5`, `AUTOPIN=0`, cache55 with raising disabled, residency off and keep-alive off. Native admission applied142 decimal GB; projected peak112.9GB; sampled peak RSS94.59GiB. It still failed the response-time gate and exited safely. Lowering the footprint alone was insufficient. The next sole short check restores residency sets with that fixed cache/pin policy, matching the earlier successful run’s cache/pin/residency choices while retaining the explicit bounded context/output profile. It is diagnostic, not promotion or a forecast that less memory is generally faster.

Next gate: two exact63-token short replies, then an actual1,209-input/32-native-completion CPU-versus-optimized comparison with identical settings, exact output parity, native phase timings and measured memory. The prepared qualifier cannot launch the useful run. Flash DSA GPU/model qualification follows Full; no Flash speedup is claimed. WRX80 remains excluded.

Evidence: `optimization-staging/full-upstream-v2-r6-single-row/current-host-diagnostics.json`, per-probe result/log/telemetry files and `LUNA-CACHE-PIN-COUPLING-20261017.md`. The coordinator resolved the archival-ref guard failure without losing its commits; Tensor64 main-only guard passed before this update.

## Owner performance-first correction and R6 — 2026-10-17T18:22:36Z

Owner directed that Full be optimized before another long run. Slow R5 was stopped after preserving partial reasoning/request/events/logs/hashes under `full-upstream-v2-r5/owner-stop-for-optimization-20261017T180122Z/`. Its controller/native engine and downstream Flash queue exited. Flash's completed final answer remains saved. R5 is interrupted work, not a completed Full capability result.

The missing admission check was throughput. Long Full is now explicitly held by `full-upstream-v2-r5/full-performance-qualification.json`. The existing controller bounds each exact short request to 159.462 seconds independently of SSE keepalives, rejects the actual 37-minute R5 replies, and requires matching representative prefill/native-decode evidence before any long launch. Twenty-one CPU admission tests pass. Screening thresholds are agent-selected, not numeric owner mandates.

Completed native profiles give stronger sustained evidence than the brief stack sample: R5 short decode measured 0.029 tokens/s, with attention 49–50%, expert matmul 42–43%, and exposed I/O wait about 3%. A residency-disabled diagnostic timed out during startup and cleaned up; it is not accepted. The raw shard I/O probe is not a model-speedup result or a controlled cold-cache measurement.

Source review found that one-slot API decode still passes ragged KV arrays, disabling fused Metal attention/layer paths through their safety guard. Current [upstream source](https://raw.githubusercontent.com/JustVugg/colibri/main/c/colibri.c) retains the same guard; [upstream #492](https://github.com/JustVugg/colibri/issues/492) also documents the need for correct non-ragged single-slot handling. Isolated opt-in R6 binds the validated row's actual KV state and position, uses the existing contiguous forward, and restores the prior state. Multi-row and quantized-KV paths retain ragged dispatch. No shader or speculation change was made.

Local source commit **fb1207921f25ba0316f8741d9f7917c0e9330b83**, parent `10f643bf`; native SHA **764add62368dc3bb14a5cf567642aeac65f57188b0b59eaed8e417b3f5aa803a**. `COLI_METAL_SINGLE_ROW_DECODE=1` is opt-in, default off. Actual C binding/position/restoration, multi-row/quant guards, toy logits and invalid-input tests pass normally and under ASan/UBSan; native Metal build passes. All 970 tracked C files match the local commit; the original dirty checkout/index is preserved. Metal backend source/object are byte-identical to the previously fixture-qualified backend.

Both bounded real-model short responses passed exact byte parity (63 native completion tokens, 309 bytes each) and the time screen:

| Same short fixture | R5 first | R6 first | R5 repeat | R6 repeat |
|---|---:|---:|---:|---:|
| Request wall seconds | 2222.290 | 108.848 | 2187.357 | 82.833 |
| Native decode seconds | 2161.562 | 75.096 | 2165.996 | 81.174 |
| Native decode tokens/s | 0.029 | 0.839 | 0.029 | 0.776 |
| Final bytes match reference | yes | yes | yes | yes |

This is an observed short-fixture improvement (~27–29x native decode), not a long-context forecast. Runs are from separate time windows; external cache/system state is not controlled. Both use 155 decimal GB RAM ceilings and 262,144 context / 65,536 server output capacity; the deliberate fixture request remains 64-token, low effort, no thinking. It cannot replace the saved long xhigh profile. Both trials completed in **Moshi fleet w9:pQ** (exit0), `full-upstream-v2-r6-single-row/short-flag1-r1/result.json`. Post-request reserve/swap checks passed, the owned model exited and admission was verified idle. Actual RSS was observed around94.6GiB; peak was not captured in this short runner and remains required for the representative fixture. The runner has no long-run launch path; no model is queued now.

Next: matched representative prefill/decode and the costly 94-token prefill tail at ~9K context before admitting one useful optimized Full long evaluation. WRX80 remains excluded.

## Current Mac result and Full slowdown — 2026-10-17T17:57:12Z

Flash R4 completed naturally at approximately 04:35 Pacific: **9,313 prompt tokens, 43,352 completion tokens, 41,004.755 seconds request wall time**, `finish_reason=stop`. Saved final answer is 18,181 bytes; reasoning is 136,424 bytes. Both are under the existing Mac benchmark root at `strategic-review/flash-cache-on-r4/long/`. No compaction or output-cap exhaustion occurred. The final answer is ungraded model analysis; its hardware claims are not independently verified results.

The fresh Full candidate (`10f643bf`, binary `954e3469…`) automatically passed all eight bounded Metal fixture configurations, native budget verification, load/short memory checks and two byte-exact short responses, then started the same strategic request around 06:00 Pacific. It uses 262,144 context and 65,536 shared reasoning-plus-final tokens, xhigh, no compaction. Native PID 49495 and controller 33607 remain live in Moshi **fleet / Background Jobs / w9:p4**. Legacy Full remains held; only one large model is loaded.

**Full performance is currently poor.** At 17:55:56 UTC it had only 408 retokenized emitted-text tokens, including three in the last 15 minutes (~0.00336 text tokens/s) and 55 in the last hour (~0.0153 text tokens/s). Empty SSE keepalives are excluded. No final answer or reliable completion ETA exists. First reasoning arrived after 6,405.096 seconds; that is time to first reasoning, not a pure prefill timing. A three-second read-only stack sample captured 48 main-thread samples: 38 in MoE pipeline yield, seven waiting for Metal MoE completion, and three elsewhere. Several pipeline workers were in `expert_load` → `pread`. This points to expert-read waits during the sampled interval; sustained bottleneck attribution and remedies remain open. The active run has not been restarted or retuned.

Full's applied RAM ceiling is 155 decimal GB; native cache capacity rose from 38 to 55 expert slots per layer (up to 87.6 GB). `sample` reports physical footprint 100.2G and peak 101.4G in its own units; RSS is approximately 65 GiB. These measures are distinct from the configured ceiling. Host swap was 7,053.94 MiB (~6.89 GiB), with `memory_pressure -Q` reporting 36% free/reclaimable. Long-run peak and completed phase timings remain pending.

Evidence: `automatic-full-r5/gpu-qualification.json`, `automatic-full-r5/qualification/qualification.json`, `strategic-review/full-r5/live-text-status.json`, and `strategic-review/full-r5/native-status-sample-20261017T1756Z.txt` under the existing benchmark/staging paths. Flash's model-free GPU trials remain queued after Full (PID 33820, w9:p5); no Flash optimization speedup is claimed. WRX80 stays excluded.

## Latest Mac status — 2026-10-17T08:52:00Z

Flash R4 remains active and untouched: 34,528 retokenized emitted tokens at 08:50 UTC, about 0.993 text tokens/s over the last 15 minutes, no final answer. At a constant rate, reaching its shared 65,536-token cap takes another 8.68 hours (roughly 10:30 AM Pacific); natural completion could occur sooner. This is emitted-text retokenization, not the native sampled-ID counter. Original prefill remains 9,313 tokens / 2,604.931 seconds = 3.575 tokens/s.

The first automatic Full controller failed at 06:40 UTC while reading an empty `result.json` during R4's non-atomic rewrite. No GPU qualification or model load had started. Its failed receipt and the correctly withheld downstream Flash queue receipt are preserved. The existing continuation now retries transient JSON parse errors up to ten reads with 0.1-second delays, and still fails closed on persistent corruption or missing required files. All 15 CPU-only continuation tests pass, including transient and persistent read cases and admission/retirement invariants.

The repaired fresh Full queue is alive in **Moshi fleet / Background Jobs / w9:p4**, PID 33607, waiting for Flash. Source `10f643bf`, binary `954e3469…`, saved 262,144-context / 65,536 shared reasoning-plus-final / xhigh settings are unchanged. Real Metal parity, two exact short outputs and actual budget/memory checks still precede the useful Tensor64 strategic request. Legacy Full remains held. The downstream model-free Flash GPU trials are rearmed in **w9:p5**, PID 33820, waiting for successful fresh Full completion. No measured optimization speedup or completed Full comparison is claimed.

At 08:50 UTC, Flash RSS was approximately 120.45 GiB; its applied cache budget is 151 decimal GB / 216 expert slots per layer. Swap was 7,966.5 MiB, with an earlier rise during 06:11–07:11 UTC. Swap-outs remained unchanged from 07:11 through 08:50, and `memory_pressure -Q` reported 30% free/reclaimable. The cause of the earlier pressure burst is unproven. Full must recompute its existing memory guard after admission, preserve at least 24 GiB reclaimable headroom, and check swap growth during its own load. No live Flash memory parameters were changed.

Evidence stays in the existing Mac benchmark root: `CURSOR.md`, `DEVELOPMENT_LOG.md`, `optimization-staging/full-upstream-v2-r5/automatic-full-r5/state.json`, and `optimization-staging/flash-r4-live-profile-20261017/text-rate-20261017T0851Z.json`. WRX80 remains outside this work stream.

## Frozen inputs and exact budgets

Input revision: `9cccb784d554d100011961cd8ead78d54327bc43` (current main at staging). Mac artifacts: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/tensor64-glm-eval/`. WRX80 destination: `T:\z-scratch\glm_eval_20261016\`. Four named T1 documents and T2 queue source are frozen with hashes in `manifest.json`; T3 and30T5questions plus hidden grading references are staged. LaneM T4 data stays on WRX80 and has not been sampled yet.

| Parameter | Explicit eval profile |
| --- | --- |
| Context | 131072 **per slot**, both models/hosts; additional Flash native-max test after metadata verification |
| Reasoning | Maximum effort;32768thinking-token ceiling |
| Final output | 4096tokens;T5≤64tokens/item |
| Required reserved space | 36864tokens plus32template/safety margin; maximum rendered input94176 |
| Compaction | None for single-shot; agentic trigger earlier than80% when needed to retain full reserves |
| 100K input | Owner approved **prefill-only timing**; no silently reduced thinking/output reserves |
| Repeats | Flash3/task, Full2/task, time permitting; fixed seed20261016 |
| Sampling | temperature1.0/top_p0.95, seed20261016; actual checkpoint configs agree; xhigh renders Max |
| Concurrency | Flash1/2/4slots; verify actual context in every live slot, not just global CLI context |

The original four T1 files produced only13,455rendered tokens. The owner authorized relevant additional pinned repository documents. The frozen supplemented packet is218,444bytes and **62,497rendered tokens** under both Mac checkpoint tokenizers, with31,679tokens remaining after full thinking/final reserves and margin. No source repetition or silent truncation. The original packet/counts are preserved; supplementary paths/hashes are in the manifest. Exact GGUF rendering/tokenization must be rechecked before Windows prefill.

## Resource and model readiness

**Owner update, 14:00 PDT October16:** native Colibri is the immediate engine for this evaluation, using the existing **both Flash and Full** INT4-g64 checkpoints onE:. llama.cpp/GGUF is optional later. The prior kickoff's llama.cpp/storage condition no longer blocks Colibri. Keep E: read-only; direct gateway launch bypasses model-analysis writes, `USAGE_SAVE=0` and `KVSAVE=0` disable usage/KV writes, and every run artifact goes onT:.

The coordinator stopped Qwen and its teacher pilot with owner approval and reserved the GPU until **2026-10-17T20:40:49Z**. Fresh native21:09UTC checks found no training/model process and GPU403MiB. Only the verified idle llama-swap router was stopped to prevent competing on-demand loads. The queue pause remains owned byglm-eval; never kill training, release early via native`--clear-pause` on completion. **Restart Qwen only if the owner asks**, per latest coordinator instruction; this supersedes automatic restoration. Router command/config are saved separately.

WRX80 qualification is now running in Moshi **fleetw8:p1Y** completed qualification: original Flash baseline, then isolated budget/seed candidate, sequentially. Both short outputs/native usage matched; forced4thinking+4final stopped at8tokens/length and seeded repeats matched. E metadata remained unchanged. Matched first-pass controller is now **fleetw8:p26**, with full131K/32K+4Kreserves and actual native-tokenizer preflight. Baseline answers `READY` and `4` both stopped naturally (19/25prompt tokens,2completion each;9.765/10.985swall). Those are transport/parity fixtures, not T1–T5 scores. Startup used automatic cache cap0,190decimalGB expert budget,230GB total budget,131072context/36864server output cap; native logs confirm **288expert slots/layer across42layers,171.2GB expert-cache capacity**, plus4.33GiB dense and252MiB router VRAM. Actual allocated footprint and peak metrics will be reported separately from capacity. Flash candidate parity and independent phase-cap/seed checks passed; Full requires its own baseline and smoke checks before long tasks.

The isolated Windows CUDA candidate builds successfully using unchanged native CUDA kernels/DLL and existing w64devkit; SHAglm53=`1146cadeb507dd9f4b59eca8bbe8cac34b8fcc27c862d5b2915eed7fe0e0acbc`, Full=`c1f9a8d3443f87173f010a3a974fbd86816e008ecc11997e15a5d3ff7cf82f62`. It adds opt-in cumulative thinking/final budgets and per-request seed, with a real native capability handshake. Mac six gateway tests,16budget regressions, portable C fixtures and ASan/UBSan pass. Native Windows gateway tests pass; wire/helper fixtures pass with the platform-required64-bit file-offset flag and complete generic-codec rejection port. Model qualification is required before long use; no completed T1–T5 claim yet.

Latest free storage: C:11.2decimalGB,T:25.5GB,E:26.9GB; additional GGUF copies do not fit. Both existing E Colibri checkpoints are present, so no download/deletion/conversion is needed. Full directory has141custom shards; Flash has62. Exact sizes/config hashes and runtime receipts will accompany results. E directory metadata is snapshotted before/after qualification to check preservation.

Native llama.cppb11482 remains only a future comparison candidate: inspected primary source supports per-block reasoning-budget reset and shared output cap, not the requested cumulative32Kthinking plus independent4Kfinal contract. Source audit is pinned tob86d2f075; do not treat flags as qualified GLM inference.

Mac historical weights are custom ColibriINT4g64. A four-bit GGUF is the same broad quant family, **not identical quantization/math**. A [published Full UD-Q4_K_XL candidate](https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/main/UD-Q4_K_XL) is about467GB across11shards. These are capacity references, not selected/downloaded model artifacts. Exact GGUF filenames, revisions, hashes, sizes and tensor quant distribution must be recorded before results are compared. For size planning only, the [llama.cpp-maintainer Flash GGUF listing](https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF/tree/main) shows aQ4_K shard of about181GB plus a9.43MB first shard, already far beyond currentT:free space. No candidate was downloaded or selected by substituting a smaller quant.

## Performance dimension — pending matched runs

Every measured4K/32K generation row will include prompt-processing tok/s, generation tok/s, TTFT, task wall, peak RAM/VRAM, CPU/GPU utilization and readable power.100K is prefill-only; generation fields will be explicitlyN/A. Report cold/warm/prefix reuse separately. Flash1/2/4slots adds aggregate throughput, latency and actual per-slot context/memory.

| Host/model | 4K | 32K | 100K prefill-only | Peak RAM/VRAM | Completed T1–T5 |
| --- | --- | --- | --- | --- | --- |
| Mac Pro M2Ultra / Flash | Pending | Pending | Pending | Pending matched suite | 0 |
| Mac Pro M2Ultra / Full | Pending | Pending | Pending | Pending | 0 |
| WRX80 / Flash | Pending4K timing;T3(103input) completed | Pending | Pending | T3:165.645GB peakreported working set;20,957MiB peaksampledGPU | 1(T3);T1running |
| WRX80 / Full | Native Colibri qualification running | Pending | Pending | Pending | 0 |

Earlier Mac strategic-prompt results are **different tasks/settings**, retained only as operational references:

| Mac reference | Prompt/completion | Prefill tok/s | Decode tok/s | Applied budget | Outcome |
| --- | --- | --- | --- | --- | --- |
| Flash v2 | 2561/3217 | 6.130 | 1.742 | 69GB | Normalstop with final answer |
| Flash strategic R1 | 9313/8192 | 3.267 | 1.679 | 141GB | Length cap;all reasoning;empty final answer |
| Flash strategic R3 | 9313;completion pending | 3.983 | Decode running; native rate pending | 137GB;193expert slots | Separate256K/64K/xhigh request;not aT1–T5 score |
| Full previous v2 | Partial | Unqualified | Unqualified | 69GB | Interrupted by fleet shutdown |

No fair completed-answer Flash/Full speed ratio or WRX80/Mac ratio has been established. The increased R3 context allocation also changes expert residency; do not attribute speed differences to RAM alone.

## Capability dimension — pending scored outputs

| Task | Grading and artifact | Mac Flash | Mac Full | WRX80 Flash | WRX80 Full |
| --- | --- | --- | --- | --- | --- |
| T1 retrieval | Eight owner reference answers; exact match, source conflicts recorded separately;62,497token supplemented packet staged (owner authorized) | Pending | Pending | Pending | Pending |
| T2 queue reasoning | Every admission condition, sidecars, demonstrated bug/race with line numbers;Claude coordinator review | Pending | Pending | Pending | Pending |
| T3 arithmetic | Deterministic three-matrix/tile-scale calculation with assumptions | Pending | Pending | Partial: bytes/scales/decimal12 correct;primary13binary/unsupportedcompute flags | Pending |
| T4 screening | 60WRX80-only full dialogues prepared:20kept/40dropped;agreement plus disagreements;labels hidden from model | Not run: data staysWRX80 | Not run: data staysWRX80 | Packet qualified; generation pending | Packet qualified; generation pending |
| T5 teacher | 30fixed factual items;median length,clean-stop rate,cross-model error flags and coordinator spotcheck | Pending | Pending | Pending | Pending |

Analytic T3 grading reference: three512×1024matrices at4bits give786432weight bytes;3072tiles at2scale bytes add6144bytes; total792576bytes/layer/token. At14.76decimalMB/s, bandwidth-only cost is53.6976ms/layer; floor(14.76e6/1.5/792576)=12streamed layers/token. This assumes no padding, headers, activations, DMA contention or compute cost. It is a grading reference, not a new physical measurement.

## Overnight and upgrade decision

**No model/slot recommendation or upgrade purchase is justified by completed matched evidence yet.** Report expected useful tokens/night only after aggregate throughput, clean stops, quality and availability are measured; disclose the assumed night length, startup/prefill/queue time and any failures. Separate screener agreement, teacher factuality and audit reasoning rather than using one capability score. Historical batch-one Flash decode is not a forecast for4slotWindows throughput.

Immediate work: observe the resumed native Windows matched Tensor64 tasks with unchanged131K/32K+4Kreserves; sampleT4locally; retain the owned GPU window and release it early when finished. Mac strategic R3 continues independently. Native Flash concurrency and100Kprefill-only transport still require qualification.

## Evidence and continuity

The task's authoritative existing cursor/log/backlog remain at the Colibri benchmark root. Staging and model runs are visible in Moshi fleetw8; direct read-only Desktop Commander inventory is **not** mirrored into Moshi, and curated native facts are saved as`wrx80-preflight-summary.json`. A timed-out read-only inspection was stopped only after its exact encoded-command hash matched;Qwen/training were untouched. The published [budget incident correction](https://github.com/appleguy/z-agent/blob/main/docs/research/colibri-strategic-20261015/long-budget-incident-20261016.md), z-agent commit`ddb0c5f`, prevents silent small-cap substitution through the managed strategic path;8regressions and exact patch replay pass. Single-shot compaction is explicitly not applicable.

Luna xhigh completed bounded budget research/helper/native Flash work in its existing Moshi session and is now idle near its quota checkpoint; root owns integration/review. No local or expensive fallback was launched. The authoritative goal/cursor includes the expanded acceptance criteria and records that incomplete runs or staging do not satisfy them.

## 14:30 PDT execution update

The firstT3request generated coherent arithmetic but was interrupted by Windowscp1252printingUnicode≈; no model/OOM/budget failure. Its partial text and telemetry remain onT. Cleanup drained the owned engine and released the pause. The corrected driver explicitly emitsUTF8 (`≈ × Δ` verified through SSH/Moshi), rechecks training state/GPU before every load, keeps unique failed-attempt paths and accepts legitimate earlyEOS in small-budget tests. One controlled prep restart applied these corrections before any long request; training was not terminated. The reservation is restored until2026-10-17T20:40:49Z. No completed T1–T5score is claimed.

The measured preset now uses copied routing history onT: **15.06GiB hot-expert VRAM**, plus4.33GiB dense/252MiB router storage, leaving2.87GiB working headroom. A partialT3snapshot recorded21771.5MiB peakVRAM,165.5decimalGB working set and192.1GB private commit; these are different metrics and an incomplete-task sample. The owner wants more useful GPU/system-memory use in future runs. All288expert slots/layer already fit the171.2GB CPU-cache capacity; additional CPU RAM cannot add more experts. Next optimization should measure work placement, hot-tier coverage and the native minimum-GPU-row threshold while retaining buffer/OS headroom. No speedup forecast follows from allocation alone.

Isolated patches/tests/Flash parity evidence are published in z-agentmain`c4f2482`, with driver corrections`2441498`, under`docs/research/colibri-strategic-20261015/phase-budget/`. Both exact source patch replays pass. Mac builds pass but real-model parity is pending there; Full native model parity is required by the controller.

## 15:07 PDT restart and live-progress update

The owner chose to let the current Mac Flash strategic request continue. New managed Mac model starts are held until an actual restart is verified complete. Both the persistent global restart marker and the earlier Full-specific marker remain present; queued Full must not start automatically. z-agent main`8a3f03a` adds the global admission hold before locks/allocation, with24CPU-only tests passing. This is a managed-launch safeguard, not an operating-system prohibition on arbitrary manual binaries.

At22:07:30UTC, read-only retokenization of emitted text estimated **25,758output tokens**, with **1.107tokens/s over the preceding15minutes** (1.116over60seconds). These are text estimates, not the native sampled-ID counter, which is available when the request completes. Final-answer bytes remained0. Using the entire65,536-token shared completion allowance would take about9.98additional hours at that rate, approximately01:06PDT October17; natural stop may occur earlier. Native process14587 remained alive with121,688,144KiB RSS (about124.6decimalGB). Applied capacity remains137decimalGB. No completed capability score follows from this snapshot.

Live readable reasoning and final-answer files are tailed in **fleetw8:t2B/p2B**, “GLM Flash live reasoning and answer”; Herdr focus was verified. Terminal foreground control was unavailable, so the owner may need to bring Terminal forward. An independent read-only observer extension waits for the original six-hour observer to end before collecting further memory/GPU/swap samples; it does not launch inference.

The current server has no qualified persistent KV export/resume path (`KVSAVE=0`). Saved prompt and partial reasoning can support a text continuation, but exact original token IDs/KV/RNG continuation is unproven. The earlier34,319-token replay snapshot implies roughly2.5–4hours of replay prefill plus reload, based on extrapolation from the measured9,313-token/2,338-second initial prefill. Replay cost grows with further generated text. This is not a measured resume time or a guarantee of identical continuation.

WRX80 first-pass Flash remains live under controller12696/API30764/native3316, with20,945MiB VRAM in a22:06UTC snapshot. T3 is still reasoning and no task result is complete. The remote controller currently descends from the Mac's foreground SSH command; disconnect survival is unproven and must be resolved before a Mac reboot. T4 source discovery found full kept JSONL sets onT, but dropped review samples are truncated and are not yet a qualified60-item raw-input set. All T4 dialogue data remains onWRX80.

## 15:20 PDT T4 and Windows session qualification

T4 is now prepared under`T:\z-scratch\glm_eval_20261016\t4-sample-v1\`:20kept v3-heldout dialogues and40drops (10code,10math,8language-heuristic,12assistant refusal-boilerplate). The truncated review files supplied IDs/reasons only; complete dialogues were recovered from hash-verified original sources. Fixed seed20261016, unique full dialogues, shuffled anonymized item numbers, separate hidden labels, no truncation. Sampling is from bounded review pools, not a population estimate; language heuristics may include English false positives for coordinator review. Evaluation dialogues/labels remain onWRX80. Later nativeTfree-space snapshot:53.85GiB.

Both Flash and Full checkpoint renderers/native C tokenizers produce **50,826tokens**, identical rendered SHA`f70d0c1ae64821822bfa326c971ba0a1474c8e9ca14420cb574dca9c6adbdd15`, leaving43,350tokens after32Kthinking+4Kfinal+32margin at131Kcontext. Offline input capacity passed; live engine caps still require checking at actual admission. Native CPU binding of the staged next controller passed (SHA`106ddbe7d9f4489957553b1286b4df94646365cd390d345025e9440661e72a54`). It includesT4 and resides separately as`wrx80_eval_next.py`; the running controller is unchanged and does not yet includeT4. Additional repeats need subsequent scheduling; they are not implemented as an automatic queue by the current first-pass controller.

A disposable CPU-only SSH writer **died after its own Mac client disconnected**. The active Windows controller/API/model are also native job members, and their parent chain leads to the Mac's foreground SSH session. Current WRX80 work must therefore finish or hand off at a completed-request boundary before Mac reboot; it is not qualified to survive that disconnect. The real eval connection/model were never signalled by the test. A separate CPU worker launched through the existing native Windows Herdr`agents` server, pane`w1:p5`, survived the invoking SSH exit and completed normally. Its parent chain leads to Windows services, with no sshd ancestor. Subsequent model runs should use that native session after fresh resource checks. This proves the CPU launch lifetime, not cold reboot or live KV migration.

The partial forward5244 profile shows substantial CPU FFN work despite171.2GBexpert-cache capacity. Source review establishes that`COLI_CUDA_EXPERT_MIN_ROWS=32` gates host-streamed grouped experts; resident GPU experts have a separate path. Lowering it may add transfer cost and is an A/B candidate, not a proven fix. Preserve the live preset and working reserves until matched first-pass evidence is complete. Detailed source/metadata receipts are saved in z-agent`docs/research/colibri-strategic-20261015/wrx80-session-t4/`; no private dialogues or labels are published. No completed T1–T5score is claimed.

## 16:05 PDT first completed task and restart planning

WRX80FlashT3 repeat1 completed normally:103prompt/8,950completion tokens,4,469.046seconds wall (74.5minutes),35.796seconds to first visible text. Completion tokens divided by total wall =2.003tokens/s. Dividing by the post-first-text interval gives an approximate2.019tokens/s; this includes the first token in the numerator and is not an exact decode-only counter. **Do not directly compare nativeSTAT rates:** Flash's timer spans prefill, whereas Full's serve request timer starts after prefill. A matched comparison needs consistent phase boundaries.

| Completed task | Wall | TTFT(first visible text) | Completion/total wall | Peak reported working set | Peak sampled GPU | Peak sampled power |
| --- | --- | --- | --- | --- | --- | --- |
| WRX80FlashT3r1,103input tokens | 4469.046s | 35.796s | 2.003tokens/s | 165.645decimalGB | 20957MiB | 77.42W |

430telemetry samples recorded peak private commit192.377GB and minimum host free RAM56.994GB; these are distinct from working set. NativeT3 phase counters: expert matmul2025.689s,attention1884.742s,disk30.244s,head16.828s. They are native phase measurements, not a purchase-speedup forecast. This103-token task does not substitute for the required4K/32K/100K measurements.

Arithmetic review:786432weight bytes+6144scale bytes=792576bytes is correct, and the answer explicitly computes the correct12-layer decimal bound. However, its primary answer switches the given14.76MB/s toMiB/s and calls13layers almost certainly intended; that conclusion is unsupported by the prompt's units. It also asserts unprovided Cortex-M compute throughput and a categorical bandwidth-only bottleneck. Retain these quality flags rather than a clean pass. Raw answer/result/telemetry remain onT and are copied for review under the Mac benchmark root`tensor64-glm-eval/wrx80-results/flash-T3-r1-attempt3/`. Full's matching task is pending. Windows has moved on toT1prefill.

At23:04:46UTC, MacFlash was still reasoning, about29,268retokenized emitted tokens, no final answer. Recent text rate was0.992tokens/s(15min) or1.049(5min). Consuming the entire65,536completion allowance implies roughly01:40–02:15PDT October17; natural completion may be earlier, and this is not a guaranteed finish time. Restart readiness now has immediate priority: retain both Mac admission holds, let current Flash finish under the owner's choice, and require current SSH-owned Windows work to finish or safely hand off before Mac reboot. Do not start MacFull, optimization inference or another Mac model before actual restart confirmation.

The common sampling profile is now explicitly backed by both local/Windows generation-config hashes and the publishers' HLE settings: [Full card](https://huggingface.co/zai-org/GLM-5.3/raw/main/README.md), [Flash card](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/README.md). Those cards use1.0/0.95 for that evaluation; other published benchmarks differ. The owner-specific32K+4Kcaps and seed remain unchanged. `resolved-sampling.json` records provenance without rewriting the frozen budget profile. The staged future driver now uses the architecture renderer directly; nativeT4capacity remains50,826for both checkpoints, driver SHA`40b6fd61cd5ecd2f62281a934e7fa467a052ed07681b524cccccc87b7b704629`. The live controller remains unchanged.

## Owner-requested restart checkpoint — 2026-10-16T23:21:18.438751+00:00

Owner requested preserving Mac GLM reasoning and stopping it for restart, superseding the earlier instruction to let Flash continue. Controller14295, admission14540, API14560 and native14587 all exited; native admission reports idle and no resident engines. Both Mac restart holds remain. No Full or new optimization inference was started.

The complete before/after run directory, reasoning (105,331bytes), raw events, request, resolved profile, logs and telemetry are saved at `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/restart-hold/owner-stop-20261016T231927Z/`; `receipt.json` contains file hashes and before/after process census. The final answer is empty and this attempt remains incomplete. The saved profile remains262144context/65536shared completion/xhigh/no direct compaction. There is no persistent KV/RNG checkpoint; text continuation requires replay prefill and identical continuation is unproven.

WRX80's controller depends on Mac SSH, so its partial work was preserved before stopping the owned API. At23:20:17UTC controller12696/API30764/native3316 were all gone, its owned queue pause was released, and Qwen was not restarted. Saved onT only: `T:\z-scratch\glm_eval_20261016\restart-checkpoints\owner-mac-restart-20261016T232001Z\`. CompletedT3 is retained; interruptedT1 prefill must be replayed. Future Windows evaluations must use the verified native Herdr session so a Mac restart cannot terminate them. Evaluation remains PROGRESS; other dimensions are pending.

## R4 ownership and staged Metal handoff — 2026-10-17T02:29:56.737603+00:00

R4 is the sole Mac heavy experiment, controller28324/nativeFlash28372, with automaticFull after Flash. Prefill9313tokens/2604.931s=3.575tok/s; applied151decimalGB. Reasoning is growing; no final/native terminal decode rate yet. Prior selector qualification controller9222 is terminalKeyboardInterrupt: original3616-token prefix baseline and candidate default-off short parity were saved, opt-in model qualification remains incomplete. No competing Metal test or model restart was performed for this handoff.

Root accepts integration ownership of `/Users/tech/.local/state/z-agent/GLM-R4-ISOLATED-DSA-OPT-STAGE-20261016.md` and its detached `optimization-staging/dsa-metal-r4-postrun/` candidate. All9baseline/candidate/diff hash comparisons match. Reuse its Metal phase timing, metadata/output buffer cache,1/4/8/16group control and expert logical-I/O instrumentation. This complements the separateCPUselector header change. No GPU correctness or speedup is established by27offline/source/frontend checks and12parser cases. Preserve borrowedq/kv lifetimes, inactive rows and failure atomicity. After BOTH R4 models finish and slotfree, qualify isolated fixtures and profiling-only/default parity before matchedreuse/groupA-Bs; reconcile phase-budgetglm53.c separately before combined promotion. Review: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/optimization-staging/R4-integration-review.md`.

Owner clarified that different useful Tensor64 tasks across hosts are acceptable. Flash/Full comparisons remain paired within tasks; cross-host metrics must state workload, input/output length, actual memory and engine. Do not present workload-dependent rates as a controlled hardware ratio. Coordinator teacher/data/audit priorities in this principal cursor remain applicable.

WRX80 maintenance requested for second4090/storage: no newGLMeval. PriorGLMoutputs/logs and partialT1 are preserved. CurrentSSHfailed255 and DesktopCommander reportsWRXoffline, so currenttraining/hardware readiness cannot be certified. Source review confirms queuepause blocks new/resumed admissions at a job boundary. T64CS/SFT atomiclatest.pt saves model,optimizer,samplerstate and CPU RNG; progressafterlastcheckpoint may need replay. Eval jobs are not resumable according toqueue logic and may need rerun. Prefer naturaljobcompletion, neverkilltraining. Coordinator should confirm pause/lastcheckpoint/idleGPU before maintenance or resumedGLMeval. Preserve its unsent terminal draft.

## Current owner scope: Mac-only — 2026-10-17T05:13:05.996662+00:00

Owner explicitly removed WRX80, its maintenance/training/evaluation and cross-host comparisons from this workstream. Earlier WRX measurements and private artifacts remain historical evidence; unfinished WRX deliverables are not completion gates. Continue the useful Tensor64 Flash-versus-Full comparison on Mac ProM2Ultra.

Root coordinated directly with the latest z-agent chat, **GLM Flash completion**, which acknowledged soleRoot integration/qualification ownership and parked its implementation. Continue from localColibri commit730f356c9a5abb2fbae95157ff2a2454f6d838c1, upstreamv2 baselinebf244291. Reuse the existing M2UltraGEMM/fusion/profile/cache/PIPE/direct-I/O/residency implementation and tests. Five source files match the canonicalcommit and detachedbinarySHAa108c9f49059693c9b59ca512221667907aa1014be7ab6a73e16d4825659dea0 matches its handoff; this is provenance only. GPU/failure/model/memory/strictbudget qualification is outstanding.

The newer owner-directed Full-only hold supersedes earlier automaticR4Full notes. Preserve FlashR4 and authorizedGemma. Keep legacyFullheld; after Flashterminal and actualresourceadmission, qualify updatedFullR5, preserveFlashresults and safely retireonlywaitinglegacyFulladmission before ONEdistinctR5 attempt. No new/duplicateFull or livebinaryreplacement. No upstreamPR/contribution work. Exactstrategicrequest and recoveredlongprofile remain pinned. Currentcursor and fourfull-upstream-v2-r5 handoffs are sufficient; no newchat is required.

## Optimized Full codebase prepared — 2026-10-17T05:42:01Z

Local Colibri commit `10f643bf29239c96c73bf41f3e9c723b5cbb17ab` (parent `fc89462b`, upstream v2 `bf244291`) is built at `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/optimization-staging/full-upstream-v2-r5/candidate-v2/c/colibri`. Binary SHA-256: `954e3469fe9770e567ed81c7532e91f518b29a92c3ee2f2c18de1441ecdcec66`. All 969 tracked `c/` source files match the local commit; historical dirty checkout/index are preserved. No Colibri upstream push or contribution.

The candidate retains M2 batch-4/8 vector GEMM, gate/up fusion, PIPE/6, direct I/O, residency and measured crossover settings. Strict budget admission rejects silent reductions before prefill and requires matching native CAPS. Restored `COLI_TIMING` records actual prefill/replay and decode separately. Passed: 33 compiled CPU nonfinite-oracle cases, 17 budget/protocol/timing tests, syntax and native Metal-enabled build. Forty registered-GEMM GPU fixtures are prepared, **not run**. GPU/model parity and peak-memory qualification remain outstanding; this is an offline-prepared build, not a qualified result or speedup claim.

New v2 rendering is byte-identical to R4 for the saved strategic request: **9,313 input tokens, 262,144 context, 65,536 shared reasoning/final tokens, xhigh; no single-shot compaction**. These are the recovered strategic-run settings, distinct from the historical T1–T5 131K/32K+4K profile. Stage `full-test-prepared-plan.json` pins the request, profile, renderer and checkpoint metadata.

The prospective ceiling is 160 decimal GB, with the existing host memory policy recomputed after resource admission and at least 24 GiB reclaimable reserve. `CAP_RAISE=1` is an explicit evaluation override to use safe cache headroom; the tuned profile default remains fixed cap28. Actual applied RAM and peak are still unknown. The read-only preparation correctly refused admission with only 37.7 GiB reclaimable while Flash R4 was active. The new v2 CLI lacks the previous custom host guard, so its saved `--ram160` command must not be executed blindly; apply the pinned existing memory policy and matching CLI/env budget first.

Flash R4 and its dependencies remain untouched. Legacy Full is held. After durable Flash completion and safe retirement of only the waiting old Full controller, the next work is bounded Metal qualification, two exact short-response comparisons and real memory admission, then one distinct optimized Full R5 strategic test. Root is the sole integration owner; the other GLM chat remains parked. Moshi evidence: fleet `w8:p36`–`w8:p39`, all exit0.

## Automatic fresh Full and Flash optimization — 2026-10-17T06:20:17Z

The owner requested automatic fresh-code Full plus Flash profiling/optimization. A one-shot continuation is now running in Moshi fleet `w8:p3G` (PID75493 at launch), waiting for R4 Flash; status is `optimization-staging/full-upstream-v2-r5/automatic-full-r5/state.json` under the Mac benchmark root. It pins Full commit `10f643bf` / binary `954e3469…`, preserves the exact 262144/65536 shared/xhigh profile, and keeps the legacy Full hold. After durable Flash termination it retires only the waiting old Full controller/admission, runs bounded Metal fixtures, verifies actual native budget/memory and two exact short responses, then streams the strategic request into `strategic-review/full-r5/long/`. Failure or source drift withholds the long test; no old-build/small-budget fallback. Twelve CPU admission/retirement tests passed. This is queued automation, not a qualified Full result.

Read-only Flash profile (`optimization-staging/flash-r4-live-profile-20261017/`) measured **1.1297 retokenized text tok/s** over15minutes,24598emitted text tokens/no final at measurement. This is not the native sampled-ID counter. At the same rate, the65Kcap was about10.07hours away; natural EOS is unknown. Decode uses the single-token DSA API. Four bounded power samples report GPU HW active residency51.14–52.99%, thermalNominal; swap14.94MiB was present. These observations do not establish an allocation or SSD bottleneck. The existing read-only observer was extended after its original six-hour coverage.

An isolated refinement reuses the handed-off DSA stage at `optimization-staging/flash-dsa-refined-20261017/`. Optional metadata/output reuse now covers both token and batch APIs; shared mutex ownership spans GPU completion, finite validation and atomic copy, with shutdown/device-change release. Query/KV wrappers stay borrowed per-call. Shader arithmetic, CPU selector and GLM group parser remain identical to the parent stage. Steady-state buffer creation calls change4→2(token) and6→2(batch), **not a measured speedup**. Twelve source checks, actual CPU ARC/mutex lifecycle tests,4flag cases,11bounded-benchmark parser cases and native builds pass. Flash binary SHA `4d8fe8fedba3a1084189253cfae5481c3c3b833c734d3d3ebea607ac76acf758`; fixture SHA `d2bbf249b760339a34eb2650cad2e952fed3bc10c378619499b762cf8e248add`. GPU/model qualification remains pending.

Moshi fleet `w8:p3N` (PID85000 at launch) queues six interleaved model-free GPU fixture trials **only after fresh Full success/length-limited completion**; it withholds on Full failure. Every variant must preserve output bytes/hashes and pass inactive-row, malformed/nonfinite atomicity and reuse-lifetime cases. Results go `flash-dsa-refined-20261017/gpu-qualification-r1/results.json`; API microbenchmark timings do not substitute for model prefill/decode throughput or authorize promotion. No independent long Flash model eval was launched.
