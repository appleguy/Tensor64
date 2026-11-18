Incomplete: pass 39; M2 final Web round and final integration remain pending

## Current performance evidence (updated pass 37)
- The integration target's lead reports a W680 RTX3090 llama.cpp LFM3-1.7B Q5_K_M top-32 scoring run at **6,896 tokens/s**, or **40.3 hours per 1B tokens** (Beads `t-train.25`, comment `a2e96046`); its lane-landing record `b59a0018` says the benchmark covered 2,000 D640-mix docs (both saved in S210). This is direct scoring throughput, unlike earlier vanilla-prefill figures. Raw run JSON, prompt/token count, command, repeats and exact runtime flags are not attached; treat this as a measured report, not independently reproducible benchmark evidence.
- **RTX 3070 and RTX 4090:** no same-workload top-K score measurement; expected rates remain unknown. Do not extrapolate the RTX3090 score result or use generation estimates as substitutes.
- Current best implementation is no longer speculative: the committed Windows-compatible llama.cpp C API scorer uses `llama_decode` with per-input-row logits flags, groups independent docs by sequence ID, and performs GPU torch logsumexp/top-k over each requested row. The 3090 report provides strong practical validation for this path; confirm full invocation and parity before production.
- New adjacent-card precision evidence (RTX5090) reports NVFP4 W4A4 top-1 agreement of 90.3% (Liquid) / 92.0% (tuned), versus BF16, but does not report top-K set overlap. Q8 remains the safe starting point; validate top-K recall directly before lower precision. The same source reports vanilla prefill 33,555 tok/s BF16 vs ~53-55K NVFP4 on RTX5090, not comparable to target-card top-K scoring (S220).
- Upstream llama.cpp documents output/logits rows for tokens marked `logits=1` or `output=1`; `llama-debug --save-logits` can capture logits and prompt/token IDs for smaller parity checks. This reinforces the C API scorer path but is not an optimized scorer command (S230-S231).
- R61-R63 each ran five distinct queries; no new target-card LFM3 top-K throughput candidate surfaced. Adjacent 3090 Ti/5090, NPU, and estimated rates remain excluded. This completes the three final public-search rounds for the target-card benchmark topic; M2 and final integration are still incomplete.

## Pass 24: hardware-ceiling cross-check (same throughput topic)
- Opened and saved NVIDIA primary RTX 3070/3090/4090 specification whitepapers as S184-S185; dense FP16 Tensor/FP32-accumulate peaks are 40.6/71/165.2 TFLOPS and bandwidth 448/936/1008 GB/s. Sparsity-doubled figures excluded.
- Scaling the uncontrolled ~21.7K RTX3090 vanilla-prefill report by compute peaks yields arithmetic proxies ~12.4K (3070) and ~50.5K (4090) tok/s, but they are **not expected top-K scoring rates**: workload precision, compute-vs-bandwidth limit, sequence/context and row-logit transfer are unverified. Keep target-card top-K scores unmeasured; do not use these proxies as forecasts.
- No new topic; M1 `d12fb4` is still not reviewed and the final Web round has not run. Searches logged in `SEARCHES.tsv`; source notes/PDFs S184-S185 saved under `sources/`.

## Pass 25: new benchmark-corpus checks (same throughput topic)
- R50 searched five distinct exact RTX-card/model throughput queries. A current RTX4090 model page gives only estimated generation speed; NInfer reports RTX3090 prompt processing for unrelated models; Xyntetik reports reproducible RTX3070 pp for unrelated models. None measures LFM3 top-K.
- Downloaded and searched the full llm-speed 2026-11-06 CSV (803 run records): no LFM3/Liquid row. This strengthens only the corpus-bounded negative, not a claim that no benchmark exists elsewhere. Sources S186-S190 saved; no serving-rank change.
- M1/M2 still required; queued M1 remains unreviewed.

## Pass 26: adjacent Ada LFM3 prefill benchmark
- R51 surfaced llm-bench.io's four community LFM3-1.7B-GGUF runs. Three RTX4070/12GB Q4_0 runs report PP 7,844.5–9,116.9 tok/s; one is 262K context. The detailed 131K run used Unsloth Studio v0.4.98+102, Q4_0 weights, q8_0 KV and thinking on. Methodology confirms PP is prompt-token count divided by measured prefill time, but these are single conversational scenarios, community-submitted, no automatic plausibility checking, and no top-K output.
- This is the closest additional NVIDIA LFM3 prefill measurement, but RTX4070 is not the requested 3070/3090/4090 and cannot safely scale across quant, context and runtime. It reinforces withholding numeric top-K forecasts; no target-card score-rate conclusion changes. S191-S195 saved; no new research topic.
- M1 remains queued/unreviewed; M2 final round still not run.

## Pass 13 update: release-specific SGLang gate and vLLM endpoint coverage
- **SGLang release gate confirmed:** v0.5.23's tagged scheduler code skips finished/retracted requests before advancing the flat prompt-logprob cursor, matching #36938; #36939 remains open. Exclude this release for concurrent input-logprob batches where that condition can occur; require the merged fix plus a mixed-batch regression.
- **vLLM exact values path strengthened:** current main V1 regression exercises `prompt_logprobs` under `raw_logits` (`max_tokens=1`) and checks logits differ from logprobs. Stable serve CLI exposes raw_logits and a default cap of 20; OpenAI-compatible completion/chat APIs document prompt_logprobs. For a large corpus, offline `LLM.generate` can avoid HTTP serialization, but online support exists. Pin a build with fix 266e9df, set K/cap explicitly, and test prompt-row alignment for LFM3.
- Sources S116-S119; 123 opened URL rows / 115 source-note files; R29 nine queries. No GPU benchmarks run. Exact 3090/3070/4090 top-K scoring rates, LFM3 end-to-end row validation and quant top-K set recall remain missing.


## Pass 10 update: exact RTX 3090 report, method-poor
An archived mirror of a first-person report says unquantized LFM3-1.7B on an exact RTX 3090 achieved approximately 21.7K prefill tok/s and 384 decode tok/s with the full 256K context loaded (~3.9GB). This is the first exact-3090 reported value in the corpus and corrects earlier tracker-only absence language. Treat it as reported, not a confirmed/reproducible benchmark: no command, llama.cpp revision, prompt length, repetitions, or measurement protocol was supplied, and nothing shows all-position logits extraction or top-K reduction was included. The original X endpoint returned 403; an archive preserves the post and author reply.

A separate adjacent RTX3060 Mobile user comparison reports LFM3 Q8 pp2048 at 5,710±16 tok/s in llama.cpp versus 5,258±82 in Magnitude. It is not transferable as a target-card estimate. A second RTX3060 digest describes 68-slot serving and decode only, with no prefill speed. No new LFM3 RTX3070 or RTX4090 measurement emerged. Thus target-card expected scoring throughput remains unknown; do not multiply or scale these heterogeneous figures into a projected score rate.

Source additions: S92-S97; R22-R23 (five queries each). Opened URL rows: 101; saved source notes: 93. Still incomplete and unsaturated; top-K overlap, reproducible prompt throughput per exact card, and validated command remain open.

Incomplete: pass 9, refreshed tracker confirms only RTX 3090 Ti LFM3 speed data; exact 3090/3070/4090 top-K serving rates and quant overlap remain open.

## Pass 7 findings
- **TensorRT nuance:** NVIDIA TensorRT-Model-Connect currently lists LFM3-1.7B BF16/FP16 single-device text-generation recipes and a dedicated LFM3 builder/runtime. That is a separate integration product and does not imply LFM3 is supported in TensorRT-LLM's core supported-model matrix. There is no documented prompt top-K scorer. It is Latest/unreleased; x86_64 requires Linux source build + Docker/NVIDIA Container Toolkit; no native Windows path or x86_64 release wheel. Treat it as experimental Linux fallback, not default W680 recommendation. [Model matrix](https://nvidia.github.io/TensorRT-Model-Connect/models-recipes/overview/), [LFM3 recipe](https://nvidia.github.io/TensorRT-Model-Connect/models-recipes/model-recipes/families/lfm3/), [system requirements](https://nvidia.github.io/TensorRT-Model-Connect/getting-started/environment-and-repro/), [release status](https://nvidia.github.io/TensorRT-Model-Connect/release-support/overview/)
- **Scoring API distinction:** llama.cpp CLI `--top-k` controls sampling/generation. Prompt scoring requires setting output flags on every desired input row and retrieving full vocabulary logits from selected rows; compute top-K separately. This remains the most practical Windows-native prototype path, pending user-workload performance. [C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [CLI docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md)
- **Throughput/quantization:** no new direct speed for 3090/3070/4090 and no exact top-K overlap. Previously reported 3090Ti, 5090, and M2 Pro data remain bare pp baselines, not top-K serving.

Opened URLs: 78; saved source notes: 70; R18: five queries. Not saturated. M1 draft remains queued/unreviewed.


## Pass 8 findings
- **Measured adjacent-card prompt throughput is now better bounded, but target cards remain unknown.** llm-bench.io records LFM3-1.7B on an RTX 3060 with llama.cpp b11941, reporting 2,733.2 prompt t/s and 84.3 decode t/s at an 8,192 context; the page does not expose enough prompt shape/quant detail to extrapolate. A detailed sparkrun registry README records a five-run llama.cpp Q4_K_M GB10 (SM121) pp2048 result of 12,762.8±99.6 t/s, and an engine-reported 13,630 t/s for 1,831 prompt tokens. This is reproducible adjacent-device evidence, emphatically not a 3090/3070/4090 result or a top-K extraction rate. [RTX3060 report](https://llm-bench.io/benchmarks/cmvr10yjq00f301lartlnnb2f), [sparkrun measurement record](https://github.com/littlecedar/sparkrun-recipe-registry/blob/main/recipes/liquidai/README.md)
- **Do not convert estimator output into a target estimate.** localLLMrig says its RTX4090 ~575 tok/s is estimated and invites llama-bench submissions; LLM Configurator's Q4 estimate (~270 tok/s) is explicitly derived from a memory-bandwidth roofline, with no prefill timing. Both are excluded from throughput estimates. [localLLMrig](https://localllmrig.com/can-i-run/lfm3-1.7b/rtx-4090), [LLM Configurator methodology in model page](https://llmconfigurator.com/en/models/lfm3/lfm3-1-7b)
- **Independent non-NVIDIA reference:** a tester's llama.cpp master build on M4 reports Q4_K_M prompt processing 530–860 t/s with 16K context, and separately 73 decode t/s. It does not calibrate any NVIDIA SKU. [Original tester write-up](https://note.com/hacklog_stealth/n/nf4458ebcdfa1?hl=en)
- No top-K scoring measurement or top-K quant set-recall result was found. Keep the full-vocabulary-logits plus top-k reduction design recommendation provisional until benchmarked with a fixed corpus and output-row instrumentation.

Opened URLs: 86; saved source notes: 78; R19/R20 five queries each. Not saturated. M1 draft remains queued/unreviewed.


## Pass 9 findings
- **Tracker check, explicitly bounded:** current llamaperf index lists LFM3 Q8_0 at 4,100 prompt t/s on AMD Strix Halo and 20,648.6 pp512 on RTX 3090 Ti. The same current tracker has only three llama.cpp reports for RTX 3070 and 16 for RTX 4090, none LFM3. The checked RTX 3090 page has 254 total reports but no target-model item surfaced in its current view; absence from that view does not prove none elsewhere. [Current engine index](https://llamaperf.com/engine/llama-cpp), [RTX 3070 cohort](https://llamaperf.com/?engine=1&gpu=1817), [RTX 4090 cohort](https://llamaperf.com/engine/llama-cpp/rtx-4090), [3090 Ti report](https://llamaperf.com/report/fab12169-3ebb-4254-8a47-1cb808cc9099), [Strix Halo report](https://llamaperf.com/report/4cdaa032-636d-4d10-a6cf-973dce395fcd)
- **4090 estimates remain estimates:** CanItRun and LocalLM Fit offer fit/speed estimates, while LocalLM Fit explicitly says no verified measurement is attached. These do not answer expected prefill top-K throughput. [CanItRun](https://canitrun.dev/models/lfm3-1.7b/), [LocalLM Fit](https://locallmfit.com/can-i-run/lfm3-1-7b-on-rtx-4090-24gb/)
- **Adjacent engine optimization, not transferable:** the Lunar Lake-specific llama.cpp repo reports large repeated-turn SWA cache savings with `--swa-full`, and an OpenVINO prefill result above 4k tok/s at 512 tokens. This concerns a different device and repeated chat prefixes, not independent-document corpus scoring; do not use as expected rate. [LFM3 local measurements](https://github.com/torridfish/lfm3-local)
- Still no direct RTX 3070/4090 measurement and no exact LFM3/3090 (non-Ti) report in the checked public tracker. No published all-position top-K scoring t/s or top-K quant set overlap.

Opened URLs: 95; saved source notes: 87; R21 five exact model/card queries. Not saturated. M1 remains queued/unreviewed.

## Pass 11 update: provenance and reproducibility bounds
R24-R25 reconfirmed the single source chain behind the RTX3090 ~21.7K prefill value: the RTX3090 recipe tracker links one X post, and DiggTop's separate digest attributes the 384 tok/s decode figure to that same author and explicitly labels the digest a transcription, not an independent re-measurement. Therefore this remains one reported prefill measurement, not two. Official LiquidAI model-card benchmarking uses llama.cpp Q4_0 at 32K context, batch 1 and 100 generated tokens, but on AMD/Apple/phone devices only. A current llama.cpp RTX3090 issue demonstrates kernel/build/configuration differences can shift prefill on a different model; it supports pinning the entire benchmark setup, not any LFM3 performance extrapolation. Target-card 3070/4090 evidence remains absent from these searches; estimates remain excluded.


## Pass 12 update: serving API decision sharpened
- **vLLM, provisional best exact raw-top-k path:** `prompt_logprobs=K` returns top prompt-row alternatives, and `--logprobs-mode raw_logits` is explicitly supported by the prompt path in current worker code. Older 0.16/0.17 prompt scoring ignored this mode; mainline fix 266e9df threads the setting through both worker paths. Pin a build containing the fix and verify output values against a raw-logit reference. `prompt_logprob_token_ids` is a separate low-output teacher API, but shares one candidate-ID set across rows; useful for rescoring known student IDs, not finding fresh per-position top-K. It needs V2, `--max-logprobs >= K`, disallows KV-sharing fast prefill and is not OpenAI API exposed.
- **SGLang, possible normalized-score performance challenger:** supports all-position `top_logprobs_num=K` and its optimized input path can avoid full-vocabulary log-softmax materialization, but reported interface is logprobs rather than raw logits. A currently open scheduler issue documents silent wrong-request prompt logprob slices after a mixed-batch prefill retraction; fix PR #36939 remains open. Do not trust concurrent scoring until the deployed commit includes the fix and a mixed-batch regression passes.
- **ExLlamaV3:** current architecture list includes `Lfm3ForCausalLM`, but this search found no supported prompt top-K extraction API. Architecture support alone is insufficient.
- Stack rank for exact raw top-K values now leans vLLM V2 prompt top-logits path, then llama.cpp C API direct full-row extraction as Windows-native implementation baseline; SGLang is eligible only if normalized log probabilities suffice or a raw-logit adapter is added, and after its correctness gate. No target-card scoring throughput values were found; do not translate the 3090 vanilla prefill claim into expected top-K score throughput.
Sources added S101-S115; URL rows: 119; source-note files: 111; R26-R28, 8 queries each. Still incomplete.


## Pass 14 update: target-card estimates and quant metrics
- No direct RTX 3070/4090 LFM3 prompt measurement found. Public fit pages’ numbers are estimates/decode rates, and the HF edge benchmark is AMD/Apple/phone; do not use these as expected scoring throughput.
- New LFM3 reports give quantized top-1/KL results, including an RTX 3090 mixed BFP4/BFP8 teacher-forced custom variant. They differ in checkpoint, formats and protocol; none measures per-position top-K set recall. One author-reported RTX 3090 study says aggressive q4/q3 KV caused ~3x slower prefill under its setup—warning to avoid assuming cache quant improves prefill.
- A separate KV benchmark demonstrates final-logit Top-5 overlap as a useful fidelity metric, but it is on other models and does not establish LFM3 results.
- New sources S120-S132; 136 opened URL rows / 128 notes; R30-R32 five queries each. Still incomplete/unsaturated. No benchmarks run. M1 remains queued and unreviewed; M2 and integration not fired.


## Pass 15 update: vLLM correctness gate
- Current vLLM support matrix now confirms `Lfm3ForCausalLM` for LFM3-1.7B/Base; the Oct feature request describes the then-missing implementation and is historical.
- New cross-model user report #42019 shows prompt-logprob changes with request order. A proposed fix #42245 remains open/needs rebase; cached positions become zero placeholders, not true scores. Another report says order effects remained with cache disabled in a later build. This is not proof of an LFM3 defect, but score invariance must be demonstrated on pinned LFM3 inputs before vLLM is ranked as a valid scoring path. Keep the vLLM speed/correctness confidence provisional.
- New custom RTX3090 mixed-quant corpus report deepens top-1/KL evidence but still lacks top-K set overlap and is not base GGUF.
- Added S133-S139; 143 opened URL rows / 135 notes; R33-R35 five searches each. No target-card measured speed; remain incomplete/unsaturated.


## Pass 18 findings
- **ExLlamaV3 candidate, but not an API-ready winner:** upstream README explicitly supports `Lfm3ForCausalLM`; internal `sc_measure.py` demonstrates capturing row-wise logits with CPU offload/chunking, and example code illustrates model prefill/forward. There is no documented optimized all-position top-K scorer or LFM3 target-card throughput, so include as research challenger/custom integration rather than ranked leader. [README](https://github.com/turboderp-org/exllamav3/blob/master/README.md), [measurement code](https://github.com/turboderp-org/exllamav3/blob/master/sc_measure.py), [generation example](https://github.com/turboderp-org/exllamav3/blob/master/examples/generation_loop.py)
- **TensorRT-LLM distinction:** latest core supported-model list still has no named LFM3 entry, despite generic Mamba-Hybrid and context-logit functionality in release notes. This does not invalidate the separate TensorRT-Model-Connect LFM3 recipe, previously logged; no prompt top-K command identified there. [Supported models](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md), [release notes](https://nvidia.github.io/TensorRT-LLM/latest/release-notes.html)
- **Speed lead remains weakly sourced:** RTX3090 ~21.7K prefill claim reappears in a secondary index but links the same single user report, with no exact command, quant or score extraction. Tokenomos RTX 4090/3090 numbers are for LFM3-VL 2B, not text LFM3-1.7B; exclude. RTX4090 report/tracker pages still show no direct target LFM3 result.
- **No completion:** no RTX3070/4090 direct prefill measurement, top-K extraction throughput or LFM3 top-K quant set-recall result. R40-R44 still surfaced leads/evidence, so saturation and final three search rounds are unmet. M1 remains queued/unreviewed; M2 and integration are not fired.


## Pass 19 findings
- **SGLang API/correctness split:** official docs support prompt-wide top-logprobs at every position, up to vocabulary size. Yet issue #36938 reproduces silent wrong-request input-logprob slices under batch retraction; upstream fix PR #36939 remains open/unmerged, with failing CI shown and stock 0.5.22 reported affected. Treat SGLang as blocked for concurrent teacher scoring until the fix is in the pinned runtime and regression passes. [API](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/sampling_params.mdx), [bug](https://github.com/sgl-project/sglang/issues/36938), [fix PR](https://github.com/sgl-project/sglang/pull/36939)
- **vLLM raw output semantics confirmed, correctness still gated:** current config supports `raw_logits`; it does not resolve the previously found score-order variance report. [config](https://github.com/vllm-project/vllm/blob/main/vllm/config/model.py)
- **ExLlamaV3 currentness:** latest release page shows v1.6.6 (Oct 31, 2026), and its PR list is active on hybrid/prompt-cache functionality. No turnkey all-token prompt top-K API surfaced. [releases](https://github.com/turboderp-org/exllamav3/releases), [PRs](https://github.com/turboderp-org/exllamav3/pulls)
- Still missing target-card LFM3 prompt/top-K speed and top-K quant overlap. New reproducible bug evidence means the corpus remains unsaturated; M1 queued/unreviewed, M2/integration pending.


## Pass 20 findings
- Re-opened benchmark registry gives the exact RTX3090 Ti LFM3 result: Q8_0 llama.cpp, pp512 20,648.61 prompt tok/s, FA on, all layers GPU. Registry says submissions are user setups, not controlled; this is one measurement chain, not the exact RTX3090 SKU or top-K extraction rate. [Registry](https://llamaperf.com/?engine=1&gpu=3)
- RTX4090 27.7 tok/s is explicitly estimated Q4_K_M decode, not prefill; RTX3070 compatibility pages only estimate memory. A search result implying a 3070 LFM3 rate was absent in the opened page. Exclude these from rate estimates. [4090 estimate](https://willitrunai.com/models/lfm3-1.7b), [3070 fit](https://periscale.ai/can-i-run/lfm3-1-7b/on/rtx-3070)
- R46 did not change any conclusion. Direct 3070/4090 prompt speed, target-card top-K throughput and top-K quant fidelity remain unmeasured.


## Pass 21 findings
- **New reproducible CUDA baseline, RTX5090 only:** upstream llama.cpp PR #31419 reports Windows/CUDA 13.2/RTX5090 BF16 LFM3 `pp512` 36,417.22 tok/s on master and 37,054.73 on PR, `-r 5`, three interleaved rounds; it also reports bit-identical greedy outputs and generation top-5 logprobs across builds. This is not a 3090/3070/4090 result, prompt-row top-K score rate, or quant fidelity comparison. [Upstream PR](https://github.com/ggml-org/llama.cpp/pull/31419)
- **Reproducible simple prefill harness outline:** Kinetic documents `llama-bench -m model.gguf -p 512 -n 128 -r 3 -ngl 99 -fa on`; LFM3 RTX3060 rows remain TBD, so it supplies method only. [Benchmark method](https://veloresearch.github.io/kinetic/benchmarks.html)
- LiquidAI's 3.6B tokens/day on one B300 at 1,024 concurrency is generated-token throughput, not prefill; RTX4090 alternatives remain explicitly modeled decode rates and are excluded.
- R47 changed the evidence base but not target-card conclusions. Need exact 3090/3070/4090 scoring throughput, all-position top-K quant overlap, and current engine correctness/API validation.


## Pass 22 findings
- **Important vLLM API distinction:** v0.33's `prompt_logprob_token_ids` accepts a *different token-candidate list for each scored row* and returns aligned `[rows,K]` teacher logits/logprobs gathered on GPU in one prefill. It is a strong path for scoring known student top-K IDs, correcting the earlier common-candidate-set limitation for this API version. But it does not discover the teacher’s own top-K: those IDs must already be supplied. It requires V2 runner, `--max-logprobs` coverage, no KV-sharing fast prefill, non-streaming and non-OpenAI endpoint. [vLLM docs](https://docs.vllm.ai/en/v0.33.0/training/prompt_token_id_logprobs/)
- A third-party CoreML conversion of exact LFM3 QAD-Q4_0 weights returns logits at 8 positions per `verify` call. It is Apple M5 only and not a speed candidate, but shows batched position logits can be exposed by model-specific stateful runtime. [Model card](https://huggingface.co/mashbox-labs/LFM3-1.7B-CoreML)
- No new measured target-card rates; SGLang concurrency remains gated; TensorRT generic docs do not add support evidence. Dynamic teacher top-K throughput and quant top-K overlap remain open.


## FINALIZE pass — verdict and integration state
- Conditional ranking and exact Windows-native scorer outline are in `FINALIZE_LOCAL_REVIEW.md`; strongest current option for dynamic teacher top-K is llama.cpp C API as a low-friction prototype, not a proven throughput winner. vLLM row-wise candidate gather ranks first only for supplied student/candidate IDs. SGLang remains correctness-gated.
- Expected prefill-top-K throughput: RTX3090 ~21.7K tok/s is a method-poor community prefill-only claim, not scoring throughput; RTX3070 and RTX4090 remain unknown. Do not manufacture expected rates from other GPUs or modeled pages.
- Quant recommendation is Q8/BF16 baseline; exact top-K set recall against BF16 is missing.
- Final ChatGPT Web send was attempted but failed before dispatch due missing remote transcript directory; no response, run URL or marker. M1 remains queued/unreviewed. Therefore stopping rule and integration are not satisfied; do not mark goal met. Existing integration target is `t-train.25` / lane `t64-teacher-score`; preliminary integration comment/mail sent, final integration review pending.

Pass 23 operational progress: Beads `t-train.25` commented; Agent Mail id `5653` FYI sent to `t64-teacher-score`. M1 ticket `d12fb4` is queued at FIFO position 2 (not sent; no marker). Fresh arm64 runner built from committed zagent source with network module fetch disabled, bypassing stale M2 Paperclip-root binary for ticket admission. Final Web round not run; goal remains active.

Operational follow-up: admission queue confirms M1 ticket d12fb4 still pending behind 7242b3; no M1 marker. Occupancy 1/2 (Pro 1/1). The 60s ztick pump job is active but fails on missing `tensor64-lead/.web-pump.lock` path from M2's view; requested repair from `tensor64-lead`, did not bypass queue. Final Web run still not done.

Queue advance: fresh pump dispatched the older FIFO ticket 7242b3 first; confirmed by its sent marker. M1 d12fb4 is now FIFO #1 but pending (no marker); occupancy 2/2. Do not duplicate or bypass. Final Web/M1 review pending.

Owner-seat routing update: tensor64-lead diagnosed the mount mismatch (M2 cannot see lane directories); do not bypass/retry tickets. FYI result now sent to owning seat `t64-tok-sonnet`. M1 d12fb4 remains FIFO #1 pending; first ticket 7242b3 is generating. Wait until pump log clears the lock error before retrying M1. Goal remains active.

## Pass 27: tensor-unlock claims do not support a speed multiplier
- R52 ran seven distinct exact-card/model and adjacent-performance queries. The only new benchmark lead was an experimental GPU tensor-rate unlock, not an LFM3 result. Primary project evidence says selected FP16/BF16 FP32-accumulate matrix paths rise substantially, while INT8/INT4/FP8 paths are unchanged; its own 4090 evidence includes one quantized MoE 8K prefill at 0.983x. A separate owner report measured GEMM/image workloads, not language-model scoring.
- This is a platform caveat, not a recommended change for W680: no unlocking, driver/firmware change, or target workload test was performed. Since the t-train target score path is quantized GGUF and Windows, do not apply claimed FP16 tensor speedups to the expected-rate estimate. Existing card-specific target top-K rates remain unmeasured. Sources S196-S201.
- R51 search log corrected to include the opened second RTX4070 run and model index; no benchmark conclusion change. M1 remains queued/unreviewed; M2 has not run.

Next-difficulty: 4.0 — resolve FIFO Web delivery/review and finish evidence-bounded ranking without extrapolating unlock or adjacent-card rates.


## Pass 28: M1 Web findings reviewed and integrated
- M1 run `6afbd7b4-e718-83e8-9462-e0b7b0b9a2e5` completed a 4-turn review; its full local deliverable is `M1_WEB_DRAFT.md` and saved conversation capture. It independently supports the no-speed-winner verdict and points to exact semantic/API corrections.
- Adopted: llama.cpp C API/process path is the best Windows-native dynamic teacher-top-K prototype candidate, but requires custom top-K and explicit per-row output; SGLang exposes true `max_new_tokens=0` prompt top-logprobs, but only normalized logprobs and must stay concurrency-gated on #36938/#36939; vLLM's documented generate scorer requires `max_tokens>=1`, so it is not strict zero-generation. vLLM's per-row candidate-ID API scores only provided candidates, not dynamic teacher top-K.
- Folded crucial alignment gate: prompt-token logprobs score the observed token from its preceding context; they do not inherently return the post-final-input distribution. Define BOS, token/row mapping and terminal prediction explicitly; validate first/interior/final positions and each document's convolution-state reset before throughput. Windows native llama.cpp remains conditional first prototype, not a speed winner.
- No target GPU runs, no quant top-K overlap, no 3070/4090 direct measurement. M1 reviewed; M2 final Web round remains pending, so the stop condition remains unmet.

Next-difficulty: 4.0 — queue M2 only after saturation criteria; close remaining API/alignment and measured-rate unknowns without breaking Web FIFO.


## Pass 29: apparent card rates are generated estimates, not benchmarks
- R53 found multiple exact-model/card speed pages that could be mistaken for target-card measurements. GPU Partner's PDF calls RTX3070 LFM3 Q8_0 152 tok/s “writing speed,” but explicitly says it is calculated from specs (memory bandwidth/bytes per token plus latency calibrated to llama.cpp), not benchmarked, roughly ±25%; its RTX4090 301 tok/s is similarly estimated. RunsLocal, LLMap, and LLMBottleneck likewise expose estimated generation/decode rates, not prefill/top-K scoring.
- This adds source-backed negative evidence for the report but does **not** create any measured 3070/4090 LFM3 score throughput. Keep all target-card expected scoring rates unknown; don't mistake estimated chat generation for corpus prefill. S203-S207, including the source PDF.
- M1 findings remain integrated; M2 final Web round pending, saturation/stop unmet.

Next-difficulty: 4.0 — continue same-topic saturation checks and close only after M2 plus integration; do not promote estimated decode outputs to prefill rates.


## Pass 30: adjacent RTX 3060 LFM3 prefill run
- R54 found a community llama.cpp b11941 LFM3-1.7B RTX3060 report: PP 2,733.2 tok/s at 8K context, with 84.3 tok/s generation. The run page gives build, scenario and client, but this remains one conversational task and is neither an exact target SKU nor top-K scoring.
- This improves adjacent NVIDIA measurement context only; no measured LFM3 RTX3070/3090/4090 all-position top-K throughput surfaced. Do not scale the 3060 rate. S208 saved and R54 queries logged. M1 review is integrated; M2 pending.

Next-difficulty: 4.0 — continue saturation rounds on the same target-card benchmark unknown and then run M2; no rate scaling from adjacent devices.


## Pass 31: exact-card query round, no new candidate
- R55 searched exact RTX3090/3070/4090 LFM3 prefill/top-K strings plus Japanese prefill terms. Results repeated known 3090 report and unrelated/estimated outputs; no new relevant measurement candidate appeared. No pages opened, so no source rows added.
- This is one no-new-candidate round only. Keep expected score rates unknown; M1 integrated, M2 and saturation still pending.

Next-difficulty: 4.0 — continue required final query rounds, then M2/integration at actual saturation.


## Pass 32: generation scaling is not a prompt benchmark
- R56 searched five RTX-specific variants, including German-language prompt terms. A page displaying LFM3 Q8_0 on RTX3090 at ~264 tok/s explicitly labels it generation speed “scaled from measured”; the methodology says measured runs are short-context generation, with long-context speed estimated. It provides no prompt-preprocessing or top-K rate. S209 saved.
- No new target-card prompt/top-K candidate or conclusion change. R55-R56 are two of three final no-new-target-candidate rounds; one more five-query round is required. M1 integrated, M2 pending.

Next-difficulty: 4.0 — finish final saturation round and Web M2 via FIFO; no source justifies target-card top-K forecasts yet.


## Pass 33: third final saturation round
- R57 ran five target-card, top-K API, Chinese-language and prefill searches. Results were repeated known reports/estimates or unrelated models/devices; no new target-card prefill/top-K candidate was found.
- **Throughput-topic search saturation:** R55, R56 and R57 each had at least five distinct queries and yielded no new relevant candidate. The conclusion stays evidence-bounded: no measured LFM3 top-K score throughput for RTX3070/3090/4090; adjacent RTX3060/4070 and generation estimates are not substitute rates.
- Lane is not complete: M2 final Extra High Web review and final integrate handoff remain required; no stop condition claimed.

Next-difficulty: 4.0 — run M2 in the M1 thread and complete integration; no additional topic discovery is needed.

## Pass 34: M2 authorization wait
- Revalidated active native goal, current repo state, M1 sent marker, reviewed M1 findings, and R55-R57 saturation evidence; M1 review is integrated and no new research topic is open.
- Blocker: M2 requires writing `FOLLOWUP.md` in the M1 Web run directory outside Tensor64; final Beads/Agent Mail integration also writes outside Tensor64. User authorization for those specific writes is pending; no such writes were made.
- Resume: after explicit authorization, submit the M2 Extra High follow-up in the same M1 thread via FIFO, review the actual reply, then perform final integration and update the required handoff state. Goal remains active.

Next-difficulty: 4.0 — perform the M2 Web follow-up and integration after authorization; no new discovery needed.

## Pass 36: integration-target scorer measurement found
- Read the live `t-train.25` Beads comments and inspected the merged scorer implementation. The lead reports W680/RTX3090 llama.cpp LFM3-1.7B Q5_K_M top-32 at 6,896 tok/s (40.3 h/1B tokens; comment `a2e96046`); lane-landing record `b59a0018` says 2,000 D640-mix docs. Saved both records in S210. This changes the earlier “no top-K score rate” conclusion for RTX3090. Raw output/repetitions/command settings are missing, so this is a reported measurement rather than independently reproducible.
- Current scorer implementation requests each input row's logits in `llama_decode`, groups independent documents by sequence ID, and computes logsumexp/top-K in torch; relevant current code is `experiments/g2b_sft_design/posttrain/llama_prefill_topk.py` (commits `a92ec53f` and `ab4fbe20`). Timing begins after model/context load and includes the document/scoring/output loop; do not compare it directly to vanilla `llama-bench` PP.
- RTX3070/4090 exact scorer rates and LFM3 top-K quant overlap are still unknown. No new web search round/topic was opened. M2 same-thread Extra High review and final integration handoff remain pending.

Next-difficulty: 4.0 — finish M2 and integration; obtain the reported run's raw args/output if the integration target can provide them, then keep 3070/4090 rates explicitly unknown absent measurements.

## Pass 35: lane result delivery resumed
- User resumed the blocked goal; reactivated the unchanged native objective and confirmed D/RESULT.md was missing. This pass will commit the in-repo status first, then write the requested concise lane RESULT.md; no AO sandbox writes.
- M1 was sent and reviewed; R55-R57 satisfy the three consecutive five-query no-new-candidate rounds for benchmark discovery. No new sources or topics are needed.
- Still incomplete: M2 must run as Extra High in the same M1 Web thread, then its actual reply must be reviewed; final t64-teacher-score integration handoff remains pending. No external Web-run, Beads or Agent Mail write was made in this pass.

Next-difficulty: 4.0 — run and review M2, then finish integration; the unresolved item is Web/integration delivery, not discovery.

## Pass 37: final benchmark-search saturation and logits output evidence
- R61-R63 were three consecutive rounds of five distinct queries each, including exact RTX3070/3090/4090 prefill/top-K terms, English/German/Chinese earlier, source-specific llama.cpp and quant searches. No new target-card LFM3 top-K throughput candidate emerged; R61-R63 are the final three no-new-candidate rounds. The benchmark topic is saturated, while direct 3070/4090 top-K rates remain unknown.
- llama.cpp's current graph retains logits for rows selected with `logits=1`/`output=1`; its `llama-debug --save-logits` tool captures logits and token IDs for parity diagnostics. This corroborates the existing C API top-K method without providing a new throughput rate or replacing the production scorer.
- RTX5090 NVFP4 report adds W4A4 BF16-relative top-1 evidence (Liquid 90.3%, tuned 92.0%); still no top-K set recall. Keep Q8 as baseline until task-corpus overlap is measured. RTX5090 prefill rates are not a target-card top-K estimate.
- Added S216-S232 (17 opened URLs in this pass corpus including candidate negatives; source notes saved); corpus now has 234 opened URL rows + 1 internal Beads record and 295 search-query rows. M1 review is integrated in `FINALIZE_LOCAL_REVIEW.md`; M2 remains unfired, and no final integration handoff is claimed.
- Stop condition remains unmet: M2 same-thread Extra High review and final t64-teacher-score Beads/Agent Mail integration remain. Resume after authorization for the M1 run-directory FOLLOWUP and integration writes, then review the actual M2 reply and finalize.

Next-difficulty: 4.0 — execute M2 in the existing Web thread, review its real reply, and complete final integration; 3070/4090 score rates and top-K quant recall remain unknown.

## Pass 38: authoritative lane-state synchronization
- Updated D/GOAL.md and D/CURSOR.md to reflect final-search saturation, the received/reviewed M1 run, and remaining M2/integration status. Added D/PARK.md with the explicit external-write authorization blocker and resume trigger; D/RESULT.md includes matching `Blocker:`/`Resume:` lines and still ends with `Next-difficulty`.
- No additional sources or research topics; R61-R63 remain the terminal three no-new-candidate search rounds. Native goal remains active; do not mark stop condition or completion until M2's actual reply and final handoff are done.

Next-difficulty: 4.0 — obtain authorization, run/review M2, then perform and verify final t64-teacher-score integration.

## Pass 39: blocked audit
- Re-read lane TASK/GOAL/CURSOR/RESULT/PARK and Agent Mail; no new authorization or mail. M2 and final integration require external writes that remain unauthorized.
- After the same blocker recurred for three consecutive goal turns, native goal status is `blocked`; objective remains unchanged. D/GOAL, D/CURSOR, D/RESULT and D/PARK record the reason and resume trigger. No new research topic or source added.

Next-difficulty: 4.0 — after explicit authorization, run/review M2 and complete the final integration handoff.

Changed: Updated M1_WEB_DRAFT.md and committed 34cc112d8 (63 insertions, 3 deletions; M1 only); six-engine evidence/ranking, upstream issue states, RTX3090 scorer report, verified API/CLI outlines, and source audit; this RESULT receipt remains uncommitted.
Verify: git -C /Volumes/NVM/AI_Coding_Projects/Tensor64 diff --check 34cc112d8^ 34cc112d8 -- docs/research_notes/lfm3_topk_serving/M1_WEB_DRAFT.md ; python3 -c 'from pathlib import Path; t=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/lfm3_topk_serving/M1_WEB_DRAFT.md").read_text(); assert all(x in t for x in ("6,896","max_new_tokens","prompt_logprob_token_ids")); print("PASS")' (checked: PASS).
Measured: This pass 0 GPU/model jobs, 0 utilization samples (GPU utilization N/A), and no new runtime milliseconds; prior W680 RTX3090/Q5_K_M top-32 6,896 scored tok/s is lead-reported, equivalent to 0.145012 ms/input-token amortized and 40.281 h/1B, without raw timing/utilization receipts.
Verdict: Windows-native llama.cpp scorer leads dynamic teacher top-K by practical evidence, not proven speed dominance; SGLang offers true no-generation HTTP top-K but has an open concurrency correctness bug; vLLM is strongest for supplied per-row candidate IDs but its documented scoring path generates one token; RTX3070/4090 score rates and top-K quantization overlap remain unmeasured.
Next: Recover the original W680 RTX3090 6,896 tok/s run JSON/CLI and model, tokenizer, corpus and build hashes, then audit exact row-alignment and throughput provenance before any authorized GPU experiments.
