# M1 independent Web review: LFM3-1.7B prefill-only teacher top-K
**Integration:** t64-teacher-score | **Checked:** 2026-11-17 PST | **Scope:** read-only research; zero GPU runs, zero cloud spend. **M1 addendum below supersedes older source counts, exact-card throughput absence, and the vLLM issue status.** This file is the M1 challenge, **not** a replacement for RESULT.md, FINALIZE_LOCAL_REVIEW.md, or the queued final Web pass.

## Verdict (conditional, not a performance ranking)

**Keep llama.cpp C API first for the Windows-native, teacher-selected *dynamic* per-prompt-position top-K prototype; do not claim a serving winner.** It has vendor-confirmed LFM3 GGUF support and an actual no-sampling/no-generation process API, but requires a custom per-row top-K reducer and careful control of full-vocabulary output/transfer. For Linux/WSL, **SGLang is the most literal zero-generation prompt-top-K HTTP path**, *if* normalized log probabilities are acceptable; its known mixed-batch cursor bug is an exclusion for unattended concurrent scoring until fixed and tested. **vLLM** is the strongest documented alternate for *raw* teacher-selected prompt top-K and separately for row-wise known-candidate scoring, but the documented generate path uses one generated token: its SamplingParams rejects max_tokens=0, and a score-order correctness fix is still open. No exact-card end-to-end scoring-throughput evidence justifies swapping these ranks on speed.

**Most decision-changing semantic correction:** "prompt top-K" is not automatically "next-token top-K after every supplied token." APIs for *prompt token* scores normally return the distributions that predict input tokens 1..T-1 (with token 0 lacking a prefix), not the distribution after the last input token. The original next-token output for position T-1 must be retrieved separately or by appending a deliberately chosen probe token and scoring that prompt token, then discarding the probe's prediction. The latter adds context and risks changing corpus semantics if not handled carefully. Sequence boundaries, BOS, exact tokenizer revision and convolutional state resets are part of correctness, not implementation polish.

### Evidence-bounded candidate matrix

| Path | Verified model/architectural support | Can score teacher's dynamic prompt top-K? | Strict zero-generation? | Deployment/ranking |
|---|---|---|---|---|
| **llama.cpp C API** | LiquidAI's LFM3 GGUF requires >=b11960; native C API exposes per-input logits flags and full-vocab rows | **Yes, custom C/C++ scorer:** select every desired prompt row, extract raw logits, compute top-K (no turnkey server endpoint established) | **Yes:** llama_process(DECODE) only, no sampler invocation | **#1 Windows-native prototype**; CUDA build/runtime and hybrid-state parity must be pinned/tested; Linux also viable |
| **SGLang** | Main-branch lfm3.py implements gated short conv plus global/sliding attention; code/vendor support, not exact-GPU acceptance | **Yes, API design:** return_logprob + logprob_start_len + top_logprobs_num, per-position **logprobs**, with optional flat transfer | **Yes:** scheduler explicitly recognizes max_new_tokens=0 when speculation off | **#1 Linux strict-zero-gen challenger**, but **not approved for concurrent scoring** pending issue #36938/PR #36939 regression; WSL needs compatibility test |
| **vLLM** | Current supported-model table explicitly lists Lfm3ForCausalLM | **Yes:** prompt_logprobs=K for *teacher-discovered* alternatives with logprobs-mode=raw_logits; additional returned ground-truth token must be handled | **No, for documented generate path:** max_tokens>=1; example uses 1 | **#2 Linux/WSL raw-logit challenger** after build/position/order checks. Native Windows not supported officially |
| **vLLM selected token IDs** | Same model support; v0.33 V2 gather path | **No, unless candidates supplied**; per-row IDs must be teacher-vocabulary IDs; can return [rows,K] raw logits under matching logprobs mode | **No:** documented example max_tokens=1 | Valuable special case for **teacher-vocabulary candidate rescoring**, not a substitute for finding the teacher's top-K |
| **HF Transformers + torch.compile/FlashAttention** | Official remote-code PyTorch model supports actual hybrid architecture; torch eager forward yields [B,T,V] logits | **Yes** through forward(...).logits and GPU torch.topk; this is a correct-form *oracle candidate*, not a proven fast/low-memory scorer | **Yes** if forward only | **Reference oracle**, then optimize selectively. FlashAttention speeds only attention portions; it does not implement gated short conv or guarantee a compatible fast end-to-end hybrid graph |
| **ExLlamaV3** | Upstream README explicitly lists Lfm3ForCausalLM; model conversion/quantization workflow exists | **Plausible custom forward scorer**, no supported turnkey all-position top-K contract found | Unknown for a turnkey API | R&D challenger after API/release-specific proof, not an integration leader; deployment/build effort remains |
| **TensorRT-LLM** | Main TensorRT-LLM supported-model matrix does **not** list LFM3 | No verified native LFM3 prompt top-K API | Unverified | Not a viable baseline; **TensorRT-Model-Connect** has a *different*, experimental LFM3 family text-generation recipe, not evidence of TRT-LLM prompt scoring |

Primary references: [LiquidAI model/config](https://huggingface.co/LiquidAI/LFM3-1.7B), [LiquidAI GGUF support and versions](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models/), [SGLang lfm3.py](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/lfm3.py), [SGLang sampling](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/sampling_params.mdx), [llama.cpp C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [ExLlamaV3](https://github.com/turboderp-org/exllamav3/blob/master/README.md), [TensorRT-LLM support matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md), [separate TRT-Model-Connect recipe](https://nvidia.github.io/TensorRT-Model-Connect/models-recipes/model-recipes/families/lfm3/).

## Critical correctness and API findings

1. **Model is not a plain decoder-only Transformer:** LiquidAI's config/model card gives 24 layers: 13 gated short convolutions, 5 sliding-window attention, 6 global attention, 128,000 vocab, conv cache width 7, sliding window 256. Do not conflate LFM3 with LFM2, LFM3-VL, generic MHA, or LFM3-D1; replaceable FlashAttention kernels are only one piece. Pin same checkpoint and implement explicit independent-sequence state clearing/positions when packing corpus documents. [Primary config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json).
2. **vLLM zero-generation claim fails a source-level check.** Current SamplingParams validation raises if max_tokens < 1; v0.33 teacher-score documentation specifies max_tokens=1. This may be practically small overhead, but is **not** a proven no-generation API. v0.33 per-row candidate IDs are a material correction to older RESULT.md text that says one common ID set per row. They can be different at each row. This path supplies neither the teacher's own top-K indices nor scores for the final next-token position of an unextended prompt. Docs also require the V2 model runner, candidates <= --max-logprobs, nonstreaming, no --kv-sharing-fast-prefill, and skip cache reads; the candidate API is not OpenAI-compatible (but /inference/v1/generate exposes it). [v0.33 teacher-scoring contract](https://docs.vllm.ai/en/v0.33.0/training/prompt_token_id_logprobs/); [SamplingParams source](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py); [output indexing](https://github.com/vllm-project/vllm/blob/main/vllm/outputs.py).
3. **vLLM can return raw prompt logits** through --logprobs-mode raw_logits with prompt_logprobs=K, unlike the default logprob scores; a regression adds prompt handling after earlier fixes. However [issue #42019](https://github.com/vllm-project/vllm/issues/42019) documents request-order effects and [fix PR #42245](https://github.com/vllm-project/vllm/pull/42245) is **open, unmerged** (GitHub primary API checked this pass, 2026-11-16 PST). Do not treat output as deterministic without a pinned-build, mixed-order/prefix-cache parity fixture. Prompt-logprobs also include the observed prompt token, so returned dictionary can have >K entries: **sort and take exact K**, don't just serialize the dictionary. [Engine logprobs-mode docs](https://docs.vllm.ai/en/latest/configuration/engine_args/).
4. **SGLang zero-gen is explicitly implemented:** scheduler is_prefill_only evaluates max_new_tokens==0 with speculation disabled; request code accepts return_logprob, logprob_start_len, top_logprobs_num, return_flat_raw_top_logprobs. The flat flag means raw **array serialization**, **not unnormalized model logits**. Normalized logprobs have the same top-K set and relative logit differences as logits (subject to numerical precision), but not the absolute logit offset. Issue #36938 reports silent wrong-request cursor slices after batch retraction, and its [fix PR #36939](https://github.com/sgl-project/sglang/pull/36939) is **open/unmerged** (primary GitHub API checked). A separate older issue #34719 shows mixed-batch selected-ID logprob type errors; failure cases must include concurrent heterogeneous lengths. [SGLang IO struct](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/io_struct.py), [scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py), [bug](https://github.com/sgl-project/sglang/issues/36938), [older failure](https://github.com/sgl-project/sglang/issues/34719).
5. **llama.cpp current API has shifted:** older llama_batch/llama_decode are explicitly **deprecated** in favor of llama_batch_ext and llama_process. Verified current header functions: llama_batch_ext_init/add_token/set_pos/set_output_logits, llama_process(LLAMA_PROCESS_TYPE_DECODE), llama_get_logits_ith. The new batch API says get_logits for batch_ext is TODO, while legacy context-level get_logits_ith still exists; its compatibility/mapping after llama_process is a **smoke-test item**, not a tested recipe. Each requested output row implies a 128K-vocabulary projection and potentially host-visible logits. [Header](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/include/llama.h).
6. **If Tensor64's student vocabulary differs from LFM3's 128K vocabulary, vLLM selected-token scoring cannot take student IDs directly.** A cross-tokenizer sequence mapping may require multiple teacher steps; candidate-ID scoring is helpful only when IDs are already **teacher** token IDs. This is a contract question for t64-teacher-score, not a claim of tokenizer identity.

## Exact request/API outlines, status-labeled

### A. llama.cpp offline scorer (source-verified symbols; algorithm **not** GPU-validated)

Pin llama.cpp >=b11960 and matching LiquidAI GGUF revision. For each independent sequence use correct BOS policy and token/position offsets; reset hybrid conv/attention state between documents. For chunks fitting chosen n_batch, n_ubatch and n_outputs_max, use conceptual C API calls:

~~~cpp
// PSEUDOCODE, not a built/run program:
llama_batch_ext *b = llama_batch_ext_init(ctx);
for (int p = 0; p < token_count; ++p) {
    int i = llama_batch_ext_add_token(b, seq_id, token_ids[p]);
    llama_pos pos = /* document-local position p */;
    llama_batch_ext_set_pos(b, i, &pos);
    llama_batch_ext_set_output_logits(b, i, true);
}
int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
// Check status and output-index mapping in pinned build.
for (int i = 0; i < token_count; ++i) {
    float *logits = llama_get_logits_ith(ctx, i);
    // Stable top_K(logits[0..n_vocab)) and output (document, position, IDs, values).
}
// Retrieve before next process call invalidates the buffers; free batch.
~~~

No sampling or generated output. Row i represents p(next_id | input_ids[:i+1]); for a token being predicted inside a segment use row i-1. Token 0 needs a defined BOS/context. **Must not blindly concatenate documents**, because recurrent conv/attention state can leak between examples even if token positions reset. If zero-copy/GPU top-K isn't exposed, measure repeated full-row CPU transfer and output projection. The server's --top-k is only a generation sampler control, **not** this scorer.

A reproducible *backbone-only* (not scoring) prefill baseline command, to be run later on each card with pinned commit/quant:

~~~sh
llama-bench -m /path/to/LFM3-1.7B-Q8_0.gguf -p 512 -n 128 -r 5 -ngl 99 -fa on
~~~

Do not present its pp512 results as end-to-end teacher-score tokens/s. [llama API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [LiquidAI GGUF card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF).

### B. SGLang /generate strict zero-generation (source-verified request fields; response shape and LFM3 concurrent correctness **not** GPU-validated)

~~~json
{
  "input_ids": [124894, 101, 102, 103],
  "sampling_params": {"max_new_tokens": 0},
  "return_logprob": true,
  "logprob_start_len": 0,
  "top_logprobs_num": 32,
  "return_flat_raw_top_logprobs": true,
  "return_text_in_logprobs": false
}
~~~

Send POST /generate with Content-Type: application/json to a **locally launched, pinned** SGLang server. The interior numeric token IDs 101..103 are **illustrative**, not a valid corpus tokenization recipe; 124894 is the model config's BOS. Obtain returned input-top-logprob IDs/values and check positional count/offset; the first input token has no scored preceding prefix and the distribution after the last input token is not automatically included. The flat response keys, dtype, null rows and ordering are adapter-fixture requirements. Disable speculative decoding for this path. A reported unmerged bug can silently corrupt attribution, so **do not start the production corpus until corrected and stress-tested**. [Sampling params](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/sampling_params.mdx), [IO source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/io_struct.py), [prefill-only predicate](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py).

### C. vLLM teacher-selected prompt top-K (verified parameter names; not zero-generation)

~~~python
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

# EngineArgs config is passed through LLM(**kwargs); the cap must cover K.
llm = LLM(model="LiquidAI/LFM3-1.7B", logprobs_mode="raw_logits", max_logprobs=K)
# Equivalent serve flags: --logprobs-mode raw_logits --max-logprobs K
result = llm.generate(
    TokensPrompt(prompt_token_ids=teacher_token_ids),
    SamplingParams(max_tokens=1, prompt_logprobs=K, prompt_logprob_start=0),
)
rows = result[0].prompt_logprobs  # check per-position mapping; discard generated token
~~~

The LLM constructor forwards these kwargs to documented EngineArgs (source checked); pin the actual build and engine settings. Current vLLM API requires >=1 sampled token; do not call this "prefill-only" without qualification. Per-input prompt row i scores token i from preceding prefix; the final post-prompt next-token distribution needs separate design. For known teacher-token candidate IDs instead, the published v0.33 exact pattern is:

~~~python
out = llm.generate(
    TokensPrompt(prompt_token_ids=prefix_ids + response_ids),
    SamplingParams(
        max_tokens=1,
        prompt_logprob_token_ids=teacher_candidate_ids,  # [len(response_ids), K]
        prompt_logprob_start=len(prefix_ids)-1,
    ),
)
scores = out[0].prompt_token_id_logprobs
# scores[i,j] corresponds to teacher candidate j predicting response_ids[i].
~~~

The second path scores *specified* candidates, never discovers the teacher's dynamic top-K; it uses row-specific IDs. [vLLM teacher-score docs](https://docs.vllm.ai/en/v0.33.0/training/prompt_token_id_logprobs/), [parameters](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/).

### D. Transformers reference oracle (no generation; high-memory)

Load the official model via AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True) and tokenizer from the same revision, no sampling. For a small token segment with model.eval() and torch.inference_mode(), gather logits = model(input_ids, use_cache=False).logits, then torch.topk(logits, K, dim=-1) **on GPU**. Compare row t with teacher continuation after token t, and row t-1 against actual token t. This **does materialize** full [B,T,128000] logits in the straightforward path. No assertion that torch.compile or FlashAttention alone makes this production-grade. [Official HF model card](https://huggingface.co/LiquidAI/LFM3-1.7B).

## Throughput: measured vs reported vs unavailable

| GPU | Best found exact-model evidence | What it actually establishes | **Measured all-position dynamic top-K score throughput** |
|---|---|---|---|
| RTX 3090 24GB | **6,896 scored tokens/s** at Q5_K_M, top-32, 2,000 D640-mix docs, reported by the integration lead on W680 (S210); separate ~21.7K ordinary-prefill author claim | Scorer code and reported workload exist, but raw invocation, repeated timing logs, hardware utilization and parity receipts are absent; ordinary prefill is not comparable | **Reported 6,896 tok/s, not independently reproducible** |
| RTX 3070 8GB | No comparable measured LFM3 prefill result found in checked corpus; hardware fit estimates aren't benchmarks | Need direct test, especially VRAM and projection overhead | **Unknown** |
| RTX 4090 24GB | No comparable measured LFM3 prefill result found in checked corpus; same-model estimates are modeled decode/fit, not prefill | Linux candidate without a defensible speed projection | **Unknown** |
| Context, **not target SKU** | User-submitted 3090 Ti / llama.cpp / Q8_0 / pp512 / FA-on: 20,648.61 prompt tokens/s | Different SKU, vanilla backbone, uncontrolled report, not score extraction | **Not transferable** |

[RTX3090 source-linked secondary index](https://raytone-lab.github.io/awesome-local-inference-recipes/hw/rtx-3090.html); [3090 Ti measurement registry](https://llamaperf.com/report/fab12169-3ebb-4254-8a47-1cb808cc9099); [official model card (different edge devices)](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/README.md). A current llama.cpp PR documents 5090 Windows/CUDA BF16 pp512 results, **also a different card and not top-K scoring**: [PR #31419](https://github.com/ggml-org/llama.cpp/pull/31419).

**The missing metric is not just vanilla pp tokens/s:** end-to-end score rows/s must include tokenization, model prefill, full output projection, top-K kernel/reduction, synchronization, host transfer, disk writer and batching boundary overhead; report both corpus-input token throughput and actually scored-row throughput. For the 128K vocab, a 4,096-position float32 full-vocab logits block is **2,097,152,000 bytes (1.9531 GiB)**, while 32 × (int32 token ID + float32 value) per row is **1,048,576 bytes (1 MiB)**, a 2,000:1 reduction in output bytes. These are **buffer-size calculations**, not claimed peak GPU memory or transfer bandwidth. This is why taking all logits to Python/CPU can erase an impressive pp512 benchmark. Keep top-K on device if possible, chunk aggressively, and measure both actual projected and returned rows.

## Quantization: top-1 agreement is not top-K-set fidelity

The published secondary QuantDiff same-model comparison gives Q8_0 mean KLD 0.0012 / same-top-1 98.3%, Q6_K KLD 0.0106 / top-1 95.1%, Q4_K_M KLD 0.0995 / top-1 85.1%. Its PP rates are **Apple M2 Pro**, not NVIDIA. **No source in this corpus reports LFM3 per-position top-K-set overlap/recall against BF16**, and these KLD/top-1 values cannot supply it. Also distinguish LiquidAI's **QAD-trained Q4_0 checkpoint** from a straightforward quantization of identical BF16 weights; a quantized *different trained checkpoint* is not a pure quantization ablation. [QuantDiff method/results](https://www.quantdiff.com/models/lfm3-1.7b/); [official QAD Q4_0 note](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF).

Next quant acceptance fixture, on representative *real corpus* and pinned same-token IDs/weights/context: BF16 teacher reference vs GGUF F16 bridge vs Q8_0, Q6_K, Q4_K_M (and QAD separately). For K in {8,16,32,64} or the integration's actual K: **recall@K = |TopK_BF16 ∩ TopK_quant| / K**, rank-weighted overlap, top-K boundary margin (logit K minus K+1), per-ID log-probability/relative-logit error, cumulative reference top-K mass, and candidate-hit recall for distillation. Report mean/p50/p95/p99/worst and document/context stratification, with an explicit stable-tie policy. Sample across languages, long-context positions and small-margin positions. Match BOS, normalization, tokenizer revision, sliding/conv state resets, quantized KV/activation and prompts; cross-engine BF16-vs-F16 numerical drift is **separate** from quant-weight drift. Do not select Q4 because accuracy benchmarks tie, or Q8 because top-1 is 98.3%, absent actual teacher-top-K acceptance.

## OS/host practicality

- **W680 Windows RTX 3090/3070:** llama.cpp native Windows + CUDA is the lowest integration burden, conditional on loading the correct CUDA build; the LiquidAI GGUF page documents Windows paths but its winget command alone does not prove GPU acceleration. RTX3070 8GB can fit the model weights (official GGUF Q8 1.85GB, BF16 3.47GB), but **usable 8GB scoring batch/attention/output memory has not been measured**.
- **WSL2 Linux on Windows:** vLLM explicitly documents WSL as the Windows workaround; its current GPU requirements list Linux and compute capability >=7.5. Treat CUDA/WSL drivers, pinned framework and hybrid kernels as acceptance tests, not guarantees. SGLang's recommended CUDA deployment is Linux; WSL support for this LFM3 plus scoring combination is unverified.
- **Possible native Linux RTX4090:** Linux vLLM/SGLang are operational contenders. Neither has an exact same-model all-position score rate. TensorRT-Model-Connect has experimental separate Linux-oriented LFM3 text generation but no corroborated teacher scoring contract.
- **Other correctness issue:** model license is **Liquid LFM Open License v1.0**, not MIT/Apache; check use/redistribution obligations before publishing derived top-K corpus. Engine licenses and the model license are distinct.

[LiquidAI model/model-license link](https://huggingface.co/LiquidAI/LFM3-1.7B), [GGUF Windows instructions](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [vLLM GPU/OS requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/), [TRT-Model-Connect model family](https://nvidia.github.io/TensorRT-Model-Connect/models-recipes/model-recipes/families/lfm3/).

## M1 consistency audit and next-pass decision gates

Audited the requested CURSOR/RESULT/SOURCES/SEARCHES and S01-S19 inventory on Mac Pro via Remote Desktop Commander; inspected CURSOR/RESULT, full TSV inventories and S01-S07 plus S12-S19 (S08-S11 **do not exist**). **GOAL.md is absent at the lane root**, but archived D_GOAL.before-pass39.md and briefs/DRAFT_BRIEF.md preserve the relevant objective; do not invent a live GOAL.md. Latest read-only TSV audit: **235 SOURCES.tsv rows, 183 unique URL/source identifiers (52 duplicate rows), 295 distinct SEARCHES.tsv rows, 227 numeric S-note files, zero SEARCHES source-ID references to missing notes, and all checked S01-S19 page URLs represented in SOURCES.tsv**. All existing S01-S19 URLs match at least one TSV row. The RESULT.md text contains both an obsolete "one candidate-ID set shared across rows" claim and a later v0.33 correction accepting different IDs per row: **newer v0.33 primary documentation controls**. Source notes S01-S19 summarize upstream passages rather than storing all verbatim pages; links were independently reopened. No local GPU process or generated measurement was started. Existing RESULT/CURSOR/finalize outputs were not modified.

**Ranked questions for t64-teacher-score / next pass (must be resolved before production corpus):**
1. **Output contract/semantics:** teacher-vocab dynamic top-K or known candidate scores? Exact K, raw logits vs logprobs, include terminal post-input prediction or only predictions of observed input tokens? Corpus/tokenizer boundary/BOS policy? The 16K Tensor64 student vocabulary must never be assumed interchangeable with the 128K LFM3 teacher ID space.
2. **Correctness gate:** pinned GGUF/Transformers reference parity on a tiny deterministic sequence and zero-generation alignment across first/interior/final positions; no conv-state/document leakage; sequence packing, chunked prefill, prefix cache, request reorder and mixed-batch retraction fixtures. SGLang PR #36939 and vLLM PR #42245 are still open, so no unguarded concurrent teacher scoring.
3. **Actual performance gate:** same benchmark corpus samples and exact scoring K on RTX3090, RTX3070, and (if available) RTX4090 under Windows native vs WSL/Linux. Record pinned SHAs, quant, FA/kernel config, context lengths (512/2K/8K/32K), batch/concurrency, warmup, repetitions, per-step wall time, GPU VRAM/high-water and scored rows/s. Do not extrapolate from 3090 Ti or modeled GPU pages.
4. **Fidelity gate:** BF16-vs-F16 and quant top-K recall/rank/logprob stratifications on real teacher corpus. Only then choose between Q8/Q6/Q4/QAD for cost reduction.
5. **Operational gate:** explicit resume receipt with immutable file IDs, output dtype/shape/row offsets, document ID, source checksum and pinned model/tokenizer/build hash, crash-safe restart without duplicate scored rows; separate host ownership/fleet admission if jobs are later authorized.

**Recommendation to integrating seat:** implement only a tiny, source-pinned correctness adapter first (prefer llama.cpp native Windows), retain a BF16 Transformers oracle, keep SGLang/vLLM conditional, and defer throughput/quant winner claims. The target of this M1 pass is critique and evidence, **not** launching any of those jobs.

## 2026-11-17 M1 on-host re-audit and independent ranking challenge

This addendum supersedes older snapshot counts, the pre-pass-36 assertion that the RTX3090 has no direct scorer measurement, and the old status of vLLM issue #42019. It does **not** claim to be M2 or close the original research goal. Read-only Mac Pro source checks and current GitHub API/page checks were used; **zero GPUs, model servers, cloud jobs, or remote deployments were run**.

### Decision in two different output contracts

**Teacher-selected, dynamic top-32 at every input position:** (1) **existing Windows-native llama.cpp scorer** is the least-risk *engineering starting point*, because it already runs the hybrid GGUF model and has one first-party integration-lead throughput report; (2) **SGLang /generate** is the strongest literal HTTP *no-generated-token* candidate for Linux/WSL when normalized log-probabilities suffice, but must be **quarantined from concurrent production** until prompt-logprob cursor correctness is established; (3) **vLLM** is the best documented *raw_logits prompt top-K alternative*, but its published generation path requires one output token and it has outstanding score-invariance concerns; (4) **Transformers eager forward** is the correctness oracle; (5) **ExLlamaV3** is a custom-adapter exploration; (6) **TensorRT-LLM** is excluded as a currently unverified LFM3 native scorer. This is an interface/deployment ordering, **not** a measured cross-engine performance ranking. Primary: [LiquidAI config and model use](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json), [vLLM native-model table](https://docs.vllm.ai/en/latest/models/supported_models/), [SGLang model implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm3.py), [llama.cpp C header](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [ExLlamaV3 support list](https://github.com/turboderp-org/exllamav3/blob/master/README.md), [TensorRT-LLM matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md).

**Known per-row teacher-vocabulary candidates**, a distinct contract: put vLLM V2 prompt_logprob_token_ids first. Its published teacher-scoring interface accepts a different list of candidate IDs for each prompt row, gathers on GPU, returns a row-major float32 [rows,K] matrix, and exposes an HTTP /inference/v1/generate path. It **cannot find the teacher's top-K** without those IDs. Do not pass 16K student-token IDs directly into an LFM3 teacher with a 128K vocabulary. Primary: [vLLM teacher-scoring spec](https://docs.vllm.ai/en/latest/training/prompt_token_id_logprobs/), [output alignment](https://docs.vllm.ai/en/latest/api/vllm/outputs/).

### Changes to confidence from the live source/implementation inspection

1. **An actual target-card scorer report now exists.** Internal [S210](sources/S210.md) reproduces the integration lead's W680 RTX3090 LFM3-1.7B Q5_K_M top-32 score result of **6,896 corpus-input tokens/s over 2,000 D640-mix documents**. The arithmetic is **0.145012 ms per input token amortized** and **40.281 h per billion input tokens**. Neither is a per-kernel latency measurement. Underlying run JSON, full command, seeds/repeats, scored-row count, GPU-utilization samples, and exact build/checkpoint/corpus SHAs are missing; **GPU utilization = unmeasured**. The older ~21.7K RTX3090 item is one method-poor vanilla-prefill author report, not a faster implementation of the same scorer. The RTX3090 Ti Q8_0 pp512 20,648.61 tok/s, adjacent RTX4070 Q4_0 prompt runs, and RTX5090 NVFP4 runs do not establish rates for this pipeline on 3070, 3090, or 4090. [First-party model card benchmarks are on different devices](https://huggingface.co/LiquidAI/LFM3-1.7B); [3090 source-linked index](https://raytone-lab.github.io/awesome-local-inference-recipes/hw/rtx-3090.html); [S220](sources/S220.md).
2. **The landed scorer is better evidenced, but has an actionable bottleneck hypothesis.** Read-only code inspection of experiments/g2b_sft_design/posttrain/llama_prefill_topk.py (current tracked history includes a92ec53f, ab4fbe20 and ae4bffd0e) confirms legacy llama_decode with every token's logits flag set, explicit independent sequence IDs and positions, and logsumexp/topk. It obtains *host-visible float32 logits* through llama_get_logits_ith, creates a NumPy ctypes view, then copies chosen full-vocabulary rows to Torch via torch.from_numpy(...).to(dev) before reducing; thus “GPU Torch top-K” does **not** imply fused on-device projection/reduction or no PCIe/host staging. Async top-K optionally makes an additional CPU copy of the logits. For 4,096 scored rows and 128K vocab, one float32 block is **1.953125 GiB**; K=32 IDs plus float32 values are **1 MiB** (2,000:1 reduction in emitted bytes). Source: [llama.cpp logits pointers and indexing](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [implementation row mapping](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp), [S231](sources/S231.md). This is a bandwidth/memory-risk calculation, **not** a speed estimate.
3. **Do not confuse the modern upstream C API with the pinned production script.** Upstream now publishes llama_batch_ext_init/add_token/set_pos/set_output_logits plus llama_process(LLAMA_PROCESS_TYPE_DECODE), and still publishes llama_get_logits_ith. The local scorer uses the older llama_batch_init + llama_decode. Both describe a no-sampling process path, but mixing calls/struct layout from different revisions is unsafe without a smoke check. [llama.cpp upstream header](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), [upstream API migration discussion](https://github.com/ggml-org/llama.cpp/discussions/30050). Source inspect does not prove pin/version compatibility or numerical parity.
4. **vLLM issue state changed, not the correctness requirement.** [Issue #42019](https://github.com/vllm-project/vllm/issues/42019) was **closed as not planned by inactivity on 2026-11-14**; [fix PR #42245](https://github.com/vllm-project/vllm/pull/42245) remained **open and unmerged** in the current upstream API check. Closing a stale issue does **not** resolve it. Further, the proposed zero-fill is explicitly a placeholder for cache-hit output rows rather than recovered scores; a maintainer reported June 2026 order-dependent differences even with prefix caching off in one repro. Pin a concrete build and assert identical per-row values across order, batch, and cache modes; do not simply assume a CLI switch makes scoring invariant. vLLM supports raw_logits, but documented SamplingParams still uses max_tokens=1 for this pattern. [Engine configuration](https://docs.vllm.ai/en/stable/configuration/engine_args/), [teacher API](https://docs.vllm.ai/en/latest/training/prompt_token_id_logprobs/).
5. **SGLang supports zero-generation by scheduler design but is not yet a trusted concurrent scorer.** [Issue #36938](https://github.com/sgl-project/sglang/issues/36938) and [fix PR #36939](https://github.com/sgl-project/sglang/pull/36939) were **open/unmerged** in the live upstream API check. The defect silently attributes flat input-logprob slices to the wrong request when a previous request was retracted/finished. [SGLang io_struct.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/io_struct.py) exposes return_flat_raw_top_logprobs, but “raw” denotes flat return **serialization**, *not raw unnormalized logits*. A separate [LFM3 family support PR #46858](https://github.com/sgl-project/sglang/pull/46858) was merged on **2026-11-16**; that is not proof older tagged installs implement the same model/response semantics. Model-class presence proves architecture code exists, **not** a passing GPU/no-gen score run on the requested host.
6. **A supported-model table is not a versioned correctness or throughput test.** In particular, vLLM's [LFM3 proposal #64959](https://github.com/vllm-project/vllm/pull/64959) was closed unmerged on 2026-11-05 even though the newer supported-model table and official LiquidAI model card now advertise support. This is not an argument that LFM3 is unsupported. It is a warning that a “current main” capability must be reconciled to the actual installed release/commit and the full **13-convolution / 5-sliding-attention / 6-global-attention** execution graph. Merely having FlashAttention on the attention layers does not make an efficient complete torch.compile/FlashAttention hybrid scorer. [Model architecture config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json).

### Precise API and scorer outlines (source-verified fields; not measured invocations)

**SGLang /generate**, strict zero-generated-token request as documented/implemented, with input IDs produced from the pinned LFM3 tokenizer:

    POST http://<local-host>:<port>/generate
    Content-Type: application/json
    {
      "input_ids": [<BOS>, <token1>, <token2>],
      "sampling_params": {"max_new_tokens": 0},
      "return_logprob": true,
      "logprob_start_len": 0,
      "top_logprobs_num": 32,
      "return_flat_raw_top_logprobs": true,
      "return_text_in_logprobs": false
    }

These are the upstream field names; **response shape/null rows, exact input-logprob offsets and final post-prompt distribution are not yet proven by an LFM3 adapter fixture**, so this is a request outline, not a production-ready command. First prefix prediction needs BOS. Prompt input-token score i predicts **the observed input token i from the preceding prefix**, whereas llama.cpp decode output after input row i scores **the next token after row i**. For the prompt-only returned array, the distribution *after the final supplied token* is normally **not included**; do not silently drop it from all-row scoring or leak across independent documents. [SGLang parameters](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/sampling_params.mdx), [request representation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/io_struct.py), [scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py).

**Local llama.cpp Python scorer**, source-verified actual CLI switches, *illustrative values only, **not** the missing 6,896 tok/s benchmark invocation*:

    python experiments/g2b_sft_design/posttrain/llama_prefill_topk.py \
      --lib "<path-to-CUDA-llama.dll>" --model "<LFM3-Q5_K_M.gguf>" \
      --docs "<corpus.jsonl>" --out "<top32.bin>" \
      --topk 32 --max-len 2048 --n-batch 2048 --n-ubatch 2048 \
      --docs-per-decode 1 --topk-device cuda --topk-chunk-tokens 128 \
      --format bin --logprob-f32

The source defaults to **float16 output log-probs** unless --logprob-f32 is selected; parity tests should use the latter. Avoid labeling any particular set of illustrative batch flags as the lead's measured configuration. A true high-volume serving comparison must separately capture ingest/tokenization, hybrid prefill, full-vocab output projection, full logits staging to CPU, CPU→GPU logit copy, top-K/logsumexp, GPU→CPU K-result copy, and writer time. Capture a same-model/same-doc CUDA/Windows vs WSL/Linux run only after GPU authorization.

**vLLM**: the exact [documented Python request](https://docs.vllm.ai/en/latest/training/prompt_token_id_logprobs/) takes TokensPrompt(prompt_token_ids=prompt_ids+response_ids), SamplingParams(max_tokens=1, prompt_logprob_token_ids=per_row_teacher_vocab_ids, prompt_logprob_start=len(prompt_ids)-1), max_logprobs at least K, and a chosen logprobs_mode. It returns a [len(response_ids),K] matrix, row i predicting response_ids[i], *not* arbitrary teacher-selected top-K discovery. For teacher-chosen dynamic K use prompt_logprobs=K with raw_logits, retain the extra observed-token entry if supplied but explicitly select exactly K by score, and validate the terminal distribution from generated-token logprobs separately if required. The JSON/HTTP selected-ID interface is /inference/v1/generate, not the OpenAI-compatible scoring endpoint, and uses base64 NPY serialization. This path **generates one token**, so it fails the literal zero-generation requirement.

### Most decision-changing open evidence and stop lines for M2

- **First** obtain the original RTX3090 **6,896 tok/s receipt**: exact executable/binary SHA, model/quant SHA, corpus revision/token count and scored-row count, input lengths/packing, batch/ubatch, concurrency, topk-device, logprob output dtype, warmups/repeats, GPU utilization and VRAM, and elapsed time by stage. This would turn the only target-card scored-rate assertion into an auditable benchmark and identify where to optimize.
- **Second** pin model/tokenizer and make a tiny first/interior/last token oracle fixture with actual LFM3 BF16 logits; verify BOS, document reset, independent conv state, short/sliding/global attention, prompt-row offset, final next-token logits, chunking, mixed-length batch/reorder, and exact K tie handling for the llama.cpp scorer, SGLang and vLLM. Without parity, a fast top-K scorer may silently train the wrong targets.
- **Third** measure **top-K set overlap** on representative teacher corpus against BF16/F16, not top-1 or KL alone: recall@K for K=8/16/32/64, rank-weighted recall, logprob/relative-logit error, K/K+1 boundary margins and mass, worst/p95/p99 by language/context and long-run conv-state position. Compare BF16→F16 cross-engine drift separately from Q8/Q6/Q5/Q4 weight drift; distinguish QAD-trained Q4_0 from weight-only quantization of the same checkpoint. [QuantDiff's LFM3 top-1/KLD comparisons](https://www.quantdiff.com/models/lfm3-1.7b/) and [LFM3 GGUF QAD description](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) **do not** supply top-K-set recall.
- **Fourth** establish strict prefill-only SGLang response shape on a fixed post-merge build and regression for #36938's skipped-request cursor path; for vLLM require row-score invariance and explicit one-token overhead. Only then would an HTTP engine displace the working Windows-native scorer for corpus processing.
- **Fifth** only when allowed, run the **identical end-to-end top-32 scoring contract** on RTX3070 8GB Windows/WSL, RTX3090 Windows/WSL and RTX4090 Linux. Record token and scored-row rates, p50/p95, total ms, utilization and peak VRAM. No same-contract throughput or top-K recall claims for RTX3070/RTX4090 are warranted today; model weight fit alone does not guarantee the 3070 can hold all-position projection/logit scratch.

**Consistency check:** on-host Python read-only scan counted 235 source rows, 183 distinct URL/source identifiers, 52 duplicates, 295 unique search rows, and 227 numeric S-note files. All SEARCHES S-ID references resolve to existing notes; S08-S11 and root GOAL.md are absent, but archived D_GOAL.before-pass39.md exists. Source notes S01-S07 and S12-S19 match URLs recorded in the TSV. The upstream PR states above were fetched read-only from GitHub API; they may change later. The current RESULT.md retains the broader original lane's pass-39 and M2/handoff state, which M1 does not supersede.
