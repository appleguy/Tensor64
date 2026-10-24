# Community speed and evaluation evidence: wide current-model field

**Checked 2026-10-24.** `R-C` = **REPORTED-COMMUNITY**; `R-V` = **REPORTED-VENDOR**; `A` = **ANALYTIC**; `H` = **HYPOTHESIS**; `NF` = not found. PP/gen = prompt-processing/generation tokens/s. Source IDs record tester, date, hardware, software, quant and protocol; many artifacts don't establish Base vs instruct. Comparisons require matched context, runtime, quant and speculation.

Companion model/teacher survey: [benchmark note](2026-10-24_teacher_benchmarks_web_luna_v1.md); this report focuses on community speed, local fit and evaluation evidence.

## Target-model speed and one-card fit

Atomic speed is `pp4096/tg128`; VRAM is a separate 32K allocation. Reserve means observed allocation leaves ≥1,536MiB of ~24,564–24,576MiB. Speed is not at 32K.

| Model | RTX 3090 PP / gen | RTX 4090 PP / gen | Apple M-series PP / gen | 24GB card, ≥1.5GB spare? |
|---|---|---|---|---|
| Qwen3.5-35B-A3B | **2,310 / 98.45** at depth 1K; **2,193 / 96.44** at 4K; **2,081 / 94.22** at 10K, MXFP4_MOE [R-C,S1] | NF | M5 Max: **2,798** at 4K; gen-512 **138.3 MLX / 91.0 llama.cpp**, separate tracks [R-C,S7] | **Yes in S1:** measured memory snapshot 16,609 MiB (7,967 MiB free). [R-C,S1] |
| Qwen3.6-35B-A3B | **PP NF**; gen **115.7 plain / 146.2 DFlash n=2**, UD-Q4_K_XL; O2 one-run paired result is +26.3%, but 12 repeated invocations span +17.3–26.7% [R-C,S4]. NInfer C1 **162.7 aggregate** at one active request [R-C,S5]. | NF single 4090 | M2 Max 32GB Llamaperf plain 4-bit median **671 PP / 39.3 gen** (1/2 reports; engine/context NF) [R-C,S45] | NInfer C1: **22,427 MiB** (2,149 MiB free), so measured profile clears threshold; higher concurrency does not. Quant is NF in NInfer; not a stock llama.cpp fit claim. [R-C,S5] |
| Qwen3.8-27B | **1,296 / 41.8** Atomic [R-C,S2]; separate b10871 Q4_K_M run at 8K depth **1,213 / 37.1** [R-C,S3]; Llamaperf plain 4-bit RTX3090 median **561 PP / 37.4 gen** (2/4 reports; pooled contexts/setups) [R-C,S44]; single-card patched vLLM W4A16/MTP3/FP8-KV **~126 gen**, **649 PP at 179.2K** [R-C,S36] | **3,004 / 48.5** Atomic [R-C,S2b]; separate b10871 Q4_K_M run at 8K depth **2,829 / 42.9** [R-C,S3] | M4 Max: **273.7** separate 4K prefill; gen **53.3 prose / 72.1 code** [R-C,S6] | **Yes for tested Q4:** at 32K, **18,080 MiB (3090)** / **18,222 MiB (4090)**, leaving 6,496 / 6,342 MiB. [R-C,S2/S2b] |
| Qwen3.8-Flash-Next | NF | **PP 104.5 / 113.4** at 512/2,048 with no expert slots, **119.1 / 112.9** with 32 slots; gen **11.55 baseline → 21.21** with 64 slots, all experts CPU-offloaded, Q3_K_XL experimental branch [R-C,S38] | NF | **No full-weight 24GB fit.** Paper specifies 125B core plus 51B n-gram tables; even 2-bit core weights alone are >24GB before scales/KV. Partial CPU-offload serving was measured on 4090, but is not full GPU residency. [A,S14; R-C,S38] |
| Nemotron-3.5-Lightning-30B-A3B | **4,239 / 193.7**, AD-IQ4_NL [R-C,S2] | **9,613 / 224.7**, AD-IQ4_NL [R-C,S2b] | NF | **Yes for tested IQ4_NL:** 18,342 / 18,484 MiB at 32K; leaves 6,234 / 6,080 MiB. [R-C,S2/S2b] |
| Nemotron-3 Nano 30B-A3B | NF | NF | M4 Max: llama.cpp **1,212.8 / 86.2**; MLX gen **159.7** [R-C,S8] | No measured 3090/4090 profile. Apple MLX uses 17.8GB unified memory; not evidence of GPU-card spare. [R-C,S8] |
| Nemotron-3 Nano 4B | NF | NF | M4 Max: llama.cpp **1,308.8 / 88.4**; MLX gen **176.8** [R-C,S8] | No measured 3090/4090 allocation. The 2.84GB Q4_K_M artifact suggests ample room, but reserve is **A**, not tested. [A,S8] |
| Gemma-4-26B-A4B | **4,506 / 159.8**, Q4_K_M [R-C,S2] | **9,970 / 194.1**, Q4_K_M [R-C,S2b] | NF | **Yes:** 17,430 / 17,572 MiB at 32K; leaves 7,146 / 6,992 MiB. [R-C,S2/S2b] |
| Ling-3.0-Flash | NF | NF | NF | **No at practical full-weight quant:** 124B implies ~62GB at 4-bit before overhead [A,S30]; no one-24GB full-model run found. GB10 community recipe: gen **38.7** official INT4 + MTP, **35.2** community Q5_K_M; PP NF. [R-C,S12] |
| Granite 4.1 (variant unspecified) | NF | NF | NF | **NF**: version/size ambiguous; no matching measured artifact with ≥1.5GB reserve found. |
| OLMo-Hybrid-7B | NF | NF | NF | **A-likely yes at Q4**, from 7B size only; community GPU allocation not found. |
| Qwen3.5-9B | NF as an isolated model-specific run in the opened matched-card sources | Q4_K_M **8,881 / 123**; F16 **7,589 / 212** [R-C,S9] | M5 Max Q4_K_M: **1,844** at 4K; gen-512 **102.4 MLX / 75.4 llama.cpp** [R-C,S7] | Q4 demonstrably loaded on 24GB 4090, but peak VRAM not reported; ≥1.5GB reserve **NF**. [R-C,S9] |

## Community quality and quantization

| Scope | Community-reported result | Interpretation / boundary |
|---|---|---|
| Qwen3.5-9B quant ladder [S9] | RTX4090, llama.cpp b10031: F16/Q4_K_M/Q3_K_M English PPL **8.011/8.111/9.045**; TMMLU+ **68.8/68.4/63.0%**. Q8 gen **85** vs F16 **212 tok/s**. [R-C] | Same-checkpoint, stage not established as Base; PPL is next-token likelihood, not assistant quality. Q8 reversal is backend-specific. |
| Qwen3.5-35B-A3B Q4 sweep [S10] | WikiText-2, ctx512, KLD vs BF16 logits: AesSedai Q4_K_M **0.010214**; new/older UD-Q4_K_XL **0.014149/0.052439**. [R-C] | User: ik_llama.cpp b4299, Windows11/CUDA13.1, RTX3060 12GB; exact checkpoint stage unspecified. |
| Qwen3.6-35B-A3B [S11] | WikiText document-split PPL Q4_K_M/Q6_K/Q8_0 **5.8936/5.8479/5.8444**; small HumanEval/MBPP/GSM8K scores also reported. [R-C] | Community lab; hardware/software NF, stage/task protocol differ from lm-eval/EvalPlus. Exploratory only. |
| Qwen3.8-27B [S3] | WikiText-2 PPL BF16/Q4_K_M/Q5_K_M/Q2_K **6.783/6.815/6.821/8.455**; Q4 +0.47%, KLD0.023. [R-C] | Same-revision GREZA quant sweep; RTX3090/4090, llama.cpp b10871; quality corpus protocol described separately. |
| Exact Base results: lm-eval, LiveBench, IFEval, EvalPlus, C4 | **NF** for community-run common-protocol target results; C4 PPL also NF. | OLMo-Hybrid paper's Base results are developer-run [R-V,S28]. |
| Exception: Qwen3.6 EvalPlus [S17] | HumanEval+ **0.902**, MBPP+ **0.754**, Q4_K_M. [R-C] | Chat/code GGUF, not Base; Windows11/LM Studio0.4.12/Vulkan, 8K ctx, partial offload/Q8 KV, temp0. Not comparable to exact-Base harness results. |

`lm-evaluation-harness` provides configurable few-shot tasks; without matching checkpoint, task revision, shots, prompt template, decoding, and scoring, isolated numbers are not a model ranking [S15]. llama.cpp documents WikiText-2 as the common PPL convention and warns tokenizer and fine-tuning differences break direct comparisons [S16]. LiveBench refreshes objective tasks monthly [S18]. BFCL measures tool/function calling, which is assistant behavior rather than raw next-token quality [S19]. No target-model community scores on these exact suites were verified beyond the Qwen3.6 EvalPlus issue above. The HF Open LLM Leaderboard view required client-side rendering; no row was extracted [S35].

### Assistant-preference evidence (not next-token likelihood)

Arena's official open-source filter snapshot (Oct22; 8.95M votes, 227 entries) is crowd preference over hosted variants in text-to-text tasks, not local-quant or raw-Base quality [R-C,S42]. **Local 24GB quant/fit is NF** for its top Arena-only entries: scores don't report downloadable artifact size or VRAM allocation.

| Arena crowd-preference slice | Score (votes) |
|---|---|
| Highest entries: Kimi K3 Max (listed license “Kimi K3 license”); MIT/Apache leaders GLM-5.3 Max, MiMo-V2.6-Pro, DeepSeek-V4.1-Flash Max, GLM-5.3-Flash | **1487±4** (35,379); **1481±5** (25,144); **1480±9** (4,067); **1476±6** (13,750); **1476±5** (38,359) |
| Target models: Gemma4 31B; Qwen3.8 27B; Gemma4 26B-A4B; Qwen3.5 35B-A3B; Nemotron Lightning NVFP4 | **1452±7** (6,137); **1437±5** (26,238); **1437±7** (6,092); **1394±4** (30,443); **1353±5** (22,498) |

Close intervals overlap; don't over-rank near-ties.

## Wider field: additional current models with community footprint

Evidence-ranked by reproducibility/detail of the opened *community measurement*, not by model quality. One-card fit means observed allocation clears 1.5GB spare; `A-likely` is only a size-based estimate. The scope is models surfaced in opened source records, not an exhaustive census of every release in the last nine months.

| Evidence rank | Additional model | Community footprint | 24GB single-card assessment |
|---:|---|---|---|
| 1 | **Gemma 4 12B Instruct** | Atomic RTX3090 **2,991 / 83.7**, 4090 **7,028 / 99.7**; Q4_K_M; 32K memory 8,486 / 8,628 MiB [R-C,S2/S2b]. | **Yes, measured**, ≥15GB spare at 32K. |
| 2 | **Gemma 4 31B Instruct** | Atomic RTX4090 Q4-family IQ4_XS **3,165 / 48.7**; 32K memory 20,380 MiB [R-C,S2b]. | **Yes, measured**, 4,184 MiB spare. |
| 3 | **Muse Glimmer 30B Instruct** | Atomic RTX3090/4090 AD-Q4_K_M **1,492 / 40.3** and **3,495 / 46.7**; 32K memory 18,116 / 18,260 MiB [R-C,S2/S2b]. | **Yes, measured**, >6GB spare. |
| 4 | **Qwen3.5-27B** | User benchmark repo: Q4_K_M on M5 Max and two RTX3090s; M5 gen-512 **28.8 MLX / 15.7 Ollama**, 4K PP **784**; 3090×2 llama.cpp gen **41.5**. [R-C,S7] | **A-likely** at Q4 for short context; this source has no single-3090 result. |
| 5 | **Qwen3.5-122B-A10B** | M5 Max gen-512 Q4_K_M **66.8 MLX /38.5 llama.cpp**, 4K PP **980**; 2×3090 OOM; Arena **1417±4** (29,716 votes) [R-C,S7,S42]. | **No** full-weight fit on one 24GB card at practical quants; no such run found. |
| 6 | **Ternary Bonsai 2 27B** | Atomic reports 5.54 GiB PTQ1_0 and 7,064 MiB peak at 16K using a separate Prism llama.cpp server; PP/gen not measured. [R-C,S2] | **Yes, measured memory**, but no speed/eval comparison in that test. |
| 7 | **Nemotron 3.5 Bolt 74B-A9B** | Llamaperf aggregates two plain RTX3090 runs: **827.5 PP /85.9 gen**; one device/request, no speculation, 2-bit, Q8_0 KV, FA on, llama.cpp; 256K max context; 21.8GB peak in a detailed report. [R-C,S48] | **Yes, measured** for this 2-bit profile; ~2.8GB remains on the reporter's 24GB 3090. This is a low-bit specialty, not Q4. |
| 8 | **DeepSeek V4 Flash 284B-A13B** | Arena open-source filter 1436±4 (51,982 votes); Llamaperf community 3090 two-run host-RAM-offloaded median **37.5 PP /8.3 gen**, mixed 4-bit label; PP is one run. [R-C,S42,S49] | **No** full-resident 24GB fit at 4-bit (284B×4 bits≈142GB raw weight arithmetic [A]); observed 3090 run explicitly keeps weights in system RAM. |
| 9 | **GLM-5.3 Flash 320B-A18B** | Arena rank 5 **1476±5** (38,359 votes); Llamaperf lists six user reports, mostly 3.05bpw, but no generation aggregate. [R-C,S42,S43] | **No** full-resident 24GB fit; 320B×3.05 bits≈122GB raw weight arithmetic [A], before scales/KV. |
| 10 | **Qwen3.5-397B-A17B** [R-V,S50] | Arena open-source filter **1442±3** (96,206 votes) [R-C,S42]. No comparable local speed run found. | **No** full-resident 24GB fit at practical quant; raw 4-bit weights alone are ~199GB [A]. |
| 11 | **Granite 4.2 30B** | Arena open-source filter **1340±10** (3,407 votes) [R-C,S42]. No local speed row found. | **A-likely yes** at 4-bit and short context, but no measured peak-allocation proof; scales/KV/runtime determine whether the 1.5GB reserve survives. |

Rows 1–8 have direct local runs (more detail/repeats ranked first); rows 9–11 are Arena-only, ranked by preference score. The added sweep prioritizes models with 2026 community records; the Arena filter itself is not a release-date filter. Fit `A` uses parameter count × nominal bits; scales/KV/runtime add memory. Qwen3.5's M5 and 2×3090 tracks are separate; do not label two-card speed as one-card [S7].

## Recommendations and audit conclusions

1. **Fastest named-target runs:** Nemotron-3.5-Lightning IQ4_NL, **193.7 tok/s (3090)** and **224.7 (4090)**; 32K allocation clears reserve [R-C,S2/S2b]. Best balanced 3090 profile in this comparison: Gemma4-26B Q4_K_M, **4,506 PP /159.8 gen**, 17,430 MiB at 32K [R-C,S2].
2. **Qwen3.6 on one 3090:** NInfer MTP3 reports **162.7 aggregate gen tok/s, C1, 22,427 MiB**; PP NF and higher concurrency consumes reserve. Separate controlled llama.cpp O2 run reports 115.7 plain/146.2 DFlash gen; its author records +17.3–26.7% across 12 repeat invocations, so treat 146.2 as a run outcome, not a stable point estimate [R-C,S4,S5].
3. **Raw next-token quality:** no defensible cross-family winner; matched Base corpus/tokenizer/PPL evidence is absent. **Assistant behavior:** Arena crowd preference leads with Kimi K3 Max (1487±4; listed “Kimi K3 license”); among explicit MIT/Apache entries, GLM-5.3 Max (1481±5) and MiMo-V2.6-Pro (1480±9) lead, then DeepSeek-V4.1-Flash Max and GLM-5.3-Flash (both 1476) [R-C,S42]. Hosted preference is not local-quant quality; close intervals overlap.
4. **Quant-sensitive likelihood evidence:** Qwen3.8 Q4/Q5 and Qwen3.5-9B quant sweeps are the strongest small community panels here [R-C,S3,S9]; neither ranks raw Base models across families.

Practical traps surfaced: version-specific hybrid/GDN routing; expert caching raised offloaded Qwen3.8-Flash-Next gen 11.55→21.21 tok/s; FA caused one image-projector CPU fallback; MTP gains faded at concurrency. Details and caveats are expandable below.

<details>
<summary>Slow-path evidence, interpretation caveats, changes and follow-up</summary>

### Speed-source reconciliation

Qwen3.8 plain RTX3090 medians span **37.1–41.8 gen tok/s** in Atomic/GREZA 8K/4K runs; Llamaperf's four plain 4-bit reports give **37.4 gen /561 PP**. Its 20–24GB aggregate pools 11 GPUs (300–1,008GB/s bandwidth) and does not normalize context, prompt or build, so PP is not a contradiction to dedicated 512-token tests above 1,200 [R-C,S43,S44]. A dated Qwen3.6-35B Q4_K_M RX7900XTX 24GB run (llama.cpp Vulkan v0.7.0) reports **1,875 PP /125.5 gen**; PP varies by prompt length and peak allocation is NF [R-C,S45].

No complete Q4_K_M/Q5/Q6/Q8 or AWQ/GPTQ/FP8 grid was found. `NF` is scoped to opened sources, not a claim no run exists. Atomic independently measured files that may not match vendor quant artifacts; M-series prompts/protocols are sparse and dissimilar.

### Reported slow paths and fixes

- **Hybrid/GDN GPU routing on Windows is build/backend-specific.** A llama.cpp issue reports Qwen3.8-27B decode stalls and CPU overhead on RTX4090 CUDA, a hang on RTX5090D, and unsupported fused GDN assignment/crash on one Windows11 integrated AMD Vulkan setup [R-C,S37]. That does **not** establish “Windows lacks Mamba/DeltaNet kernels” generally; another Vulkan GPU/build reportedly behaved differently. No universal Windows fix was verified.
- **MoE offload can turn every decode step into PCIe expert copies.** An experimental llama.cpp expert-pool branch reports Qwen3.8-Flash-Next UD-Q3_K_XL, RTX4090, 8K context, all experts on CPU: baseline **11.55 gen tok/s**; a 64-slot VRAM cache **21.21 gen tok/s**. It reports equal prefill within noise; branch is an RFC/experimental patch, not upstream [R-C,S38].
- **Flash Attention is not unconditionally faster for every graph.** A llama.cpp report on Qwen3.5-9B vision projector says FA-enabled CUDA sent unsupported f32 mmproj ops to CPU (image slice ~13.5s); a known-good older build reportedly kept GPU processing under 1s. The issue proposes selective mmproj fallback/FA disable, but no final merged fix was verified [R-C,S39]. This is image encoding, not text decode.
- **MTP gain depends on workload/concurrency.** A vLLM issue on Qwen3.8-27B reports single-stream TPOT 4.16ms with MTP vs 9.43ms without at 30K input, while concurrency 4/8 rows erased the advantage; image+MTP also hit a compile-cache crash in the described profile [R-C,S40]. NInfer separately reports aggregated cohort throughput, which must not be compared to single-user speed [R-C,S5].
- **Batch/ubatch and prompt concurrency change PP and TTFT.** A community llama.cpp report on Qwen3.8 Windows ROCm found `-np 2` lowered later sequential prefill by 42–54% versus `-np 1` on that single Radeon configuration; this is not CUDA evidence [R-C,S41].

### What not to do

- Do not describe Atomic PP/gen as speed “at 32K”; 32K is the separate VRAM allocation point. Do not merge GREZA 8K and Atomic 4K prompts into one throughput rank.
- Do not compare single-stream decode with batched aggregate throughput, speculative decoding, cache-prefix hits, or prompt speed as if they were the same metric.
- Do not infer `-Base` quality from an instruct/chat GGUF, or promote publisher model-card scores to community results.
- Do not claim Windows universally lacks Mamba/DeltaNet kernels: this audit found a backend-specific AMD Vulkan fallback report, not evidence that CUDA on Windows lacks those kernels. Exact build/backend matters; a general Windows claim is **NF**.
- Do not assume Q8 is always faster/slower or that quant labels guarantee equal quality. Qwen3.5 9B Q8 was slower than F16 in one llama.cpp run; the Q35 Reddit KLD table shows variation within Q4.
- Do not use file size alone as proof of ≥1.5GB spare. No target-model AWQ/GPTQ/FP8 speed matrix was found; NF is preferable to extrapolation.

### What changed in 2025–2026

The community records show more hybrid Gated DeltaNet/Mamba-style models, larger MoE models with fewer active parameters, and MTP/speculative decoding in local serving recipes [R-C,S4,S5,S12,S14]. These designs shift speed toward memory traffic and backend kernel maturity, while prompt-processing, recurrent-state handling, KV allocation, speculative acceptance, and concurrent scheduling become separate bottlenecks. The opened tests show runtime-specific spreads (including Q8 decode slower than F16 in one model and custom MTP profiles materially faster than plain decode), not a universal architecture multiplier. Quant recipe and exact artifact matter at least as much as the nominal bit label in the small KLD sweeps [R-C,S9,S10]. **H:** Active-parameter count alone will not predict 24GB speed or fit when recurrent-state kernels, expert placement and KV policy differ; test with matched contexts and backend settings [R-C,S37,S38,S40].

### Open questions

- Run a matched 3090/4090/M-series protocol for every target: exact files, peak VRAM, 4K/32K prompts, PP and gen separated, Q4_K_M/Q5_K_M/Q6_K/Q8_0, and fixed batch/FA settings.
- Identify community-produced exact `-Base` EvalPlus, lm-eval, IFEval, LiveBench, and WikiText/C4 records for the target families, with checkpoint hashes and full configs.
- Re-run Qwen3.5-9B Q8 with kernel/path profiling to explain its isolated F16-vs-Q8 throughput reversal; measure quant KLD for Gemma, Nemotron, Ling, Granite and OLMo on their exact Base weights.
- Verify Windows CUDA, Vulkan, ROCm and Metal hybrid recurrent kernels per engine/version. Current sources do not establish a blanket missing-kernel issue.
- Match Arena's served model IDs and revisions to the exact released weights; its current leaderboard is a hosted assistant-preference test, not a local quant comparison.

**Limits:** Open-web source coverage, not an exhaustive Hugging Face census. Where sources conflict, protocol differences are preserved rather than averaged. Tester-reported values are not vendor claims; Atomic is an independent-app-author comparison; remaining rows are user submissions or community repos/issues. No weights were downloaded, no accounts or paid services used, and no source required a download over 1GB.

</details>

<details>
<summary>Source metadata and opened-source log (50 distinct pages)</summary>

| ID | Opened primary source; date, locator, metadata/use |
|---|---|
| S1 | [llama.cpp issue #19902](https://github.com/ggml-org/llama.cpp/issues/19902), test reported 2026-02-25, lines 202–238. Community reporter; RTX3090/Linux, driver580.105.08/CUDA13.0, llama.cpp b8155 commit 832aa94; Unsloth MXFP4_MOE 18.42GiB; `pp512`, `tg1024`, depths 1K/4K/10K; memory snapshot 16,609MiB. |
| S2 | [Atomic RTX3090 test](https://atomic.chat/blog/guides/best-local-llms-for-rtx-3090), published 2026-09-21, benchmark table/method. Independent tester Alex Shapiro; 24GB RTX3090, Ubuntu24.04.3, driver580.65.06, llama.cpp b10988/CUDA12.8, full offload, one slot, fp16 KV; 4,096 prompt+128 output; separate memory allocations at long contexts. |
| S2b | [Atomic RTX4090 test](https://atomic.chat/blog/guides/best-local-llms-for-rtx-4090), published 2026-09-21, results/method lines 64–81,177–183. Independent tester; RTX4090 24,564MiB, Ubuntu24.04.3, driver580.159.04, llama.cpp b10988/CUDA12.8, full offload, one slot, fp16 KV; 4,096 prompt+128 output; separate 32K/long allocation tests. |
| S3 | [GREZA raw Qwen3.8 test](https://greza.dev/bench/qwen3-8-27b/2026-09-09/raw), tested 2026-09-09, conditions and per-card raw tables. User-run RTX3090/4090, llama.cpp b10871 commit df750f76b, Q4_K_M, `-p512 -n128 -r3 -t8`; contexts separated. |
| S4 | [Qwen3.6 speculative decoding RTX3090 study](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090), controlled v4 O2 run (2026-08-26), `v4_audit_2026_08_25/README.md` Run O2 and `BENCHMARK_ENV.md` v4 snapshot. User-run single RTX3090, `llama-server` build10622 / commit `3737e4137`, Qwen3.6-35B-A3B UD-Q4_K_XL + BF16 DFlash drafter; one request, 9-block paired Latin square, `-c8192 --fit-target3072`, 10 prompts/300-token cap; pooled generation only, PP NF. Exact v4 CUDA toolkit NF; same-host v3 snapshot reports CUDA12.0.140. The older archive's `9789512`/CUDA12.6 is a different run and not the source of 115.7/146.2. O2 gives +26.3% within-run; source reports 12 repeat invocations spanning +17.3–26.7%. |
| S5 | [NInfer RTX3090 benchmark repo](https://github.com/bitmammoth/ninfer-3090), Qwen3.8 and Qwen3.6 result sections (opened 2026-10-24; exact run build/date NF). User-run custom runtime, Windows/Linux support, CUDA≥12.8; Qwen3.6 20.84GiB artifact, 4K shared INT8 paged KV, CUDA graphs, MTP3; C1–C6 aggregate decode and measured VRAM; prefill section is Qwen3.8 only. |
| S6 | [Qwen3.8 M4 Max oMLX/MTP repo](https://github.com/Weschera/Qwen3.8-27B-oMLX-MTP-Mac), tested 2026-08-21. User-run M4 Max128GB/macOS26, oMLX0.6.3rc2, Q4e/MTP k3 + ANE; ~2.1–2.4K prompt/320 outputs (3-run means); separate 4K prefill. |
| S7 | [BAEM1N cross-platform llm-bench](https://github.com/BAEM1N/llm-bench), opened 2026-10-24; run date/build version NF. User-run M5 Max128GB, RTX3090×2, DGX Spark, Ryzen AI; Q4_K_M; 5-run medians, separate 4K/16K prefill and gen-512 engine comparisons. |
| S8 | [llama.cpp Nemotron performance discussion](https://github.com/ggml-org/llama.cpp/discussions/20421), base rows March 2026, added M4 Max results 2026-09-04. User-run M4 Max128GB/macOS27; llama.cpp Metal b8680 Q4_K_M; MLX 0.31.3/0.32.2 4-bit. `pp512/tg256`; batch1 greedy warm. |
| S9 | [Qwen3.5-9B Quant Lab model card](https://huggingface.co/steven0226/Qwen3.5-9B-GGUF-Quant-Lab), opened 2026-10-24; card and linked EVAL_REPORT. Community author; RTX4090 24GiB, i7-13700, WSL2 Ubuntu/CUDA13.1, llama.cpp b10031; Q2–F16 ladder, `pp512/tg128`, English/Traditional Chinese PPL, TMMLU+500 questions. |
| S10 | [r/LocalLLaMA Qwen3.5 35B Q4 sweep](https://www.reddit.com/r/LocalLLaMA/comments/1rfds1h/qwen3535ba3b_q4_quantization_comparison/), opened 2026-10-24, table/setup/notes. User TitwitMuffbiscuit; RTX3060 12GB, Windows11, driver591.74; ik_llama.cpp b4299 CUDA13.1; WikiText2 context512; PPL/KLD vs BF16 logits. |
| S11 | [Qwen3.6 35B quant study](https://git.mitgai.net/sybil-solutions/framework-research/blob/main/documentation/qwen3.6-35b.md), opened 2026-10-24, WikiText/task tables. Community lab, publication/test date, hardware and software NF; report supplies document-split PPL and small task scores. |
| S12 | [Community DGX Spark Ling recipe](https://github.com/sudoingX/dgx-spark-ling), opened 2026-10-24, tested recipe. User-run DGX Spark GB10/128GB, DGX OS/Ubuntu24.04, CUDA13.0/driver580.x; custom vLLM fork official INT4+CUDA graphs+MTP and llama.cpp fork Q5_K_M; 512-token generations, warmup discarded, mean3; PP NF. |
| S13 | [Qwen3.8 single-3090 benchmark](https://github.com/jonidimo/qwen38-3090-benchmark), opened 2026-10-24, run notes. Community RTX3090 Debian13, driver610.57/CUDA13.3, llama.cpp b10217; Q4_K_XL/AD-Q4_K_M, MTP2, sustained gen test; no matched PP in cited result. |
| S14 | [Qwen3.8-Next paper body](https://arxiv.org/html/2608.30320), submitted 2026-08-31, abstract/architecture text. Primary architecture paper; 125B model and 51B n-gram tables, not community hardware benchmark. |
| S15 | [EleutherAI lm-evaluation-harness repository](https://github.com/EleutherAI/lm-evaluation-harness), opened 2026-10-24, current README/config. Official evaluation-harness source; documents configurable tasks/backends and recent changes. |
| S16 | [llama.cpp perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md), opened 2026-10-24, PPL convention lines 195–199. Official project documentation; WikiText-2 and comparability caveats. |
| S17 | [EvalPlus Qwen3.6 user issue #299](https://github.com/evalplus/evalplus/issues/299), reported 2026-04-17, issue body lines 128–197. Community user; Windows11/LM Studio0.4.12/Vulkan llama.cpp, WSL2; Q4_K_M, context8192, partial GPU offload/Q8 KV; HumanEval+/MBPP+ results. |
| S18 | [LiveBench official repository](https://github.com/livebench/livebench), opened 2026-10-24, README. Benchmark authors' tasks/methodology; monthly refresh/objective answer scoring. |
| S19 | [Berkeley BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard), opened 2026-10-24, methodology/update text. Official benchmark, last source update shown 2026-04-12; tool-calling scores, not raw likelihood. |
| S20 | [Qwen3.5-35B-A3B Base card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base), opened 2026-10-24, model identity. Official model card, distinguishes Base from instruct; no community score. |
| S21 | [Qwen3.5-9B Base card](https://huggingface.co/Qwen/Qwen3.5-9B-Base), opened 2026-10-24, model identity. Official model card; no community score. |
| S22 | [Qwen3.6 model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), opened 2026-10-24, serving and model details. Official card, recommends current SGLang/vLLM versions; vendor source. |
| S23 | [Qwen3.8 model repository](https://huggingface.co/Qwen/Qwen3.8-27B), opened 2026-10-24, README/model identity. Official publisher page. |
| S24 | [Google Gemma 4 model card](https://huggingface.co/google/gemma-4-26B-A4B-it), opened 2026-10-24, model details/technical results. Official publisher card, not community speed evidence. |
| S25 | [NVIDIA Nemotron 3.5 release/model page](https://huggingface.co/collections/nvidia/nemotron-3), opened 2026-10-24, model variants. Official vendor release source. |
| S26 | [Nemotron-3 Nano technical report](https://arxiv.org/html/2603.00927), opened 2026-10-24, paper body. Primary developer paper; vendor speed results kept separate from community results. |
| S27 | [NVIDIA Nemotron-3 Nano 4B official model card PDF](https://developer.download.nvidia.com/assets/ace/model_card/Nemotron_3_Nano_4B.pdf), opened 2026-10-24, model dates and quant identity. Official vendor card; lists the Q4_K_M artifact and developer evaluations, not community scores. |
| S28 | [Olmo Hybrid paper body](https://arxiv.org/html/2604.03444), opened 2026-10-24, Table 2 and discussion. Primary model paper reports developer-run Base evaluations; not independent community results. |
| S29 | [OLMo-Hybrid-7B model card](https://huggingface.co/allenai/Olmo-Hybrid-7B), opened 2026-10-24, model identity. Official publisher card. |
| S30 | [Ling-3.0-Flash model card](https://huggingface.co/inclusionAI/Ling-3.0-flash), opened 2026-10-24, architecture and usage requirements. Official publisher card; vendor details. |
| S31 | [Granite 4.1 model card](https://huggingface.co/ibm-granite/granite-4.1-8b-instruct), opened 2026-10-24, model identity. Official publisher card; target variant ambiguity noted. |
| S32 | [Ling-3.0-Flash Base card](https://huggingface.co/inclusionAI/Ling-3.0-flash-base), opened 2026-10-24, Base identity/eval card. Official publisher results, not community replication. |
| S33 | [Granite 4.1 Base card](https://huggingface.co/ibm-granite/granite-4.1-8b-base), opened 2026-10-24, Base identity/eval card. Official publisher source. |
| S34 | [SGLang Ling serving recipe](https://docs.sglang.ai/basic_usage/ling.html), opened 2026-10-24, supported dtype/hardware and serving path. Official serving documentation. |
| S35 | [Hugging Face Open LLM Leaderboard Space](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard), opened 2026-10-24; UI required client-side rendering so no target row was used. Official leaderboard interface, not an extracted score. |
| S36 | [Qwen3.8 single-3090 vLLM/llama.cpp study](https://github.com/qubex22/qwen38-27b-rtx3090-notes), updated through 2026-09-15, README results and hardware/software sections. User-run RTX3090 24GB/Ubuntu24.04; AutoRound W4A16 group128 with int8 embed/head/MTP, vLLM0.27.1→0.29.0, torch2.13/CUDA13.0, FlashInfer, FP8 KV, MTP3; short-context decode and long-context PP reported separately. Also llama.cpp Q5_K + q4_0 KV + MTP2. |
| S37 | [llama.cpp Qwen3.8 GDN issue #27329](https://github.com/ggml-org/llama.cpp/issues/27329), comments 2026-08-19–23, device-specific logs. Community reporters; RTX4090/5090D CUDA plus Windows11 Ryzen AI MAX+ Vulkan example; quant/build vary; reports hybrid decode stall/routing failures, no universal fix. |
| S38 | [llama.cpp MoE expert-cache RFC #28248](https://github.com/ggml-org/llama.cpp/discussions/28248), opened 2026-10-24, experimental branch measurements. Community branch author; RTX4090/CUDA, Qwen3.8-Flash-Next UD-Q3_K_XL, 8K context, greedy, all experts CPU; `tg512`, expert-pool slot count varied. Not upstream release. |
| S39 | [llama.cpp Flash Attention/mmproj issue #21272](https://github.com/ggml-org/llama.cpp/issues/21272), reported 2026-04-01, build/environment and image timing. Community reporter; Linux/RTX5060Ti/CUDA, Qwen3.5-9B vision; recent master vs known-good b8263, FA enabled, image-processing path. |
| S40 | [vLLM Qwen3.5/3.8 multimodal+MTP issue #58203](https://github.com/vllm-project/vllm/issues/58203), reported 2026-09-22, environment/impact section. Community report; vLLM0.30.0, PyTorch2.13/CUDA13.0, B200, Qwen3.8-27B-FP8, 30K input; TPOT at concurrency1/4/8, MTP/image compatibility issue. |
| S41 | [llama.cpp Qwen3.8 Windows ROCm batch issue #28495](https://github.com/ggml-org/llama.cpp/issues/28495), opened 2026-10-24, measured protocol/result. Community user; Windows11/Radeon AI PRO R9700 32GB, ROCm10.0 TheRock, llama.cpp b10825, Qwen3.8-27B UD-Q5_K_XL, FA on, 607-token prompt/64 output, sequential long requests; `-np 1` vs `-np 2`. |
| S42 | [Text Arena open-source leaderboard](https://arena.ai/leaderboard/chat/text?license=open-source), snapshot dated 2026-10-22, page states 8,946,356 votes and 227 models. Community human-preference leaderboard across open-ended text tasks; entries may be provider-hosted model variants. No local hardware, runtime, quant, prompt depth or gen speed. |
| S43 | [Llamaperf 20–24GB board](https://llamaperf.com/leaderboard), accessed 2026-10-24, NVIDIA 20–24GB group and methodology. Aggregates 192 single-device reports across 11 unlike GPUs (300–1,008GB/s memory bandwidth); displays plain medians and report counts; user-submitted speed reports, context/build details vary per run. |
| S44 | [Llamaperf Qwen3.8 report page](https://llamaperf.com/model/qwen3-8), accessed 2026-10-24, RTX3090 medians and run cards. Community submissions; RTX3090 plain 4-bit median 37.4 gen (4 reports)/561 PP (2); engine builds/context vary or are NF by run. |
| S45 | [Llamaperf Qwen3.6 report page](https://llamaperf.com/model/qwen3-6), accessed 2026-10-24, M2 Max summary and dated user run. M2 Max 32GB 39.3 gen (2)/671.4 PP (1), 4-bit aggregate, engine/context NF; also dated RX7900XTX user run, llama.cpp Vulkan v0.7.0, Q4_K_M, three generation repeats and PP at different prompt lengths. |
| S46 | [Llamaperf Gemma 4 report page](https://llamaperf.com/model/gemma-4), accessed 2026-10-24, 26B/Q8 report and aggregate. User-run Radeon AI PRO R9700 32GB, llama.cpp Vulkan/RADV, Q8_0, FA on, PP512, gen66–71/PP3200; also Strix Halo and DGX Spark aggregates. |
| S47 | [Llamaperf Qwen3.5 report page](https://llamaperf.com/model/qwen3-5), accessed 2026-10-24, device aggregates and dated user reports. User submissions; 35B 4-bit examples include Radeon AI PRO R9700 gen149.2/PP3075, engine/runtime details differ per report; no matched 3090/4090 35B median. |
| S48 | [Llamaperf Nemotron 3.5 report page](https://llamaperf.com/model/nemotron-3-5), Bolt report reported 2026-10-17 and aggregates current through Oct24. User RTX3090, llama.cpp (build NF), 2-bit GGUF, Q8_0 KV, FA on, no CPU offload, max context 262,144; PP822/gen86.6, reported peak VRAM 21.8GB at full context; second 16K IQ2_XXS run PP833/gen85.2 and peak21.3GB. Aggregated two plain RTX3090 runs 827.5/85.9. |
| S49 | [Llamaperf DeepSeek V4 Flash report page](https://llamaperf.com/model/deepseek-v4-flash), accessed 2026-10-24, 284B/13B-active one-device reports. Community median on RTX3090 with part weights in host RAM: 8.3 gen (2 reports), 37.5 PP (one); page groups these as 4-bit and reports llama.cpp among engines, but exact engine build and context are NF. Not full-resident GPU speed. |
| S50 | [Qwen3.5-397B-A17B official model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), opened 2026-10-24, model metadata/architecture and license sections. Vendor card; Apache-2.0, MoE model, official supported-use examples; no community speed or eval measurement. |

### Primary-source search log

Opened 25 distinct primary pages in this audit (source IDs link the URL and tester/vendor in the table above): S1 llama.cpp #19902 (RTX3090 results); S3 GREZA Qwen3.8 raw run (per-card tables); S4 Qwen3.6 repo (O2, repeat variance, environment); S5 NInfer RTX3090 (Qwen3.6 cohort); S6 Qwen3.8 M4 Max repo (results); S9 Qwen3.5-9B Quant Lab card (benchmark table); S10 Qwen3.5-35B quant Reddit post (KLD table); S11 Qwen3.6 PPL study (task table); S14 Qwen3.8-Next paper (architecture/results); S15 lm-evaluation-harness repo (task/config docs); S16 llama.cpp PPL README (protocol); S17 EvalPlus issue #299 (Qwen3.6 results); S18 LiveBench repo (method and leaderboard links); S19 BFCL repo (benchmark and leaderboard); S20 Qwen3.5-35B Base card (model metadata); S22 Qwen3.6 card (model metadata/serving); S24 Gemma 4 card (benchmark and quant info); S28 OLMo Hybrid paper (model/results); S29 OLMo Hybrid card (model metadata); S32 Ling Base card (model metadata); S33 Granite 4.1 Base card (model metadata); S37 llama.cpp GDN issue #27329 (backend reports); S40 vLLM issue #58203 (MTP/concurrency report); S42 Text Arena leaderboard (open-source filter snapshot); S50 Qwen3.5-397B card (model metadata). Aggregators/blogs are separately identified and not counted toward this primary-page total.

</details>
