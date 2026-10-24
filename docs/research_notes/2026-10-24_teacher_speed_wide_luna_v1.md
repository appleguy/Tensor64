# Community speed and evaluation evidence: wide current-model field

**REPORTED-COMMUNITY (RC); checked 2026-10-24.** PP/gen are prompt/generation tok/s; `NF` means no verifiable report found. User/community observations are not vendor claims; cross-source speed comparisons are uncontrolled unless stated.

## Speed and 24 GB fit

| Model | RTX 3090 PP / gen | RTX 4090 PP / gen | Apple M-series PP / gen | ≥1.5 GB spare on one 24 GB card? |
|---|---|---|---|---|
| Qwen3.5-35B-A3B | 2,310 / 98.45 at 1K depth; 2,193 / 96.44 at 4K; 2,081 / 94.22 at 10K [RC, S1] | NF | M5 Max: 2,798 at 4K / 94.1 gen-512 [RC, S7] | **Yes, tested MXFP4**: run snapshot 16,609 MiB used [RC, S1]. |
| Qwen3.6-35B-A3B | llama.cpp PP NF; 115.7 plain / 146.2 DFlash n=2 gen [RC, S5]. NInfer PP/gen 862/162.7 at C1 [RC, S6]. | NF | NF | **Pass only in custom NInfer profile**: 22,427 MiB at one request; stock GGUF reserve not certified [RC, S6]. |
| Qwen3.8-27B | 1,296 / 41.8 at 32K [RC, S2]; another b10871 run: 1,213 / 37.1 at 8K [RC, S8] | 3,004 / 48.5 at 32K [RC, S2]; another b10871 run: 2,829 / 42.9 at 8K [RC, S8] | M4 Max: 273.7 prefill / 53.3 prose, 72.1 code [RC, S3] | **Yes, Q4**: 18,080 MiB (3090) / 18,222 MiB (4090) at 32K [RC, S2]. |
| Qwen3.8-Flash-Next | NF single-card | NF single-card | NF | **No**: 125B backbone plus 51B n-gram table; no 24 GB resident quant found. Two-GPU anecdotes excluded [model spec, S12]. |
| Nemotron-3.5-Lightning-30B-A3B | 4,239 / 193.7, AD-IQ4_NL [RC, S2] | 9,613 / 224.7, AD-IQ4_NL [RC, S2] | NF | **Yes, IQ4_NL**: 18,342 / 18,484 MiB at 32K [RC, S2]. Standard Q4_K_M was not the tested fit. |
| Nemotron-3 Nano 30B-A3B | NF | NF | M4 Max: llama.cpp 1,213 / 86.2; MLX 159.7 gen [RC, S4] | **Not certified on 24 GB GPU**; Apple 4-bit MLX result used 17.8 GB unified memory [RC, S4]. |
| Nemotron-3 Nano 4B | NF | NF | M4 Max: llama.cpp 1,309 / 88.4; MLX 176.8 gen [RC, S4] | **Likely yes at Q4**, but no 3090/4090 memory run found. |
| Gemma-4-26B-A4B | 4,506 / 159.8, Q4_K_M [RC, S2] | 9,970 / 194.1, Q4_K_M [RC, S2] | NF | **Yes, Q4_K_M**: 17,430 / 17,572 MiB at 32K [RC, S2]. |
| Ling-3.0-Flash | NF | NF | NF | **No full-weight fit found**. A GB10 community recipe reports gen-only 35.2 tok/s Q5_K_M GGUF and 38.7 tok/s INT4+MTP [RC, S13]; PP NF. |
| Granite 4.1 8B | NF | NF | NF | **Likely yes at Q4** by weight size; exact artifact/reserve measurement NF. |
| OLMo-Hybrid-7B | NF | NF | NF | **Likely yes at Q4** by weight size; exact artifact/reserve measurement NF. |
| Qwen3.5-9B | NF | 8,881 / 123, Q4_K_M; same run F16 7,589 / 212 [RC, S9] | M5 Max: 1,844 / 75.9 [RC, S7] | **Likely yes at short context (Q4–F16)** by reported 4.84–16.69 GiB weight files; measured peak reserve NF [RC, S9]. |

The exhaustive Q4_K_M/Q5/Q6/Q8 and AWQ/GPTQ/FP8 grid was **not found** for most target checkpoints. Cells above show only observed configurations. 24 GB fit means 24,576 MiB total with at least 1,536 MiB left; a successful model load alone is not a fit proof unless the source reports allocated memory. 

**Source metadata for every speed value**

- **S1 — [llama.cpp #19902](https://github.com/ggml-org/llama.cpp/issues/19902), 2026-02-25:** RTX 3090/Linux, driver 580.105.08/CUDA 13.0, llama.cpp b8155 (`832aa94`); Unsloth MXFP4_MOE 18.42 GiB, FA on; pp512/tg1024 at 1K/4K/10K depth. VRAM snapshot 16,609 MiB.
- **S2 — [Atomic RTX 3090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-3090) / [4090](https://atomic.chat/blog/guides/best-local-llms-for-rtx-4090), 2026-09-21:** llama.cpp b10988/CUDA 12.8, full offload, one slot, fp16 KV, 4,096 prompt +128 output at 32K. 3090 driver 580.65.06; 4090 driver 580.159.04/Ubuntu 24.04.3. Tested quants and VRAM are in table.
- **S3 — [Qwen3.8 M4 Max](https://github.com/Weschera/Qwen3.8-27B-oMLX-MTP-Mac), 2026-08-21:** M4 Max 128GB/macOS 26, oMLX 0.6.3rc2, Q4e, MTP k=3 + ANE; 2.1–2.4K prompts/320 outputs, 3-run means; separate 4K prefill.
- **S4 — [llama.cpp Nemotron discussion](https://github.com/ggml-org/llama.cpp/discussions/20421), 2026-09-04 addendum:** M4 Max 128GB/macOS 27; llama.cpp Metal b8680 Q4_K_M, batch1, greedy/warm, pp512/tg256; MLX 0.31.3/0.32.2 4-bit, 133-token prompt/256 outputs.
- **S5 — [Qwen3.6 3090 audit](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090), 2026-08-25–31:** RTX3090, llama.cpp `3737e4137`, UD-Q4_K_XL, ten prompts, decode only. Prompt lengths and PP NF; plain 115.7 vs DFlash n=2 146.2. Repeated DFlash effects varied; prior mechanism was retracted.
- **S6 — [NInfer Qwen3.6 results](https://github.com/bitmammoth/ninfer-3090), v0.6.x line; exact test build/date NF:** custom RTX3090 runtime, 20.84 GiB Q4, 4K shared INT8 KV, MTP3/CUDA graphs. C1: 128 outputs, 162.7 gen tok/s; 4,362 fresh input tokens, 861.51 aggregate prefill tok/s; 22,427 MiB. Not llama.cpp.
- **S7 — [Qwen3.5 cross-platform repo](https://github.com/BAEM1N/llm-bench):** M5 Max 128GB/40-core GPU, Q4_K_M, llama.cpp and MLX; five-run medians. Run date/build versions NF; prefill and gen-512 are separate tracks.
- **S8 — [GREZA Qwen3.8](https://greza.dev/bench/qwen3-8-27b/2026-09-09/raw), 2026-09-09:** RTX3090/4090, llama.cpp b10871 (`df750f76b`), Q4_K_M, `-p512 -n128 -r3 -t8`; 8K prefill depth.
- **S9 — [Qwen3.5-9B quant lab](https://huggingface.co/steven0226/Qwen3.5-9B-GGUF-Quant-Lab), date NF:** RTX4090 24GiB, WSL2 Ubuntu/CUDA13.1, llama.cpp b10031, Q4_K_M–F16, pp512/tg128, English/Traditional Chinese PPL and 500-question TMMLU+. Not explicitly the `-Base` checkpoint.
- **S10 — [Qwen3.8 single-3090 run](https://github.com/jonidimo/qwen38-3090-benchmark), date NF:** RTX3090, Debian13/driver610.57/CUDA13.3, llama.cpp b10217, Q4_K_XL and AD-Q4_K_M, MTP n=2; sustained gen 63.7 at 380W, filled 131K context with vision.
- **S11 — [Qwen3.8 vLLM 3090 study](https://github.com/qubex22/qwen38-27b-rtx3090-notes), updated 2026-09-15:** RTX3090/Ubuntu24.04, vLLM 0.27.1/0.29.0, torch2.13/CUDA13; W4A16 group128, tuned int8 embed/head/MTP, FP8 KV/FlashInfer. Stock/tuned short-context gen ~46/~126; tuned PP649 at179K. Decode prompt length NF.
- **S12 — [Qwen3.8-Next paper](https://arxiv.org/abs/2608.30320):** model-size specification, not community speed.
- **S13 — [DGX Spark Ling recipe](https://github.com/sudoingX/dgx-spark-ling):** GB10/128GB, CUDA13/custom vLLM fork + MTP INT4 and separate llama.cpp Q5_K_M fork. Generation only; PP and test context NF (model context 128K). Not a 24GB GPU.

## Community quality and quantization

| Exact community evidence | Result and boundary |
|---|---|
| Qwen3.5-9B quant ladder [S9] | **RC:** English PPL F16 8.0111 vs Q4_K_M 8.1110 (+1.25%); Q3_K_M 9.0446 and TMMLU+ 63.0% vs F16 68.8%. Q8_0 generation was 85 tok/s vs F16 212, a quant-kernel slow path, not a general rule that Q8 is slower. The tested checkpoint is not explicitly `-Base`. |
| Qwen3.5-35B-A3B Q4 sweep [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1rfds1h/qwen3535ba3b_q4_quantization_comparison/) | **RC:** WikiText2 KLD: AesSedai Q4_K_M 0.0102; new Unsloth UD-Q4_K_XL 0.0141; older Unsloth UD-Q4_K_XL 0.0524. RTX 3060 12 GB, Windows 11, driver 591.74, ik_llama.cpp CUDA 13.1; community author sweep, not an official benchmark. It reports materially different quality across same-bit quants. |
| Qwen3.6-35B-A3B [community quant study](https://git.mitgai.net/sybil-solutions/framework-research/blob/main/documentation/qwen3.6-35b.md) | **RC:** WikiText document-split PPL Q4_K_M 5.8936, Q6_K 5.8479, Q8_0 5.8444; hardware/software not stated. Small task runs per quant: HumanEval 0.96–1.00 (n=50), MBPP 0.883–0.933 (n=60), GSM8K 0.975 (n=40); not EvalPlus or a common Base-model harness. |
| Qwen3.8-27B [GREZA quant study](https://greza.dev/bench/qwen3-8-27b/2026-09-09/raw) | **RC:** WikiText-2 raw BF16 6.7828±0.0738; Q4_K_M 6.8149±0.0740 (+0.47%, mean KLD 0.0230); Q5_K_M 6.8208±0.0743; Q2_K 8.4554. Same fixed file/revision; run metadata in S8. |
| Other requested families | Community-run exact Base results for lm-evaluation-harness, LiveBench, EvalPlus and IFEval: **NF** for these target names in the checked sources. C4 PPL and exact llama.cpp-table PPL for these checkpoints: **NF**. No family-matched quant-degradation table found for Gemma-4-26B-A4B, Nemotron-3.5-Lightning, Nemotron-3 Nano, Ling-3.0-Flash, Granite 4.1, or OLMo-Hybrid-7B. See the companion [teacher benchmark note](2026-10-24_teacher_benchmarks_web_luna_v1.md) for publisher-card scores, kept separate from community runs. |

## Wide field: recent open-weight alternatives

Ranked by **Oct 15 Text Arena crowd score** among recent open-weight entries; it is assistant preference, not raw next-token quality. The table expands the non-target models in that board’s top-21; `yes` means a 24 GB quant was actually measured, `likely` is a parameter/weight-size estimate, and `unknown` means I did not find a trustworthy size/fit record. Arena reported 8,834,211 votes over 21 labs. The [Artificial Analysis release catalogue](https://artificialanalysis.ai/models/releases) was used to check that entries are current; numbers below are the community Arena ratings, not AA vendor scores. [RC, Arena snapshot](https://arena.ai/leaderboard/chat/text?license=open-source&rankBy=labs).

| Assistant-preference rank | Additional model, score (95% interval) | One 24 GB card at best quant? | Evidence quality |
|---:|---|---|---|
| 1–5 | Kimi K3 Max 1487±5; MiMo-V2.6-Pro 1479±9; GLM-5.3-Max 1479±5; DeepSeek V4.1 Flash Max 1475±6; Tencent Hy3 1453±6 [RC] | No / no / no / no / no | Strong crowd evidence; served variants, not Base logits. |
| 6 | Gemma 4 31B 1452±7 [RC] | **Yes:** IQ4_XS, 20,380 MiB at 32K, RTX 4090; 4K PP/gen 3,165/48.7 [RC, S2] | Crowd + reproducible local speed. |
| 7–11 | Qwen3.5-397B-A17B 1442±3; MiniMax M3 1441±4; Inkling 1441±4; Mistral Medium 3.5 1426±6; Nemotron Ultra 550B 1426±7 [RC] | No / no / unknown / no / no | Crowd only; fit/speed missing for Inkling. |
| 12 | Muse Glimmer 30B 1425±10 [RC] | **Yes:** AD-Q4_K_M, 18,116 MiB at 32K, RTX 3090; 4K PP/gen 1,492/40.3 [RC, S2] | Crowd + reproducible local speed. |
| 13–15 | LongCat Flash Chat 1401±6; Step 3.5 Flash 1393±4; Trinity Large Preview 1379±4 [RC] | No / no / unknown | Crowd only; no 24 GB speed run found. |
| 18–20 | Ling Flash 2.0 1343±7; Granite 4.2-30B 1340±10; OLMo 3.1-32B Instruct 1329±6 [RC] | No / likely yes at Q4 / likely yes at Q4 | Crowd only; candidate fit is inferred from size, no card-run confirmation. |

**What wins:** for assistant behavior in this crowd snapshot, Kimi K3 Max led; MiMo-V2.6-Pro, GLM-5.3-Max and DeepSeek V4.1 Flash Max followed within overlapping uncertainty. For **raw next-token quality**, no cross-family community Base-model bpb/PPL comparison with matched data and tokenizer was found, so there is no defensible winner. The best directly tested one-card assistant alternatives in this field are Gemma 4 31B and Muse Glimmer 30B; neither substitutes for a Base-model likelihood comparison.

## Reported slow paths and fixes

- Ampere Qwen3.8 vision crash: user fix `GGML_CUDA_CUBLAS_COMPUTE_TYPE=fp32`, no measured speed penalty [RC, S10]. Specific to that report.
- Qwen3.8 single-3090 vLLM: tuned int8 embed/head/MTP + MTP3 + FP8 KV/FlashInfer reaches ~125–126 gen and 649–668 PP at 145K–179K; stock W4A16 ~46 gen, shorter context [RC, S11]. Tuned fork, not stock AWQ/GPTQ.
- Hybrid recurrent kernels: community evidence found CPU fallback for Gated DeltaNet on **AMD Vulkan**; it does not establish “Windows Mamba/DeltaNet kernels are missing” for CUDA. Treat OS/backend/build as separate variables. A blanket Windows claim is NF.
- CUDA/backend/batching: Qwen3.8 reports range ~34–42 plain gen on 3090 vs 63.7 in a tuned MTP run [RC, S10]. Keep aggregate concurrency, speculative decode and cache-hit prefill separate; MTP acceptance depends on workload.
- Qwen3.8 4-bit KV enabled 128K loading on the RTX 4090 when fp16 KV allocation failed [RC, S2]. On the M4 Max, oMLX 0.6.3rc2 fixed a 4× overestimate in hybrid KV sizing and custom ANE prefill lifted reported 4K prefill ~83→274 tok/s [RC, S3].

**Coverage limit:** this is a wide, source-bounded sweep of the named families, recent open-weight Text Arena leaders, and public hardware/quant studies checked here—not a census of every Hugging Face release. No files were downloaded; no accounts or paid services used.
