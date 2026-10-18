# Mid-size open-weight teachers for short English SFT answers

**Survey date:** 2026-10-17
**Scope:** modern open-weight models with roughly 20–35B total parameters, following the owner’s scope change.
**Evidence register:** 46 dated primary-source entries; live model and GGUF pages were checked on 2026-10-17.

## Recommendation

Use **Qwen3.8-27B** as the quality teacher for verifier-checked constraint answers. Use **Muse Glimmer-30B** as an independent-family judge for semantic correctness, clarity, and answer usefulness; deterministic validators remain authoritative for checkable constraints. Keep **Gemma 4 31B** as the strongest alternate teacher and an independent judge option.

The ordering is provisional. Qwen3.8 has the highest task-matched published IFBench score in its official comparison table. Meta’s own table places Muse Glimmer slightly ahead of Gemma 4 31B on IFBench. No shared public evaluation measures concise English writing quality directly, and vendor score tables are not a matched blind run. Validate the shortlist on paired outputs from the actual prompts before generating the full answer set.

For the 20–40M-token bulk rewrite workload, keep Qwen3.8 as the quality-first default until a paired evaluation shows an alternate preserves correctness, requested form, and concise style. Qwen3.5-35B-A3B and Gemma 4 26B-A4B are plausible faster rewrite candidates, but speed and active-parameter count alone do not establish equal quality.

The official Qwen3.8 roster has one in-range variant: the dense 27B model. No 20–35B Qwen3.8 MoE variant is listed. The owner handoff says the base Qwen3.8 and Gemma 4 GGUFs are not installed on WRX80; this survey names public artifact files to fetch and did not inspect the Windows model inventory.

Mistral's newest Small and Medium releases are outside this size scope: Small 4 is 119B total / 6.5B active, and Medium 3.5 is dense 128B. The in-range Mistral Small 3.2 24B is retained as a non-Qwen comparison, not treated as the current Mistral release. [S44–S46]

| Rank | Model and decision basis | Exact text GGUF for one 3090 | 3090 speed evidence | 5M-token decode time |
|---|---|---|---|---|
| 1 | **Qwen3.8-27B, dense, 27B.** Official IFBench 79.5. Best directly relevant published constraint-following result in this shortlist. Thinking is on by default and can be controlled. [S1–S6] | ggml-org/Qwen3.8-27B-GGUF — Qwen3.8-27B-Q4_K_M.gguf, **19 GB** (decimal). Text-only use does not need the separate vision projector. [S3] | **Measured:** 39.7–40.0 tok/s for a Q4_K_M build on one RTX 3090, without speculative decoding. The tested GGUF conversion differs from the listed ggml-org file. Plan at **39 tok/s**. [S5] | **35.6 h** at 39 tok/s; reserve **42.7 h** with a 20% operations allowance. |
| 2 | **Muse Glimmer-30B, dense multimodal, about 29.6B total including vision.** Meta reports IFBench 77.0 and explicitly lists synthetic-data generation and LLM-as-a-judge among intended uses. This is the strongest independent-family judge candidate. [S24–S26] | meta-models/Muse-Glimmer-30B-GGUF — Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf, **16.8 GB**. [S27] | **One reported run:** 30.0 tok/s, Q4_K_M, llama.cpp, RTX 3090, one request, no speculative decoding. The submitted run’s exact GGUF revision and full host details are not recorded. Plan at **30 tok/s**. [S29] | **46.3 h** at 30 tok/s; reserve **55.6 h** with 20%. |
| 3 | **Gemma 4 31B, dense, 30.7B.** Meta’s comparison reports IFBench 76.0; Google reports MMLU-Pro 85.2 and says unjustified refusals are low, without publishing a numeric benign false-refusal rate. [S17, S25–S26] | unsloth/gemma-4-31B-it-GGUF — gemma-4-31B-it-Q4_K_M.gguf, **18.3 GB**. Q5_K_M is 21.7 GB if the exact build leaves enough serving headroom. [S19–S21] | **Measured:** 36.5 tok/s in an operator report on one 3090 for an approximately Q4/INT4 Gemma 4 31B run using a CUDA build with GGML_CUDA_FA_ALL_QUANTS=ON; it is not the exact listed Q4_K_M file. The same post reports about 12 tok/s with a stock build lacking that flag. Plan at **35 tok/s**, contingent on the faster build path. [S23] | **39.7 h** at 35 tok/s; reserve **47.6 h** with 20%. |

The time calculation is 5,000,000 / decode tok/s / 3,600. It is decode-only and assumes the 5M figure is counted in the serving model’s tokenizer. It excludes prompt prefill, reasoning tokens, verification, rejected generations, serialization, and manual review. The 20% reserve is planning overhead, not a measured factor. If Qwen3.8 reasoning is enabled, log total generated tokens separately from final-answer tokens; internal reasoning can increase time substantially beyond the 5M answer-token estimate.

## Why this ranking fits the workload

**IFBench is the closest public proxy for the 60K verifier-checked constraints.** Its paper defines 58 new, verifiable, out-of-domain constraints intended to test precise instruction-following generalization. It is more aligned than broad knowledge scores such as MMLU-Pro. Qwen3.8’s official table reports 79.5, compared there with Muse Glimmer at 77.0 and Qwen3.6-27B at 69.1. Meta’s separate comparison reports Muse 77.0, Gemma 4 31B 76.0, and Qwen3.6-27B 70.8. That second table’s methodology states it uses high reasoning for Muse, recommended thinking settings for the other models, and the most favorable self-reported or internal result for third-party models. Read these as useful screening evidence, not a controlled model bake-off. [S2, S6, S25–S26]

**Do not compare different instruction metrics as if they were the same scale.** Qwen3.5-35B-A3B’s official card reports IFEval 91.9, IFBench 70.2, and MultiChallenge 60.0. OLMo 3.1 32B reports IFEval 88.8 and IFBench 39.7. Mistral Small 3.2’s 84.78 is the vendor’s internal instruction-following accuracy; its 43.1 Arena Hard v2 and 65.33 WildBench v2 scores measure different tasks and protocols. [S8, S31, S36]

**There is no common public concise-English writing score for these models.** MMLU-Pro, agentic benchmarks, and tool-use results do not measure whether a teacher gives a clean two-sentence answer, preserves a checklist, or avoids adding an unwanted preamble. Use those benchmarks to shortlist models, then score writing with paired outputs from the actual prompts.

**The refusal evidence is incomplete.** Google says Gemma 4 keeps unjustified refusals low but publishes no rate for benign refusal. The Qwen and Muse cards do not report comparable benign over-refusal percentages. Mistral Small 3.2 reports fewer infinite/repetitive generations than 3.1, which is not a refusal measure. Screen benign prompts near safety boundaries separately and count false refusals. Do not infer refusal behavior from instruction-following scores. [S17, S24, S31]

## Hardware placement and serving

The target is one RTX 3090 with 24 GiB now, then two NVLink-connected RTX 3090s; the host has 256 GB RAM and runs llama.cpp/llama-swap natively on Windows. Use the GGUF candidates with **llama.cpp**, not Colibri: the model artifacts and reported 3090 measurements are GGUF/llama.cpp. Use one model at a time; the 4090s remain reserved for training.

File sizes below are decimal GB; the cards expose 24 GiB of physical VRAM each. For text-only generation, do not load multimodal projectors. A Q4_K_M model in the 16.8–19 GB range leaves several GiB for CUDA buffers and a short KV cache. Start with 4K context and one parallel slot for the roughly 512-token prompts. Do not set long-context or multi-slot values just because a model advertises a large maximum. A 1,024–2,048 context can work if the template and answer budget are fixed; 4K leaves room for prompt variation and template tokens.

For the top three Q4_K_M choices, place all model weights in the single 3090 and use 0 GB of host RAM for model-weight offload initially. The 256 GB system RAM remains available for the operating system, caches, and an offload fallback if a particular build consumes more VRAM than expected. The pair’s Q8 placements in the table split weights across both GPUs; they do not rely on host-RAM model weights.

| Candidate | Single 3090: recommended placement | Later 2×3090: Q8 option | Notes |
|---|---|---|---|
| Qwen3.8-27B | All Q4_K_M weights on GPU: 19 GB. Keep one slot and a 4K context. | ggml-org/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf, **28.6 GB** total; about 14.3 GB of file per GPU with an even split. [S4] | The ggml-org repository offers Q4_K_M and Q8_0, not Q5_K_M. |
| Muse Glimmer-30B | Meta’s Q4_K_M file: 16.8 GB. Do not load the vision projector for text-only answers. | bartowski/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q8_0.gguf, **29.6 GB** total; about 14.8 GB per card. [S28] | Meta’s own 24GB-targeted Q4 file reports average 1.0% degradation across 15 accuracy metrics versus full precision; this is an aggregate, not a constraint-specific quantization test. [S24, S27] |
| Gemma 4 31B | Q4_K_M: 18.3 GB. Q5_K_M: 21.7 GB and tighter on runtime/KV headroom, especially if other GPU processes are present. [S19–S21] | unsloth/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q8_0.gguf, **32.6 GB** total; about 16.3 GB per card. [S21] | Use a current llama.cpp CUDA build. The reported single-card fast path required all-quant Flash Attention support at build time. [S23] |
| Gemma 4 26B-A4B | Q4_K_M: 16.8 GB in the ggml-org conversion. [S22] | Q8_0: 26.9 GB in the same repo; about 13.5 GB per card. [S22] | 25.2B total / 3.8B active. All expert weights still need to reside in memory; active parameters mainly affect compute. |
| Qwen3.5-35B-A3B | Q4_K_M: 22 GB. This is a tight single-card fit; use short context, one slot, and be prepared to leave a small portion of the MoE layers in system RAM. [S9–S10] | Q8_0: 36.9 GB; about 18.5 GB per GPU before runtime buffers. [S11] | 35B total / 3B active. Do not infer that 3B active means only 3B weights need storage. |
| Mistral Small 3.2 24B | Q4_K_M: 14.3 GB; Q5_K_M: 16.8 GB. [S32–S33] | Q8_0: 25.1 GB, split across the two cards. [S34] | 24B dense, so its full quantized weight file is resident. |
| OLMo 3.1 32B | Q4_K_M: 19.5 GB. [S38–S39] | Q5_K_M: 22.9 GB. [S38] | 32B dense; plan Q4 on one card. The reviewed artifact page did not establish a Q8 placement. |

The pair’s 48 GiB is not one contiguous GPU allocation. llama.cpp must split weights and reserve per-GPU runtime/KV memory. NVLink improves communication for suitable split modes; it does not pool the two cards into a single 48 GiB device. Keep at least one slot at a short context for Q8 first, then widen only after measuring VRAM use. The host’s 256 GB RAM makes partial CPU offload feasible, but it changes generation speed; the rates below assume GPU-resident weights unless the cited run says otherwise.

## Candidate screen beyond the ranked three

| Candidate | Public task evidence | 3090 decode rate | Decision |
|---|---|---|---|
| **Qwen3.6-35B-A3B** — 35B total / 3B active; Apache 2.0. | The official card reports strong coding and agent scores, but no IFBench result for this 35B checkpoint. It is not evidence of equal constraint performance to Qwen3.8. [S12–S13] | A first-person RTX 3090 test reports **105.05 ± 3.49 tok/s** for a Q4_K_M run. That measurement is for a Q4_K_M build; the listed Unsloth artifact is UD-Q4_K_XL at 22.4 GB. Treat speed as a same-model reference, not an exact file match. [S14–S15] | Strong speed challenger, not a top quality teacher until the actual verifier set shows parity. |
| **Qwen3.5-35B-A3B** — 35B total / 3B active; Apache 2.0. | IFEval 91.9, IFBench 70.2, MultiChallenge 60.0 on its official card. This is a clear baseline, but below the Qwen3.8 reported IFBench figure. [S8] | No matched single-3090 Q4_K_M result was found. A published RTX 3090 run around 111 tok/s used MXFP4_MOE; for the listed Q4_K_M file, use only a broad **80–110 tok/s estimate** pending a real run. [S9–S10, S43] | Best throughput-oriented challenger for bulk rewrites, subject to a paired quality check. |
| **Gemma 4 26B-A4B** — 25.2B total / 3.8B active; Apache 2.0. | Google reports MMLU-Pro 82.6 and GPQA Diamond 82.3. The published direct IFBench comparison covers Gemma 4 31B, not this 26B variant. [S17, S25–S26] | No matched RTX 3090 run on the listed GGUF was found. **60–110 tok/s is a rough MoE estimate**, not a measurement. | Fast likely option for rewrite batches; do not assume its active parameter count predicts speed or output quality. |
| **Mistral Small 3.2 24B**, dense; Apache 2.0. | Vendor table reports internal IF accuracy 84.78%, Arena Hard v2 43.1%, and WildBench v2 65.33%. These are not IFBench scores. Its internal infinite-generation rate is 1.29%, down from 2.11% in 3.1. [S31] | No matched single-3090 result found. **45–60 tok/s estimate** from dense Q4 weight size. | Useful non-Qwen control for style and repetitive-output screening. |
| **OLMo 3.1 32B Instruct**, dense; Apache 2.0 with Ai2 Responsible Use Guidelines. | Official card reports IFEval 88.8 and IFBench 39.7. Ai2 publishes training/evaluation materials, but the constraint score is well below the top three. The card frames the model for research and educational use; check Ai2’s guidelines before commercial training use. [S35–S37, S42] | No comparable RTX 3090 measurement found. **30–40 tok/s estimate** for Q4_K_M based on weight size. | Transparent research baseline, not a top teacher by current IFBench evidence. |

No score in this table establishes concise English quality or no-refusal behavior. For all candidates, published benchmark scores are for the original or vendor-described model, not the exact Q4 GGUF conversion. Quantization can change close comparisons; only the Muse card gives the cited aggregate comparison of its 24GB-targeted quant.

## Workload recommendation

**60K constraint answers (~5M final answer tokens):** generate with Qwen3.8-27B. The IFBench evidence best matches this task. For the quality arm, begin with the model’s default xhigh reasoning setting, then parse and retain only the final answer; constrain the retained final answer to 96 tokens under the student tokenizer. Compare medium reasoning on a paired sample before lowering the effort. Qwen3.8 also supports a non-thinking mode, which is a candidate for simple rewrites after a quality check. Thinking may increase internal tokens without changing the final-answer budget. [S2]

**Judge:** use Muse Glimmer-30B as a separate model family for a sample and ambiguous semantic cases, because Meta explicitly intends it for LLM-as-a-judge and reports IFBench 77.0. Do not ask it to certify constraints that a deterministic verifier can check. Calibrate judge agreement on human-reviewed examples before relying on it. If its independent judgments disagree with the verifier or human review, keep those cases for manual adjudication. [S24–S26]

**20–40M concise rewrites:** default to Qwen3.8 while quality is the owner’s priority. It is slower than the sparse candidates but has the strongest directly relevant IFBench evidence. If throughput becomes limiting, compare Qwen3.5-35B-A3B and Gemma 4 26B-A4B in a blinded, matched subset, retaining source text and task form. Switch only if verifier pass rate, human pairwise preference, false refusal rate, and student-token length stay within predefined tolerances. Do not use Qwen3.8 to judge its own answers.

For both jobs, state the requested format in the prompt, ask for the answer only, strip any reasoning block before writing training rows, and retokenize final text with the student tokenizer. A teacher-model max_tokens cap does not guarantee a 96-token cap under the student tokenizer. Store validator outcomes and rejection reasons with each row so style filtering cannot hide a failed constraint.

## License and output use

The ranked models are published under Apache 2.0: Qwen3.8, Gemma 4, and Muse Glimmer. Meta’s Muse release also includes a separate usage policy; retain it with the model card when considering generated outputs. The shortlisted license texts do not state a special restriction on training a downstream model on generated outputs. Apache 2.0 for the model weights does not grant rights to prompts, source material, or other training inputs; review those independently. [S2, S17, S24, S27, S40–S41]

Qwen3.5, Qwen3.6, and Mistral Small 3.2 are also Apache 2.0. OLMo 3.1 is Apache 2.0, with the card referring users to Ai2’s Responsible Use Guidelines and describing research and educational use. Review those guidelines before any commercial training run. [S8, S13, S31, S36, S42]

## Evidence limits and next evaluation

1. Vendor IFBench values are not one common, independently run bake-off. The 76–77 Gemma/Muse difference is small; do not treat it as a certain quality ordering. Qwen3.8’s result is promising and task-aligned, but it also needs replication on the actual verifier set.
2. No source found reports a comparable benign false-refusal rate or concise-English writing score across the ranked models. Those are required local evaluation columns.
3. RTX 3090 speed results come from different hosts, CUDA builds, quant files, KV formats, and context lengths. The planning rate is a budget estimate, not a WRX80 promise. The Gemma report demonstrates a large build-flag effect; pin the Windows llama.cpp build and save its full startup log before a run.
4. All top-three speed figures are single-stream decode rates. Batch throughput for the 20–40M rewrite job may differ. No weights were downloaded, and no GPU job was run for this survey.

Before a full run, test a paired, blind sample from the real prompts with Qwen3.8, Muse, and Gemma at the intended reasoning settings. Include exact-format edge cases, benign prompts near refusal boundaries, and long prompts. Record verifier success, answer correctness, task-form preservation, refusal rate, student-token length, total generated tokens including discarded reasoning, human pairwise preference, wall time, and peak GPU memory. This is the minimum evidence needed to decide whether a faster bulk writer preserves the owner’s quality target.

## Dated primary-source register

Dates are publication or model-release dates when the source states them. Artifact and live-document pages without a publication date are marked “checked 2026-10-17.” GGUF files are cited as primary sources for file name and listed size only, not for unquantized model quality.

1. **2026-08-14 release line; checked 2026-10-17** — [Qwen3.8 official release history](https://github.com/QwenLM/Qwen3.8/blob/main/README.md). Qwen3.8-27B release and family timeline.
2. **2026-08-14 release line; checked 2026-10-17** — [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B). Parameter count, IFBench, license, thinking controls, and sampling settings.
3. **Artifact checked 2026-10-17** — [ggml-org Qwen3.8-27B GGUF tree](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/main). Q4_K_M and Q8_0 file listing and sizes.
4. **Artifact checked 2026-10-17** — [Qwen3.8-27B-Q4_K_M.gguf, pinned artifact](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/cc54a8a3955ee1a099011952d0ef2eab24a7eab3/Qwen3.8-27B-Q4_K_M.gguf). Exact 19 GB file.
5. **2026-08-17** — [Qwen3.8-27B one-RTX-3090 measurements](https://jonidimo.github.io/qwen38-3090-benchmark/benchmark.html). First-person llama.cpp benchmark and hardware/build conditions.
6. **2025-07-03** — [Generalizing Verifiable Instruction Following / IFBench](https://arxiv.org/abs/2507.02833). Benchmark paper describing 58 out-of-domain verifiable constraints.
7. **2026-02-16** — [Qwen3.5 release announcement](https://qwen.ai/blog?id=qwen3.5). Official model-family release.
8. **2026-02-24 release line; checked 2026-10-17** — [Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B). Parameter counts, IFEval, IFBench, MultiChallenge, and license.
9. **GGUF updated 2026-03-05; checked 2026-10-17** — [Unsloth Qwen3.5-35B-A3B GGUF repository](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF). Q4_K_M, Q5_K_M, and Q8_0 file sizes.
10. **Artifact checked 2026-10-17** — [Qwen3.5-35B-A3B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/main/Qwen3.5-35B-A3B-Q4_K_M.gguf). Exact 22 GB file.
11. **Artifact checked 2026-10-17** — [Qwen3.5-35B-A3B-Q8_0.gguf](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/main/Qwen3.5-35B-A3B-Q8_0.gguf). Exact 36.9 GB file.
12. **2026-04-16 and 2026-04-22 releases; checked 2026-10-17** — [Qwen3.6 official release history](https://github.com/AlibabaCloud-Official/Qwen3.6). Qwen3.6-35B-A3B and Qwen3.6-27B release dates.
13. **2026-04-16 release line; checked 2026-10-17** — [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). 35B total / 3B active and official benchmark table.
14. **Artifact checked 2026-10-17** — [Qwen3.6-35B-A3B GGUF tree](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main). Exact Q4_K_XL and Q5_K_XL files.
15. **2026; checked 2026-10-17** — [Qwen3.6-35B-A3B RTX 3090 operator benchmark](https://note.com/zephel01/n/n57ddf32000f2?hl=en-US). First-person llama.cpp Q4_K_M decode measurement and host conditions.
16. **Current release ledger; checked 2026-10-17** — [Google Gemma releases](https://ai.google.dev/gemma/docs/releases?hl=en). Gemma 4 release dates.
17. **Updated 2026-07-30** — [Google Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4). Sizes, MMLU-Pro, Apache 2.0, safety evaluation, and thinking controls.
18. **2026-07-02** — [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770). Primary architecture and training report.
19. **Artifact checked 2026-10-17** — [Unsloth Gemma 4 31B GGUF tree](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/main). Q4_K_M, Q5_K_M, and Q8_0 sizes.
20. **Artifact checked 2026-10-17** — [gemma-4-31B-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/main/gemma-4-31B-it-Q4_K_M.gguf). Exact 18.3 GB file.
21. **Artifact checked 2026-10-17** — [gemma-4-31B-it-Q8_0.gguf](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/main/gemma-4-31B-it-Q8_0.gguf). Exact 32.6 GB file.
22. **Artifact checked 2026-10-17** — [ggml-org Gemma 4 26B-A4B Q4_K_M artifact](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/blob/ae4d537a6345467d1c86bb5cc0d4505ff3ebe0f3/gemma-4-26B-A4B-it-Q4_K_M.gguf). Exact 16.8 GB file.
23. **2026-06-05** — [Google Gemma 4 quantization-aware training release](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/). Official quantized-checkpoint context.
24. **2026; checked 2026-10-17** — [Gemma 4 31B single-RTX-3090 operator report](https://github.com/noonghunna/club-3090/discussions/239). llama.cpp build flag, KV format, and reported throughput.
25. **2026-08 release line; checked 2026-10-17** — [Meta Muse Glimmer-30B model card](https://huggingface.co/meta-models/Muse-Glimmer-30B). Parameters, Apache 2.0, IFBench, safety description, and intended use.
26. **2026; checked 2026-10-17** — [Meta Muse Glimmer evaluation methodology](https://research.meta.ai/static/muse-glimmer-methodology). Benchmark settings, reasoning configuration, and third-party comparison caveats.
27. **Artifact checked 2026-10-17** — [Meta Muse Glimmer Q4_K_M GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/blob/main/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf). Exact 16.8 GB file.
28. **Artifact checked 2026-10-17** — [bartowski Muse Glimmer Q8_0 GGUF](https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF/blob/main/Muse-Glimmer-30B-Q8_0.gguf). Exact 29.6 GB file.
29. **2026-10-02; captured 2026-10-16** — [Muse Glimmer RTX 3090 reported run](https://llamaperf.com/model/muse?sort=context-asc). Raw user-reported Q4_K_M/llama.cpp result; one run, with provenance limitations stated in the entry.
30. **2025-01-30** — [Mistral Small 3 release](https://mistral.ai/news/mistral-small-3/). Official 24B Apache 2.0 baseline announcement.
31. **2025-06 release line; checked 2026-10-17** — [Mistral Small 3.2 24B model card](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506). Internal IF, Arena Hard v2, WildBench v2, repetition, and license.
32. **Artifact checked 2026-10-17** — [Unsloth Mistral Small 3.2 GGUF tree](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/tree/main). Q4_K_M, Q5_K_M, and Q8_0 sizes.
33. **Artifact checked 2026-10-17** — [Mistral Small 3.2 Q4_K_M GGUF](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/main/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf). Exact 14.3 GB file.
34. **Artifact checked 2026-10-17** — [Mistral Small 3.2 Q8_0 GGUF](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/blob/main/Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf). Exact 25.1 GB file.
35. **2025-11-20; updated 2025-12-12** — [Ai2 Olmo 3 and Olmo 3.1 release article](https://allenai.org/blog/olmo3). Model release and development details.
36. **2025-12 release line; checked 2026-10-17** — [Ai2 Olmo 3.1 32B Instruct model card](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct). IFEval, IFBench, Apache 2.0, and Responsible Use Guidelines.
37. **2025-12** — [Olmo 3 Technical Report](https://arxiv.org/abs/2512.13961). Model development and evaluation details.
38. **Artifact checked 2026-10-17** — [bartowski Olmo 3.1 GGUF tree](https://huggingface.co/bartowski/allenai_Olmo-3.1-32B-Instruct-GGUF/tree/main). Q4_K_M and Q5_K_M files.
39. **Artifact checked 2026-10-17** — [Olmo 3.1 32B Q4_K_M GGUF](https://huggingface.co/bartowski/allenai_Olmo-3.1-32B-Instruct-GGUF/blob/main/allenai_Olmo-3.1-32B-Instruct-Q4_K_M.gguf). Exact 19.5 GB file.
40. **2023-11-13** — [Instruction-Following Evaluation for Large Language Models / IFEval](https://arxiv.org/abs/2311.07911). Primary benchmark paper for verifiable instruction-following evaluation.
41. **Current policy; checked 2026-10-17** — [Meta Muse Glimmer usage policy](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/blob/main/USAGE_POLICY.md). Separate policy accompanying the Muse model-card Apache 2.0 license.
42. **Current guidelines; checked 2026-10-17** — [Ai2 Responsible Use Guidelines](https://allenai.org/responsible-use). Referenced by the Olmo 3.1 model card.
43. **2026-06-27** — [Qwen3.5-35B-A3B on an RTX 3090](https://smeltcore.com/recipes/qwen3-5-35b-rtx-3090/). Operator-reported MXFP4_MOE throughput; this is not the Q4_K_M artifact recommended above.
44. **2026-03-16** — [Mistral Small 4 announcement](https://mistral.ai/news/mistral-small-4/). Official release and open-weight status.
45. **Model card checked 2026-10-17** — [Mistral Small 4 119B A6B model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603). Total and active parameters, Apache 2.0 license, and model description.
46. **Model card checked 2026-10-17** — [Mistral Medium 3.5 128B model card](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B). Dense parameter count and license terms.
