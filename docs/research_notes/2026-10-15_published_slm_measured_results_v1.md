# Tensor64: five actual published SLMs on the existing quality suite (2026-10-15)

**MEASURED-HOST only, not physical N64 throughput, not official vendor-benchmark reproduction.** Actual full original published model weights were loaded separately in installed MLX LM 0.32.0 on Apple Silicon. Hugging Face commit-pinned model files were SHA256 checked against repository LFS object hashes. No training, quantization, server restart, WRX80 GPU or SC64 activity. Existing Herdr, tape and agent workloads preserved.

## 600-question existing Tensor64 factual suite

`experiments/t64_quality/factual_likelihood_v1/items_v1.jsonl`, original unchanged. Balanced 100 each for science, geography, history, everyday, language and arithmetic. Five-choice cases produce a mean **24.5167%** chance level. Prompts are **zero shot**, not MMLU or official ARC leaderboard protocol.

| Real model | Full answer-text likelihood, plain | Answer text, official chat | Answer-letter, corrected plain | Answer-letter, official chat |
|---|---:|---:|---:|---:|
| IBM Granite 4.0-H-350M | **55.5%** | **43.5%** | **47.2%** | 39.2% |
| LiquidAI LFM2.5-230M | 30.7% | 33.5% | 26.7% | **46.3%** |
| Falcon-H1-Tiny-90M | 37.5% | 30.3% | 33.2% | 30.2% |
| SmolLM2-135M-Instruct | 36.7% | 33.2% | 24.5% | 22.7% |
| Mamba-130M (base) | 37.7% | unavailable | 25.3% | unavailable |

- Answer-text method: gold choice maximizing **mean conditional log probability per continuation token**, also stores separately the sum-logprob accuracy, so answer length effects can be inspected. Each model saw all 600 unchanged questions in each supported framing, all with 0 failed questions.
- Answer-letter method: include all options A..E in the prompt, gold-independent deterministic rotation by item ID/seed 1996, score the single next letter, not the natural-language choice phrase. **All 2,458 option continuations per 600-item arm are one token** for every completed model/style; every completed arm has 600 valid questions and no scored failures.
- **Protocol correction:** the first plain-letter pass inadvertently duplicated the `Answer:` marker. All plain-letter scores above come solely from the later corrected `letters_plain_corrected_20261015_d` private capture, not the superseded plain arm in `letters_20261015_c`. The chat arm was unchanged and valid. A six-test regression suite now detects the duplicate.
- Mamba is the published FP32 pretrained base model; it does not supply a chat template. All other evaluated original checkpoints are BF16, not N64 INT4.
- Chat-letter LiquidAI vs IBM difference is **+7.17 percentage points** for LiquidAI, paired 4,000-replicate bootstrap interval **[+2.67, +11.83] pp** (600 same questions, 122 Liquid-only correct versus 79 IBM-only correct). This does not establish dominance outside this particular zero-shot protocol.

The ranking changes substantially with prompt, model-specific chat template, natural-text answer likelihood and standardized letter selection. **Do not collapse these into a single weighted leaderboard** without a preregistered task construct. IBM shows the strongest raw zero-shot answer-text factual likelihood. LiquidAI leads in the chat-letter instruction-oriented view, consistent with its publisher's greater emphasis on instruction following. These are *different tested abilities*.

## Other existing Tensor64 suites, with explicit limits

- We also scored a fixed 30-item sampled subset each of factual `retro_eval_300_v3` anchors, 128 English facts, and 100 free-form items using length-normalized reference-answer-vs-rotated-other answer likelihood. Those fractions are **weak diagnostic preference**, not generative factual correctness, and must not enter a certified scorecard.
- The 300-item retro suite is frozen but **not human-gold certified**; all rows need adjudication, so it is wrong to advertise accuracy on all 300. The 128 English set has freeform gold rather than objective multiple-choice distractors.
- Deterministic greedy generation (maximum **48 new tokens**) ran on eight fixed English-facts prompts and four N64-embodiment prompts per model: **12 per model, 0 runtime errors**. Raw responses were saved privately, **not automatically judged**. A small manual inspection surfaced errors and false confidence in published models: IBM incorrectly described the N64 Expansion Pak as storage; LiquidAI falsely claimed ice is denser than water; Falcon answered Uranus rather than Saturn; SmolLM2 invented a planet name; Mamba gave repetitive or erroneous text. The small sample and hard generation cap prohibit calibrated error-rate claims.
- Ultra N64-embodiment tests assume a separately trained/instructed first-person console persona. Unprompted general published SLMs are not expected to share that identity; those samples are *qualitative integration probes*, not a fair model architecture ranking.

## Vendors' own evaluation protocols are meaningfully broader

- IBM Granite 4.0-H-350M official card (https://huggingface.co/ibm-granite/granite-4.0-h-350m) reports MMLU 5-shot **36.21**, MMLU-Pro 5-shot-CoT **14.38**, IFEval strict average **61.63**, GSM8K 8-shot **39.27**, HumanEval pass@1 **38** and BFCL v3 **43.32**. The table also covers multilingual and safety.
- LiquidAI LFM2.5-230M official card (https://huggingface.co/LiquidAI/LFM2.5-230M) reports MMLU-Pro **20.25**, IFEval **71.71**, IFBench **38.40**, Multi-IF **37.70**, BFCL v3 **43.26** and BFCL v4 **21.03**, plus GPQA and task-oriented agent benchmarks.
- These numbers are **vendor-reported under possibly different protocols**. Neither exact task samples nor the decoding/scorers was rerun by this study, and published MMLU cannot be equated to MMLU-Pro or to the Tensor64 600-question sample.

## Smallest useful improved suite

1. **Keep the existing 600 source-ID-pinned MC benchmark** as a low-cost reproducible diagnostic, with a primary clearly specified letter-answer protocol and separately reported free-text answer-likelihood, both in native chat versus shared plain framing.
2. **Integrate official deterministic IFEval scorer** (not a handwritten approximation) for a clean instruction-following dimension; add a 5-shot MMLU task or MMLU-Pro with authentic prompting and a small BFCL/tool or HumanEval+ control. The publishers both emphasize these abilities. Treat each as a separate output axis.
3. **Human-adjudicate** the retro/N64 identity/abstention and conversational memory suites, enforce no-training/exclusion and source-disjoint heldout evidence, use a frozen compact grading rubric. Do not rank on unadjudicated question-answer overlap.
4. For each checkpoint architecture, *separately* measure numeric-fidelity after INT4/INT2 conversion and actual physical N64 latency, RDRAM footprint and PI bytes/token. A BF16 Mac quality score does not prove hardware feasibility.

The short protocol guide is `docs/research_notes/2026-10-15_published_slm_eval_suite_review.md`. Source and aggregate results are in this repository; full scored question records and generated responses remain private under `Tensor64-Private/working/t64q1/checkpoints/eval_published_v1`. Repeat evaluation via `experiments/open_checkpoints/eval_published_slm_v1.py`, `eval_published_slm_letters_v1.py` and `generate_published_slm_samples_v1.py`. The machine-readable public-safe aggregate is `docs/research_notes/2026-10-15_published_slm_eval_aggregate_v1.json`.
