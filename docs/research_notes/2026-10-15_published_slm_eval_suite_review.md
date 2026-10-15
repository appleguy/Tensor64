# Tensor64 Ultra: published SLM eval-suite audit (2026-10-15)

**Scope:** Five *published, actual pretrained checkpoints* (Falcon-H1-Tiny-90M-Instruct, SmolLM2-135M-Instruct, IBM Granite 4.0-H-350M, LiquidAI LFM2.5-230M, Mamba-130M). No synthetic substitute, parameter-count proxy, or N64 quantized checkpoint. Compare quality independently of previously simulated N64 performance.

## Findings about the current Tensor64 suites

- `experiments/t64_quality/factual_likelihood_v1/items_v1.jsonl`: **600 source-traceable multiple-choice questions**, 100 per category (science, geography, history, everyday, language, arithmetic), primarily public ARC-Easy/test. Mean chance rate **24.5167%** because some are five-way questions. The existing scorer computes per-choice summed and length-normalized log-likelihood in two text framings. It is useful for *paired diagnostic comparisons*, but does not equal MMLU, an official benchmark, unconstrained generation, or calibrated assistant quality. Because the data are public, published SLM checkpoint training overlap cannot be ruled out.
- `training_material/retro_eval_300_v3.jsonl`: 300 frozen original retro-oriented questions, with 150 anchor items, 90 paraphrases, 30 multiturn and 30 abstention. `human_gold_certified=false` in the frozen lock; every item still requires adjudication. Do NOT promote mean reference-likelihood or word-matching against this set to a certified gold accuracy. Keep its 2002-era knowledge and calibrated abstention objectives: these are central to Ultra, but they need clean gold.
- `experiments/t64_quality/eval_english_facts_128_v1.jsonl`: 128 frozen English factual prompts; currently associated with Tensor64-specific PyTorch model loading and handwritten qualitative criteria. Read-only answer-vs-borrowed-reference likelihood on a small subset is **not** generative correctness.
- `persona/ultra/eval/ultra_embodied_n64_eval_40_v1.jsonl` and 120-style eval: identity/persona tasks, not straightforward objective pass/fail without a human-approved rubric. These are only relevant when a model is instructed or trained to embody Ultra, not as a fairness penalty on a pretrained general-purpose SLM.

## What IBM and LiquidAI publish

**IBM Granite 4.0-H-350M:** The official instruct model card reports MMLU 5-shot **36.21**, MMLU-Pro 5-shot CoT **14.38**, IFEval strict instruct **67.63** and prompt **55.64** (61.63 reported average), GSM8K 8-shot **39.27**, HumanEval pass@1 **38**, and Berkeley Function Calling Leaderboard v3 **43.32**. It also includes BBH, coding, multilingual, and safety tasks. See https://huggingface.co/ibm-granite/granite-4.0-h-350m at pinned revision 3b17b717b8f2f5d305b0a92c1491e239aeda19c8. IBM's primary suggested inference path uses the checkpoint's chat template. Benchmarks are *vendor-reported*, not local reproductions.

**LiquidAI LFM2.5-230M:** The official card reports GPQA Diamond **25.41**, MMLU-Pro **20.25**, IFEval **71.71**, IFBench **38.40**, Multi-IF **37.70**, BFCL v3 **43.26**, BFCL v4 **21.03**, plus long tool-use tasks. It recommends checkpoint-specific chat templating. See https://huggingface.co/LiquidAI/LFM2.5-230M at pinned revision 40cb2ad3b3044d5a41eee083a6103c8b523afa45. Its table independently lists Granite 4.0-H-350M results for related benchmarks, but the precise run/prompt/metric equality is not established merely from the aggregate table.

**Important:** Official reported MMLU and MMLU-Pro are NOT interchangeable tasks, and IFEval variants/decoding/scoring differ. Neither vendor table can substitute for running the same harness on the same checkpoints.

## Improved evaluation protocol (minimal, reusable, no new scoring framework)

**Tier A: shared objective paired checkpoints.** Keep the existing 600 source-pinned MC items and original IDs, but freeze *two separate* zero-shot views:
1. Full choice-text conditional likelihood, reporting both mean/token and summed likelihood, plain and model-official chat prompt where available. This is the existing `mc_metrics` function reused by `experiments/open_checkpoints/eval_published_slm_v1.py`.
2. Letter-choice likelihood: write all options into the prompt, deterministic gold-independent answer-order rotation, then score the corresponding A/B/C/D/E continuation token. Use `experiments/open_checkpoints/eval_published_slm_letters_v1.py`. This is a closer structural analogue to standard multiple-choice academic prompting and tests instruction-following/prompt framing. Still not a licensed official MMLU/ARC benchmark reproduction.

Report metrics by *category*, decoding format, tokenizer, benchmark seed, exact checkpoint SHA, sample counts and number of evaluation failures. Differences in ranking are information rather than an invitation to post-hoc choose the metric most favorable to a model. Use paired bootstrap per-item confidence intervals for primary cross-model contrasts.

**Tier B: standard external published coverage.** The next *smallest useful* step is a pinned standardized `lm-evaluation-harness` implementation of ARC-Easy/Challenge, MMLU (5-shot) or MMLU-Pro (with exact few-shot/CoT protocol) and deterministic official IFEval strict scoring, plus a small code/tool-call control (HumanEval+ or BFCL). Add IFBench/Multi-IF selectively if constrained-format reliability is a bottleneck. Use the official scorer/task definitions; do not manually approximate IFEval and call the result official. Preserve a private cold holdout; do not make benchmark prompts part of training.

**Tier C: product tasks, separately adjudicated.** Human-approve the 300 retro facts/abstention/multiturn rubric; create truly new sourced tasks, require concise correct answers, refusal calibration when an answer is unknowable, retro hardware competence, N64-first-person persona when instructed, and long effective-context retrieval. Blind qualitative pairwise ranking requires a frozen rubric and judge/human review. Treat reference NLL and borrowed-wrong preference fractions as exploratory only.

**Deployment Pareto (separate, not one capability number).** Every finalist gets physical N64 real-token/s, prefill cost, RAM peak, compressed KV/SSM state, PI stream bytes, numerical deviation from published checkpoint and a separate quality re-eval after actual INT4/INT2 conversion. Strong hosted BF16 quality doesn't imply deployable 1.0–1.5 tok/s on physical N64.

## Important scoring and reliability controls

- Current published-model probe is teacher-forced next-token conditional likelihood from **actual original safetensors** (BF16 instruct checkpoints, FP32 Mamba-130M), not generation correctness or an official ARC/MMLU leaderboard.
- Plain prompt vs published chat template is an experimental factor, not an architectural quality property. Base Mamba has no official chat template. Compare on an identical item set, label missing modes.
- Each answer-letter candidate is tokenized separately, and the resulting continuation token counts are stored; if some letters use multiple tokens, report normalized and summed separately. The order rotation cannot depend on the gold label.
- Publication/release permissions, benchmark terms, training contamination, quantization numerical equivalence, uncertainty and hidden evaluation contamination remain independently gated.
- Evaluation artifacts are private under `/Volumes/NVM/Tensor64-Private/working/t64q1/checkpoints/eval_published_v1`. Do not add raw source questions, model responses, private checkpoint weights or captured telemetry to Git.
- Keep source code and aggregate findings on `main`; do not edit or restart busy Tensor64 console, Mac Colibri, Herdr, tape, WRX80 GPU/model owners or other workers.

## Repro

```bash
.venv/bin/python experiments/open_checkpoints/eval_published_slm_v1.py --models ibm,liquid,falcon,smol,mamba --per-category 100 --freeform 30 --retro 30 --english 30 --styles plain,chat --output <NEW_PRIVATE_DIRECTORY>
.venv/bin/python experiments/open_checkpoints/eval_published_slm_letters_v1.py --models ibm,liquid,falcon,smol,mamba --styles chat,plain --out <NEW_PRIVATE_DIRECTORY>
.venv/bin/python -m unittest experiments.open_checkpoints.test_eval_published_slm_v1 -v
```
