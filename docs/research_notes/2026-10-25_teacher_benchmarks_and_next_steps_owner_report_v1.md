---
title: Teacher models: benchmarks, options and next steps
summary: What public benchmarks (Artificial Analysis, Arena, vendor cards) and our own research runs say about distillation teachers, why none of them picks the winner, and the recommended next steps.
---
Written 2026-10-25 00:05 PDT from research done Oct 24 (web surveys accessed Oct 24, our own scores, the ChatGPT research runs and Luna web surveys). I ran no new web searches today. Nothing here runs a model or spends anything.

## Short answer
- No public benchmark picks our teacher. Artificial Analysis, Arena and the vendor cards score hosted, chat-tuned versions. The models we would distill from are mostly raw "base" checkpoints, and the vendors publish different tests with different settings, so the numbers cannot be lined up.
- Our own comparison (how well each model predicts held-out text, in bits per byte) had the top four teachers tied within its noise (about 0.03 bits per byte). It could not separate them.
- The decision that counts is how much a small Tensor64 student improves when taught by that teacher, compared with an identical student trained without a teacher, per GPU hour spent. Public scores only shortlist.
- The test sets for that comparison are now staged. What is missing is a measured one-card fit and scoring speed for each contender, and the go-ahead to use the GPUs for scoring.

## What the public benchmarks say
| Source | What it covers | What it tells us |
|---|---|---|
| [Artificial Analysis](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v4-3) (index v4.3) | Hosted chat/reasoning versions: Qwen3.8-Flash-Next 40; Qwen3.8-27B 34 (at its strongest setting) down to 20 (no reasoning); Qwen3.6-27B about 21; Qwen3.5-35B-A3B about 19; Gemma 4 26B-A4B about 17; Nemotron-3.5-Lightning 13; Qwen3.5-9B 11-13; Nemotron-3-Nano-4B 5. No score found for Ling, Granite, OLMo or Apertus. | A rough capability ranking of the chat versions. Not the base checkpoints, and not how well a model teaches. Speeds shown there are provider behaviour, not ours. |
| [Arena (blind human votes)](https://arena.ai/leaderboard/chat/text?license=open-source) | Oct 22: Qwen3.8 and Gemma 1437 (overlapping intervals), Qwen3.5-35B 1394, Lightning NVFP4 1353, Granite 8B 1304. | Chat-style preference only. Weak signal for next-token teaching quality. |
| Vendor cards | MMLU-Pro, GPQA, IFBench and others, each with its own shot count. For example Nemotron-3.5-Lightning base: MMLU-Pro 67.5, GSM8K 91.7 ([report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)); Ling-3.0-flash-base: MMLU-Pro 67.7 ([card](https://huggingface.co/inclusionAI/Ling-3.0-flash-base)); Gemma 4 26B-A4B: MMLU-Pro 82.6 (chat-tuned numbers, [card](https://huggingface.co/google/gemma-4-26B-A4B)). | The Qwen base cards publish none. The old easy tests (HellaSwag, WinoGrande, PIQA) differ by about one point across 30B-class models, so they cannot separate teachers. |
| Others (LiveBench, Epoch, SemiAnalysis InferenceX, OpenRouter, the retired Open LLM Leaderboard) | Capability priors, datacenter serving speed or adoption. | Not usable for a 24 GB card or for base-model quality. Community llama.cpp speed reports are the closest to our case. |

Sources with every number are in the [candidates report](2026-10-24_teacher_candidates_report_v1.md), the [public benchmark audit](2026-10-24_teacher_benchmarks_web_luna_v1.md) and the [fresh evaluation report](2026-10-24_teacher_selection_v3_fresh_eval_report.md).

## What we measured ourselves
48 held-out text windows, bits per byte (lower is better); four-bit versions of the big models cost about 0.001.

| Model | Bits per byte | Note |
|---|---|---|
| Qwen3.8-Flash-Next | 0.6581 | Chat-tuned, too big to fit one 24 GB card |
| Nemotron-3.5-Lightning-30B-A3B-Base | 0.6679 | |
| Qwen3.5-35B-A3B-Base | 0.6698 | 0.6705 as a four-bit file on the WRX80 |
| Gemma 4 26B-A4B | 0.6704 | Which version (base or chat-tuned) was scored is unresolved |
| Qwen3.5-9B-Base | 0.7952 | Old default teacher, now just one contender |

## The contender field (new or recent open models)
- **Large base models that probably fit one card at four bits:** Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning-30B-A3B-Base, Gemma 4 26B-A4B.
- **Fast or small bases:** [LFM2.5-8B-A1B-Base](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base) and the new [LFM2.5-24B-A2B-Base](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base) (same tokenizer, so a clean size comparison), [OLMo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B), Ling-3.0-tiny-base, Gemma 4 12B, Granite 4.1 8B.
- **Chat-tuned track, kept separate:** Qwen3.6-27B, Qwen3.8-27B, Nemotron-3-Nano-4B, Dory1.0-4B. These are never ranked against the bases.
- **Too big for one 24 GB card:** Qwen3.8-Flash-Next (the best scorer), Kolibri-1, Ling-3.0-flash-base, Step-3.5-Flash-Base, DeepSeek V4.
- **Tokenizer fit with our student:** the Qwen family shares one tokenizer (best fit, about 91% of student token ends line up at 16K). Nemotron is about a point behind, Gemma about 2.5 points behind. LFM lines up 81.4% at 8K and 88.6% at 16K, and has a special-token problem that needs a rule before any scoring.

## Findings from the research runs
- **Model sweep (ChatGPT, checked by t64-codesign):** added LFM2.5-24B, Ling-tiny and Dory as candidates; reproduced the LFM tokenizer numbers; found a special-token hazard (LFM padding and end-of-text ids collide with our student ids) and a text-only fix that is implemented but not yet used. Only about 79% of LFM positions are usable for distillation, similar to Qwen and Nemotron.
- **Do teachers need to be mixture-of-experts or have memory tables? No.** We can train our own experts and Engram tables end-to-end on ordinary text; copying a teacher's expert numbers has no meaning. Whether teacher outputs help those parts is a later, separate test. Details: [study](chatgpt_d06_moe_engram_teacher_use_20261024/moe_engram_teacher_use_v1.md).
- **How many training runs to trust a result:** two seeds can never confirm a win; plan 3 then 5 then 8 paired seeds with one main comparison.
- **Literature:** the strongest teacher is not automatically the best teacher (size gap, entropy and top-k coverage matter), which is why the student test decides.

## Recommended next steps
1. **Allow scoring only** (no distillation runs, no cache build) of the five best contenders on the staged test sets, after a measured one-card fit check for each: Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning, Gemma 4 26B-A4B (base), LFM2.5-8B (plus 24B as the size comparison) and OLMo-Hybrid-7B. Earliest GPU slot: the dense card frees about 1:30 AM PDT on Oct 25 (the other long run ends about 3 AM), then the throughput test and the rescoring also want a card. Hours are set by the fit check, not guessed here.
2. **Resolve before scoring:** which Gemma version was scored earlier; confirm the Nemotron snapshot; pick the LFM special-token rule (text-only is proposed).
3. **Shortlist at most two teachers**, then train the identical fresh student three ways: without a teacher (the baseline), and with each teacher, over 3, then 5, then 8 paired seeds, one main comparison, decided by gain per GPU hour.
4. **Chat-behaviour track:** run IFEval and MixEval on the chat-tuned models only to describe them. Do not rank them against bases.
5. **Skip paid judges** (MT-Bench, AlpacaEval, Arena-Hard) and do not rank by Artificial Analysis alone.

## What is ready and what is not
- Ready: test sets of 499 plus 2,499 documents (five domains; CORRECTED 2026-10-25 02:2x PDT: the earlier wording "no overlap with training roots" was wrong for the larger set, because 79 of its 2,499 documents (4.3% of bytes, mostly books) share 80 or more phrases with the main training corpus, so student results will be reported both on the full set and without those documents, while teacher-only scoring is unaffected; the retro-gaming domain is absent and will be reported as absent); the paired-seed analysis tool; the pre-set rules.
- Not ready: measured one-card fit and speed for each contender; the owner's go-ahead for GPU scoring; the third Luna code job and the scorer seed extension (queued).

## Decisions needed from you
- Allow GPU teacher scoring (scoring only) once a 4090 is free? My default is yes, after the fit check.
- Is the contender list above right (in particular dropping the 9B's special status)?

Full source documents are in docs/research_notes: [v3 fresh evaluation report](2026-10-24_teacher_selection_v3_fresh_eval_report.md), [candidates report](2026-10-24_teacher_candidates_report_v1.md), [public benchmark audit](2026-10-24_teacher_benchmarks_web_luna_v1.md), [model sweep dispositions](2026-10-24_chatgpt_queue_b_disposition_v1.md), [v2 to v3 reconciliation](2026-10-24_teacher_v2_v3_reconciliation_v1.md).
