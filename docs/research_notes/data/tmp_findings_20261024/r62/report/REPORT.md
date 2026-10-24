---
title: Teacher scoring: units and rubric
summary: What each teacher number means (bits/byte, nats, top-32 mass, tokens/s, GB, paired interval), the pass/fail rule used to pick the teacher, and the current scores. Scores measure how well a teacher predicts text, not how much it helps a student.
---
Updated 10:1x PM PDT, Oct 23. Full evidence, tokenizer work and the Engram/MoE plan: [Distillation teacher research](distillation-teacher-research-20261023.html). This page only defines the measurements and the decision rule.

## What is scored
- **Test text:** 48 held-out windows = 40 FineWeb-Edu documents (first 1,024 bytes each) + 8 Wikipedia windows, **46,621 original UTF-8 bytes** in total. Every teacher sees the same windows, each starting with a beginning-of-text token and tokenised by the teacher's own tokenizer.
- **What it does not measure:** whether a student learns better from this teacher. It measures how well the teacher itself predicts web text. The student trial (same tokenizer, distillation vs plain cross-entropy at equal steps) is what decides benefit, and no student has been trained against a new teacher yet.

## Units
| Number | Unit and formula | How to read it |
|---|---|---|
| **bits/byte (bpb)** | total bits of surprise over all scored tokens ÷ **original UTF-8 bytes** of the text (never an average of per-document values) | Lower is better. Bytes are the denominator because teachers have different tokenizers, so per-token loss cannot be compared. 0.80 bpb means a 1,000-byte passage costs about 800 bits to encode. Nats/byte = bpb × 0.693. |
| **paired interval** | 95% interval from a bootstrap over the same 48 windows, applied to the *difference* between two teachers | If the interval contains 0, the 48 windows cannot separate the two. Half-width is about 0.03 bpb for the top tier. |
| **mean token entropy** | nats per scored token, averaged over positions | How spread out the teacher's predictions are on average. |
| **top-32 / top-64 mass** | probability the teacher puts on its 32 / 64 most likely tokens, mean and median, split by position (0-2, 3-15, 16+) | How much of the distribution a cache storing only the top 32 would keep. Rule: median top-32 mass of at least 0.90 (9B measured 0.952; Flash-Next 0.973). |
| **projected mass** | share of teacher probability that lands on a target token in our tokenizer after mapping | Only counts where token boundaries line up: 81.6% of student positions today, 90.8% at 16K. Not yet in the bake-off script. |
| **tokens/s** | (prefill + logit tokens) ÷ seconds, warm-up excluded | Scoring speed, not chat speed. 41.6 M tokens must finish in 24 h, so the floor is **481 tokens/s**. |
| **GB** | peak GPU memory (or process memory on the Mac) | Must fit one 24 GB card with no paging. |

## The rubric (written before the 9 PM numbers, so it cannot be fitted to them)
A teacher qualifies for the frozen test only if **all** hold:
1. All weights sit on one 24 GB GPU with no paging, and bpb is re-scored on that route.
2. It scores at least **481 teacher tokens/s** on that route.
3. Its bpb is **not separated** from the best qualifier by the paired interval.
4. Median top-32 mass is at least 0.90.

Ties break on tokens/s, then tokenizer fit, then reuse of an existing cache. **Licence is not a gate** (your rule: private fair use only). A larger teacher replaces the 9B for later rows only if a clean one-GPU score separates it from the 9B and passes the speed floor.

## Current scores (MEASURED, same 48 windows)
| Teacher | bpb | Memory / route | Tokens/s | Meets one-GPU + speed gates |
|---|---|---|---|---|
| Qwen3.8 Flash-Next (post-trained) | 0.6581 | Mac, 4-bit | 321 | No (Mac only) |
| Nemotron | 0.6679 | 118 GB bf16 on the Mac | not a one-GPU route | No (needs about 60 GB) |
| Qwen3.5-35B-A3B | 0.6698 | 4-bit + paged experts | 49-62 | No |
| Gemma-4-26B-A4B | 0.6704 | 4-bit + paged experts | 49-62 | No |
| **Qwen3.5-9B-Base** | **0.7952** | 19.2 GB bf16, one 24 GB card | **1,039-1,053** | **Yes: teacher of record** |
| Qwen3.5-0.8B-Base | 0.924 | small | not recorded here | Not applicable (smallest rung of the size ladder, 0.129 bpb worse than the 9B) |

How to read it: the top four are a statistical tie (every paired interval contains 0), so the 48 windows cannot rank them. The 9B is 0.125 to 0.137 bpb worse than that tier and every paired interval excludes 0. The 9B is chosen because it is the only one with a clean one-GPU route at the required speed, not because it is the best predictor. Its cache is 14 of 153 chunks verified; the RunPod pod driver and the WRX 4090 route are both filling it (a 4090 is not free until the dense control runs finish).

## Open items
- Scores for Qwen3.5-2B and 4B are in the full report.
- A clean one-GPU score for the 35B-A3B, Gemma or Nemotron would let them re-qualify; blocker is route and speed, not measured quality.
- Distillation benefit is untested until the student trial runs on the cache.
