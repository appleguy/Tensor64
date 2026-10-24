---
title: Teacher candidates: dates, public benchmarks, GPU fit, tokenizers
summary: Release dates, published benchmark numbers, eight extra candidates, assistant-behavior tests, why measured speeds differ, tokenizer advice. GPU-fit and distillation-speed measurements are running on the idle 4090 and will be added to this page.
---
Updated 10:0x AM PDT, Oct 24. Evidence: Luna web survey (REPORTED: vendor cards, accessed Oct 24; file 2026-10-24_teacher_public_facts_luna_v1.md) and our own scores (MEASURED, 48 held-out windows, 46,621 bytes). Nothing here is a run of the public suites by us. GPU-fit section is PENDING.

## Short answer
- No teacher ranks above the others on public data: vendors publish different benchmarks with different shot counts, and most Base cards publish none. Our own bits/byte score is the only like-for-like comparison, and the top four are statistically tied.
- Best tokenizer family for an 8K-16K student: the Qwen family (one shared 248,044-entry byte-level BPE). Nemotron is about 1 point behind and needs its own projection map; Gemma is about 2.5 points behind.
- The 9B stays the teacher of record only because it is the one teacher with a measured one-GPU route above the speed floor. A better teacher needs a clean one-card score (running now).

## Release dates and published benchmarks (REPORTED)
| Teacher | Released | Size / type | Stage, license | Published numbers (protocol as published) | Our bits/byte (MEASURED) |
|---|---|---|---|---|---|
| Qwen3.5-9B-Base | Feb 26 | 9B dense, hybrid DeltaNet+attention | Base, Apache-2.0 | none on the Base card | 0.7952 |
| Qwen3.5-35B-A3B-Base | Feb 24 | 35B / 3B active MoE | Base, Apache-2.0 | none on the Base card | 0.6698 (paged 4-bit, slow route) |
| Qwen3.8-Flash-Next | Aug 24 | 125B core, 6B active | Post-trained, Qwen community | GPQA Diamond 91.7, IFBench 81.3 (shots unstated) | 0.6581 (Mac 4-bit) |
| Nemotron-3.5-Lightning-30B-A3B-Base | Aug 5 | 30B / 3B active; 23 Mamba-2 + 23 MoE + 6 attention layers | Base, OpenMDW-1.1 | family table: MMLU 78.59, MMLU-Pro 67.94 (5-shot), GSM8K 91.28 (8-shot), HumanEval 77.44; the table does not say Base or tuned | 0.6679 (Mac bf16) |
| Gemma 4 26B-A4B | Mar 12 | 25.2B / 3.8B active MoE | INSTRUCTION-TUNED, Apache-2.0 | MMLU-Pro 82.6, GPQA Diamond 82.3 | 0.6704 (paged 4-bit) |
| Qwen3.8-27B | Aug 5 | 27B dense | Post-trained, Apache-2.0 | GPQA Diamond 89.2, IFBench 79.5 | not scored (dropped by you) |
| Ling-3.0-flash-base | Aug 11 | 124B / 5.1B active | Base, MIT | MMLU-Pro 67.74 (5-shot) | not scored |
| Apertus v1.5 8B Base | Sep 23 | 8B | Base, Apache-2.0 | gated card, nothing found | not scored |
| Granite 4.1 Base 3B/8B/30B | Apr 6 | dense | Base, Apache-2.0 | MMLU 66.5 / 73.6 / 78.4 (5-shot) | not scored |
Caveat worth acting on: Gemma 4 26B-A4B is an instruction-tuned checkpoint, so our 0.6704 is not a base-model number; compare it with Flash-Next, not with the bases. Public numbers above come from different tasks and shot counts and are not ranked against each other.

## Other candidates not on our list (ranked, REPORTED, none scored)
1. OLMo-Hybrid-7B (Jan 28): open base and lineage; ~3.5 GB at 4-bit; byte-level BPE 100,278.
2. Qwen3.6-27B (Apr 21): post-trained, same Qwen tokenizer; ~13.5 GB at 4-bit.
3. Nemotron-3-Nano-4B (Mar 7): post-trained, 131,072 BPE; cheap assistant-behavior control.
4. Qwen3-Coder-Next-Base (Feb 1): 80B/3B active, code-skewed, ~40 GB: needs offload.
5. Kolibri-1 (Oct 2): 78B, German/English reasoning, assistant-tuned, ~39 GB.
6. DeepSeek-V4-Flash-Base (Apr 22): 284B, ~142 GB: too large.
7. Mistral Small 4 (Mar 16): 119B, ~60 GB: too large.
8. GLM-5.3-Flash (Aug 25): 320B, tuned: too large.
Only 1-3 fit one 24 GB card with no offload. OLMo-Hybrid-7B and Qwen3.6-27B are the two worth scoring next; neither is a measured-better predictor yet.

## Tests aimed at assistant (fine-tuned) behavior
Our score measures raw web-text prediction. Suites for instruction-following and chat behavior exist, but most need a chat template or a paid judge, and they say little about a Base model:
- Deterministic and free locally: IFEval (~500 prompts), IFBench (58 constraints), LiveBench (objective scoring), BFCL (tool calls; harness-sensitive).
- Base-friendly: MixEval (official 5-shot Base protocol); RULER for context capacity (bound to 8-16K).
- Paid LLM judge in the canonical setup: MT-Bench, AlpacaEval 2 LC, Arena-Hard (excluded: no spend authorized).
Recommendation (mine): add MixEval for the Base teachers and IFEval for the post-trained ones (Flash-Next, Qwen3.6-27B), ~1 GPU-hour each, only after a clean one-card route exists. None of these predicts how much a student gains; only the KD-versus-CE student trial does.

## Why measured speeds differ so much (ANALYTIC until the GPU-fit test returns)
- 49-62 tok/s (35B-A3B, Gemma): the earlier route quantized with NF4 but left the fused expert weights in bf16, which spilled 68 GB to host memory; that is paging, not model cost.
- 1,951 tok/s (Nemotron): bf16 in 118 GB of Mac unified memory with no paging; only 3B parameters are active per token and 29 of 52 layers are Mamba/attention.
- 321 tok/s (Flash-Next): real 4-bit on the Mac, but 6B active parameters and a large core.
- 1,040 tok/s (9B): dense, bf16, resident on a 4090.
So the speed gap mostly reflects the route and memory spill, not the architectures. The GPU-fit test removes the spill by using the best quantization that fits 24 GB with at least 1.5 GB free.

## GPU fit and distillation speed on the free 4090: PENDING
Running with wrx-lead on GPU1 (idle 4090): Qwen3.5-35B-A3B, Nemotron, Gemma 4, Flash-Next if it fits, and the 9B as control. Per teacher: best quant that fits with headroom, bits/byte with interval versus the Mac number, warm tok/s, peak memory, cache-writing tok/s and projected hours for the 41.6 M and 650 M token caches. Rows under 481 tok/s are profiled and fixed. Student side already measured: 9B KD arm 115,010 tok/s and CE arm 89,786 tok/s median (the KD>CE order is unexplained). Pre-registered in the ledger before any run.

## Tokenizer advice
- Pick the Qwen family: one shared 248,044-entry byte-level BPE across Qwen3.5, 3.6 and 3.8, so one student tokenizer and one projection map serve the 9B, 35B-A3B, Flash-Next, 27B and the 9B cache already built.
- Measured boundary coverage (share of student token ends that land on a teacher token end), student built from its own teacher at 16K: Qwen 0.913 (held-out 0.902), Nemotron 0.901 (0.893), Gemma not buildable here (bound 0.898). At 8K: Qwen 0.826, Nemotron 0.812, Granite 0.804, Gemma 0.806.
- Choose Nemotron only if it wins on a clean one-card score and speed: it costs a separate map and about a point of coverage.
- 16K stays conditional on the rank-128 head quality check; the shipping 8K is unchanged.

## What is open
GPU-fit table (wrx-lead), Nemotron projection map (t64-codesign/mac-lead), the better-teacher distillation row (pre-registered once a qualifier exists), and the H6/N3B mixture-of-experts results. This page is republished when the GPU-fit table lands.
