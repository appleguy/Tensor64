---
title: Teacher candidates: dates, public benchmarks, GPU fit, tokenizers
summary: Release dates, published benchmark numbers, eight extra candidates, assistant-behavior tests, why measured speeds differ, tokenizer advice. GPU-fit and distillation-speed measurements are running on the idle 4090 and will be added to this page.
---
Updated 10:5x AM PDT, Oct 24 (v2: adds the benchmark redesign, community speed numbers, SemiAnalysis and other aggregators, the wide field, and first GGUF scores). Evidence: Luna web survey (REPORTED: vendor cards, accessed Oct 24; file 2026-10-24_teacher_public_facts_luna_v1.md) and our own scores (MEASURED, 48 held-out windows, 46,621 bytes). Nothing here is a run of the public suites by us. GPU-fit table for the other teachers is still PENDING with wrx-lead.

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

## Why measured speeds differ so much (ANALYTIC; the community numbers below support it)
- 49-62 tok/s (35B-A3B, Gemma): the earlier route quantized with NF4 but left the fused expert weights in bf16, which spilled 68 GB to host memory; that is paging, not model cost.
- 1,951 tok/s (Nemotron): bf16 in 118 GB of Mac unified memory with no paging; only 3B parameters are active per token and 29 of 52 layers are Mamba/attention.
- 321 tok/s (Flash-Next): real 4-bit on the Mac, but 6B active parameters and a large core.
- 1,040 tok/s (9B): dense, bf16, resident on a 4090.
So the speed gap mostly reflects the route and memory spill, not the architectures. The GPU-fit test removes the spill by using the best quantization that fits 24 GB with at least 1.5 GB free.

## Why our benchmark did not discriminate, and the v2 benchmark (frozen in the ledger before any rescoring)
- The 48-window set has a paired 95% half-width of about 0.03 bits/byte (per-window paired spread ~0.106, ANALYTIC). Separating a 0.01 gap needs ~430 windows, 0.005 needs ~1,730 (1.7 MB, minutes of scoring on a resident route).
- Public evidence agrees: across the 30B-class models HellaSwag, WinoGrande and PIQA differ by only 0.35 / 0.87 / 1.14 points (saturated); MMLU-Pro differs by 17.9. Public corpora and old tasks (FineWeb, C4, Pile, WikiText, GSM8K, MMLU) carry contamination risk.
- v2 = (T1) >= 1,750 paired 1 KB windows over 7 domains with per-domain document-bootstrap intervals; (T2) pinned lm-evaluation-harness likelihood suite, primary MMLU, MMLU-Pro, ARC-Challenge, LAMBADA, saturated tasks diagnostic only, post-trained models labelled and never ranked against bases; (T3) teacher entropy, top-32/64 and tail mass, agreement with our 8K student, then an identical-student 50 M-token KD vs CE trial for at most two shortlisted teachers. "Measurably better than the 9B" = T1 paired interval excludes 0 in its favour AND one-24 GB-card resident route AND >= 481 tok/s AND median top-32 mass >= 0.90.
- Window set: web-edu 600 and books 300 supplied by t64-data; code, math, dialogue and Wikipedia (300 each) being built from free public data (Luna); "recent text after Sep 2026" is MISSING and will be reported as missing.
- Literature on picking a distillation teacher (ICML 2025 scaling laws, ACL 2025 capacity gap, ICLR 2026 GRACE, 2026 entropy-aware and top-k papers): the strongest teacher is not automatically the best; entropy, top-k coverage and the teacher-student size gap matter. So scores shortlist and the student trial decides.

## Speed: community numbers (REPORTED-COMMUNITY priors; our own measurement stays the authority)
| Model | RTX 3090 prefill / gen tok/s | RTX 4090 prefill / gen tok/s | Fit on one 24 GB card with >= 1.5 GB spare |
|---|---|---|---|
| Nemotron-3.5 Lightning 30B-A3B | 4,239 / 193.7 (IQ4_NL) | 9,613 / 224.7 (IQ4_NL) | yes, ~18.4 GB at 32K |
| Gemma 4 26B-A4B | 4,506 / 159.8 (Q4_K_M) | 9,970 / 194.1 (Q4_K_M) | yes, ~17.5 GB |
| Qwen3.5-35B-A3B | 2,310 / 98 (MXFP4, 1K depth) | not found | yes, 16.6 GB |
| Qwen3.8-27B | 1,296 / 41.8 (32K) | 3,004 / 48.5 (32K) | yes, ~18 GB |
| Qwen3.5-9B | not found | 8,881 / 123 (Q4_K_M) | yes at short context |
| Qwen3.8-Flash-Next | not found | not found | no (125B + 51B n-gram table) |
| Ling-3.0-Flash, Granite 4.1 8B, OLMo-Hybrid-7B | not found | not found | Ling no; Granite and OLMo likely by size |
Sources: llama.cpp CUDA builds b8155-b10988, single slot; atomic.chat guides (Sep 21), GREZA (Sep 9), llama.cpp issue 19902 and others (links in docs/research_notes/2026-10-24_teacher_speed_wide_luna_v1.md). Different builds and contexts: indicative only.
- READ: our job is prefill-dominated (score every token of 41.6 M). Community 4090 prefill of 9,600-10,000 tok/s for Nemotron and Gemma would be ~12x above our 481 tok/s floor (~1.2 h for 41.6 M tokens, ANALYTIC; our cache path also extracts top-32 from every position, which will be slower). The earlier 49-62 tok/s rows were the bf16-experts-spilled route, not the model.
- CORRECTION to my earlier note: "Windows lacks Mamba/conv kernels" is not established by community evidence for CUDA; the one report found was Gated DeltaNet CPU fallback on AMD Vulkan. WRX GGUF scoring (llama.cpp CUDA) is the route being measured.
- Quantization cost, community: Qwen3.5-35B Q4_K_M KL 0.0102 vs older UD-Q4_K_XL 0.0524 (same bit width, very different quality: pick the quant by measured KL); Qwen3.8-27B WikiText PPL +0.47% at Q4_K_M; Qwen3.5-9B +1.25%.
- OUR first measured GGUF scores (WRX GPU1, same 48 windows): Qwen3.5-35B-A3B-Base Q4_K_M 0.6705 bits/byte, Q4_K_S 0.6722, median top-32 mass 0.973, versus 0.6698 on the earlier paged route: 4-bit costs about 0.001. tok/s, VRAM and the Nemotron, Gemma and 9B rows: pending from wrx-lead.

## SemiAnalysis and other aggregated rankings
| Source | What it gives | Usable for our decision? |
|---|---|---|
| SemiAnalysis InferenceX (successor of InferenceMAX) | open-recipe serving throughput, tok/s per chip and user, cost per million tokens on H100/H200/B200/GB200, MI300X-MI355X, TPU v7, RTX 6000 Pro; lists Qwen3.5-397B, Qwen3.8-27B/Flash, DeepSeek V4, GLM-5.x, Kimi; not Nemotron-3.5, Gemma 4, Ling, Granite, OLMo-Hybrid | no: no 24 GB consumer card, datacenter prior only |
| Artificial Analysis | hosted capability index, API speed, price; covers Qwen3.5/3.8, Nemotron 3.5, Gemma 4, Ling, Granite 4.2 | capability prior for post-trained variants only; speed is provider behaviour |
| LMArena | blind human preference | assistant behaviour prior, weak for next-token teacher quality |
| LiveBench, Scale SEAL, Epoch, llm-stats, Vellum | contamination-resistant or curated capability scores | priors; exact candidate rows mostly not found |
| Open LLM Leaderboard | retired Mar 2025 | not usable |
| OpenRouter rankings | adoption and hosted throughput | not quality |
| LocalScore / llamaperf, llama.cpp issues | single-GPU prefill/gen submissions | closest to our case; only exact card+quant+build rows |
Assistant-preference leaders in the Oct 15 board: Kimi K3 Max, MiMo-V2.6-Pro, GLM-5.3-Max, DeepSeek V4.1 Flash Max (none fit one 24 GB card); one-card assistant options measured by the community: Gemma 4 31B (IQ4_XS, 20.4 GB) and Muse Glimmer 30B (18.1 GB). No cross-family community Base-model bits/byte comparison with matched data exists, so none of these ranks teachers for us.

## GPU fit and distillation speed on the free 4090: PENDING (wrx-lead)
Same plan as before: best quant that leaves >= 1.5 GB free, bits/byte with interval versus the Mac numbers, warm tok/s, peak memory, cache-writing tok/s and projected hours for the 41.6 M and 650 M token caches; rows under 481 tok/s profiled. Student side already measured: 9B KD arm 115,010 tok/s, CE arm 89,786 tok/s (KD>CE order unexplained).

## Tokenizer advice
- Pick the Qwen family: one shared 248,044-entry byte-level BPE across Qwen3.5, 3.6 and 3.8, so one student tokenizer and one projection map serve the 9B, 35B-A3B, Flash-Next, 27B and the 9B cache already built.
- Measured boundary coverage (share of student token ends that land on a teacher token end), student built from its own teacher at 16K: Qwen 0.913 (held-out 0.902), Nemotron 0.901 (0.893), Gemma not buildable here (bound 0.898). At 8K: Qwen 0.826, Nemotron 0.812, Granite 0.804, Gemma 0.806.
- Choose Nemotron only if it wins on a clean one-card score and speed: it costs a separate map and about a point of coverage.
- 16K stays conditional on the rank-128 head quality check; the shipping 8K is unchanged.

## What is open
GPU-fit table (wrx-lead), Nemotron projection map (t64-codesign/mac-lead), the better-teacher distillation row (pre-registered once a qualifier exists), and the H6/N3B mixture-of-experts results. This page is republished when the GPU-fit table lands.
