class: writeup
decision: Which attention pattern (full, sliding window, global tokens) and KV cache format (grouped-query ratio, INT8 or INT4 KV) fit the Expansion Pak RDRAM budget at the deployed context; the answer feeds the geometry and probe-ROM choices.
power: High

# KV cache budget in 8 MB of RDRAM: attention pattern, grouped-query ratio and KV precision

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the N64 with Expansion Pak has 8 MB of RDRAM shared with code, stacks, activation buffers and weight staging; the decoder ROMs already hold a KV cache for their tested contexts. RSP data memory is 4 KB, so KV reads stream through DMA.

Read first: docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-23_prefix_cache_plan_v1.md, docs/research_notes/2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md, docs/RESEARCH_512MB_ARCHITECTURES_AND_ADVANCED_COGNITION.md.

Do, in order:
1. Write the RDRAM budget table (ANALYTIC) with every line sourced to a repo file: what is left for KV at the contexts 256, 512, 1024 and 2048.
2. KV bytes per token and per layer for MHA, GQA and MQA at the candidate geometries in the repo, in FP16, INT8 and INT4.
3. Attention read cost: bytes DMA'd per token per layer as a function of window size, and the attention share of a token at fast PI using existing physical or Tick numbers (cite them; none from memory).
4. Evidence (EXTERNAL, URL and date) on quality cost of sliding-window, attention sinks, GQA ratios and KV quantisation at 100M scale.
5. Recommend one pattern plus one precision per candidate context, with the quality-risk hypothesis that a student trial would test.
Done when: report of at least 3,000 words with the budget table.

## Latest evidence (added 2026-10-25 01:3x AM PDT, after this task was drafted; read before the steps above and use it)
- Production KV semantics (audited, 2026-10-24_fast_pi_per_pack_check_integration_design_v1.md finding 1): the looped decoder computes Wk and Wv only in the first loop of a pack, so the cache is per UNIQUE block, not per application. For the 512-wide 8Q:2KV shape with 10 unique blocks at 256 context that is 640 KiB INT8, not 1,280 KiB; an 11-block 1,152-FFN variant is 704 KiB, an unshared 20-block variant 1,280 KiB, an 8Q:1KV 10-block variant 320 KiB (ANALYTIC, experiments/geometry_compute_bound_v1/geometry_matched_compute.py). Budget against these, say which arms may share K/V across passes and what that does to quality, and do not mix the two bases.
- Architecture cards landed and were audited (t64-codesign 2026-10-25 03:1x AM PDT, rows T8-1..T8-9 of docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md; frozen numbers in codesign/architecture_family_cards_v1/): dense card INT8 shared K/V = 10 unique blocks x 65,536 B = 655,360 B at context 256; the hybrid (S A S A S) has 2 attention layers = 131,072 B plus Mamba2 scan state for 3 layers of 196,608 B (INT16) or 393,216 B (32-bit), i.e. 327,680 B or 524,288 B in total, with no physical scan time (ANALYTIC). Per layer the INT16 state equals INT8 K/V storage at context 256 and the 32-bit state at 512 (rows T6-3).
- Looped-depth thread landed and was audited (t64-codesign 2026-10-25 09:3x AM PDT, rows T17-1..T17-9 of the disposition note): the only PHYS resident looped decoder (3 physical layers x 4 loops, FFN 1024, 439.815 ms/token, RDRAM 6,498,368 B) reproduces its 25,559,040 body MACs only if K/V is computed in the first loop, so K/V per UNIQUE block is the measured kernel contract; the thread's looped-core arm assumed independent K/V per virtual layer (262,144 B at 4 virtual layers, ctx 256, vs 131,072 B per unique block for 2 blocks). Price both KV semantics in your budget and say which one the quality screen trains.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
