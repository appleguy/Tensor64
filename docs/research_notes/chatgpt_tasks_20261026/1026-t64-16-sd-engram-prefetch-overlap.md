class: writeup
decision: Whether microSD-resident Engram lookups can be hidden behind compute by hash-ahead prefetch, and what lookahead depth and cache hit rate are required; the answer decides which Engram-on probe ROM is built first.
power: High

# Hiding microSD latency for Engram rows: lookahead depth, prefetch cache and the physical evidence

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: large Engram tables would live on the microSD card behind the SummerCart64; physical SD reads are slow and bursty compared with cartridge SDRAM. Because Engram keys depend only on the input token history, rows for upcoming positions can be prefetched during the current token during prefill but not during free-running decode unless drafts are used.

Read first: docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md, docs/research_notes/2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md, docs/research_notes/2026-10-22_sol10_sd_sched_physical_results_v1.md, docs/research_notes/2026-10-22_cdb3_g5l2_sched_physical_results_v1.md, docs/research_notes/2026-10-24_cpsat_v2_sd_router_choices_v1.md.

Do, in order:
1. Extract the physical SD numbers (PHYS, with file and section): latency, burst throughput, and the measured overlap with compute.
2. Model (ANALYTIC): for decode and for prefill, the number of rows per token, the exposed SD time per token with and without lookahead d, and the minimum cache hit rate that keeps SD off the critical path.
3. List the ways to get lookahead in free-running decode (previous-token prediction of keys, speculative drafts, key sets limited to input-token n-grams) and which are valid under the Engram definition.
4. Recommend the first Engram-on probe ROM design and the single number it must measure.
Done when: report of at least 2,500 words with the model and the probe design.

## Latest evidence (added 2026-10-25 02:3x AM PDT, after this task was drafted; read before the steps above and use it)
- Compute window to hide SD reads behind (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows G2, G3, G6): fast PI moves the token bound from PI to the RSP, so the window a lookahead has to hide behind is the RSP-bound production token; the per-pack weight check measured +36.689 ms/token paired on the console (PHYS, commit 1fcdeced) and the production K/V-first-loop-only semantics give 25,920 tiles per token, kernel body 26.57 ms/token (the earlier 27.22 is stale). Do not add the lane-sum and the check cost twice.
- The Mamba2 scan thread (rows T6-10..T6-14) shows a recurrent layer adds 52,224..137,216 clk per scan layer on the RSP with no physical timing yet: if the architecture changes the compute window, the lookahead depth you recommend must be stated as a function of window length, not one number.
- Architecture cards landed and were audited (t64-codesign 2026-10-25 03:1x AM PDT, rows T8-1..T8-9 of docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md; frozen numbers in codesign/architecture_family_cards_v1/): real SD Engram cannot yet be combined with MoE (scripts/build_heldout_x5_v6.py line 579: "MoE gate is stand-in Engram only") and the per-pack check needs the dense g5l2 ROM (line 583). The SD cost measured so far is +6.5-7.6 ms/token on the dense ROM (2026-10-19_w4_review_fable_v1.md line 60, MEASURED-PHYS). Packed rows are 510 B of each 512 B sector, 8 reads per token. The RDRAM headroom of the A2 MoE ROM is 8,388,608 - 8,152,736 = 235,872 B, which bounds any added SD staging or check buffers. Turn 2 of the cards thread itemized the combined real-Engram + MoE + per-pack-check build (rows T8-12): minimum +184,655 B (real Engram projection 132,096, norms 8,192, evidence BSS 40,256, dense-style check directory 3,520, signature buffer 64, stats 527), leaving 51,217 B below 8 MiB or 19,837 B below the owner stretch limit 8,357,228; the SD sector buffers and index arrays already exist in the A2 ROM (+0 B). The heap, stack and alignment terms are UNVERIFIED, so this is a gate and not a fit claim.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
