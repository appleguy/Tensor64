class: writeup
decision: Whether multi-token prediction or self-speculative decoding is worth building into the student because it amortises the cartridge weight stream over several tokens; the answer decides if a verify-k kernel probe is scheduled.
power: High

# Amortising the weight stream: speculative and multi-token decoding on a PI-bound console

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: with fast PI the dense token is mostly weight streaming from the cartridge; verifying several candidate tokens in one pass would reuse each streamed weight block for all of them. The RSP then does more compute per block, and compute binds next (see the owner's fast-PI question in the cursor and docs/research_notes/2026-10-24_fast_pi_headroom_v1.md). Acceptance rates of cheap drafts at 90M are the unknown.

Read first: docs/research_notes/2026-10-24_fast_pi_headroom_v1.md, docs/research_notes/2026-10-24_rsp_dma_hide_arms_physical_v1.md, docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-22_event_token_sim_v1_increment7_pifast_calibration_fix.md, docs/SPECULATIVE_ARCHITECTURES_AND_512MB_INNOVATIONS.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date): multi-token prediction heads, Medusa-style heads, self-speculation with early exit or layer skipping, n-gram or Engram-table drafts, and the acceptance rates reported for small models.
2. A closed-form model (ANALYTIC): tokens per second as a function of draft length k, acceptance rate a, and the PI-bound versus compute-bound split from the cited physical numbers; plot the break-even surface in a table.
3. The cheapest draft source available to us: could the cartridge Engram table propose the next token? State what accuracy it would need.
4. The smallest physical probe that would settle feasibility (what to time, with which existing kernels) and the stop rule.
Done when: report of at least 3,000 words, the model with numbers, and a probe proposal under 300 words.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The streamed-weight dense token now includes a per-pack weight check at fast PI: +36.69 ms/token measured end to end (paired ABBA, 5 sessions, PHYS; registered +33.4; docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md, commit 1fcdeced). The check cost is per streamed pack, so a verify-k pass that reuses each streamed block for k tokens amortises it too: in your closed form, state the check cost as a separate per-pack term and show the break-even with and without it.
- Mamba2 or linear-recurrent layers change what a verify-k pass can reuse (the state update is sequential across the k tokens): see docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md and 2026-10-24_mamba2_fixed_point_scan_reference.md. Say what your model assumes for a hybrid.
- The geometry audit (2026-10-25_chatgpt_queue_c_disposition_v1.md rows G1-G6) restates the repo's simulator split: at fast PI every dense shape is compute-bound (CPU 358 ms + RSP 472 ms run one after the other, PI busy 713 ms, SIM-TICK). Verifying several draft tokens in one pass can amortise streamed weight bytes but not the RSP and CPU work per token, so state which of the three terms your scheme actually divides before quoting a speedup, and take per-token cost from Tick or a measurement, never from a ratio.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
