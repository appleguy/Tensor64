class: writeup
decision: Which position encoding (rotary with a fixed-point table, no position encoding, ALiBi-style bias, learned) the N64 student uses, balancing RSP cost, table bytes and quality at the deployed context.
power: High

# Position encoding under fixed-point and a 4 KB RSP data memory

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: rotary encodings need per-position sine and cosine tables or a recurrence, applied to queries and keys on every layer; the RSP has 4 KB of data memory and fixed-point vector ops. Some small models do well with no explicit positions.

Read first: docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md, docs/research_notes/2026-10-24_mamba2_fixed_point_scan_reference.md, docs/research_notes/2026-10-22_ares_rsp_x5v6_results_v1.md, docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md.

Do, in order:
1. State what the existing decoder ROMs do for positions (read the sources named in the specification; UNVERIFIED if not located).
2. Evidence table (EXTERNAL, URL and date): RoPE variants and partial-rotary, NoPE, ALiBi, and short-context results at 100M scale.
3. Table of costs (ANALYTIC): table bytes, per-token RSP vector ops and DMA for each option at heads 4 to 12, head dim 32 to 64, context up to 2048; fixed-point error of a rotary table at 16-bit and 12-bit precision.
4. Recommend one option, the quality test that would falsify it, and what changes in the cached KV (rotated or unrotated keys).
Done when: report of at least 2,500 words with the cost table.

## Latest evidence (added 2026-10-25 01:3x AM PDT, after this task was drafted; read before the steps above and use it)
- Production KV semantics (audited; 2026-10-24_fast_pi_per_pack_check_integration_design_v1.md finding 1, restated in the geometry rows of 2026-10-25_chatgpt_queue_c_disposition_v1.md): the looped decoder computes Wk and Wv only in the first loop of a pack, so the cached K/V exist once per UNIQUE block, while queries are recomputed in every loop. For step 4, say whether the rotation is applied to a key once at write time (at the token's position, the same for every loop) or at read time per loop, and show that a looped arm never rotates a cached key twice. Size any rotated-key cache or table per unique block, not per application (ANALYTIC; experiments/geometry_compute_bound_v1/geometry_matched_compute.py).

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
