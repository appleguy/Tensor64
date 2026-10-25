class: writeup
decision: Whether a fixed system prompt or persona prefix should ship as precomputed KV in the cartridge instead of being prefilled on the console, and what that means for KV precision, layout and update; the answer feeds the prefix-cache plan.
power: High

# Precomputed prefix KV in the cartridge: what it saves, what it costs and what it constrains

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: a prefix cache plan exists for the host-side models; on the console, prefill of a fixed prompt costs a full pass of weight streaming per prompt token unless it is batched. A cartridge-resident prefix KV removes that cost but ties the prefix to the exact weights and numeric format.

Read first: docs/research_notes/2026-10-23_prefix_cache_plan_v1.md, docs/research_notes/2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md.

Do, in order:
1. State what the plan and the ticket establish about prefix handling (cite sections).
2. Cost model (ANALYTIC with constants from repo files): prefill time per prompt token on the current ROMs versus loading precomputed KV for P prefix tokens at fast PI; cartridge bytes for P = 64, 128, 256, 512 by KV format.
3. Constraints: KV must be built with the exact deployed numerics (bit-exact with the ROM kernels) or it silently differs; list how to build and verify it on the host, and whether the per-pack weight check should cover it.
4. Recommend whether to adopt, the first prefix length, and the host-side generator plus verification test to write (design only).
Done when: report of at least 2,500 words with the cost table.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The per-pack weight check is now measured, not only designed: +36.69 ms/token end to end at fast PI (paired ABBA, 5 sessions, PHYS; the design note registered +33.4): docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md, commit 1fcdeced. Any cartridge-resident prefix KV needs the same integrity story; say whether it is checked per pack (and what that costs per prefill-free token) or checked once at load.
- Production KV is per unique block, not per layer application (K/V computed only in the first loop; audited, 2026-10-24_fast_pi_per_pack_check_integration_design_v1.md finding 1). A cached prefix therefore holds 640 KiB INT8 per 256 positions for the 10-block 512-wide 8Q:2KV shape (ANALYTIC, experiments/geometry_compute_bound_v1/geometry_matched_compute.py), not 1,280 KiB; size the cartridge region and the read-back cost from that, and say what happens to the numbers for an unshared-depth shape.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
