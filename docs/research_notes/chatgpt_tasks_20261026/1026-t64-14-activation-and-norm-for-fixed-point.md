class: writeup
decision: Which normalisation placement and FFN activation (RMSNorm or none, QK-norm, SwiGLU, squared ReLU, GELU) the student uses so that INT8 or INT16 activations stay accurate on the RSP; t64-codesign passes the choice to the geometry and trainer drafts.
power: High

# Normalisation and activation choices that survive INT8 and INT16 activations on the RSP

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the physical kernels use integer weights with integer or fixed-point activations; outlier channels, norm placement and activation shape decide how much precision is needed. The Mamba2 scan-state study showed that a 20-bit state is needed there; the dense path has its own limits.

Read first: docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md, experiments/mamba2_scan_precision_v1, docs/research_notes/2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on activation outliers in small LMs, pre-norm versus post-norm, QK-norm, squared ReLU and gated activations, and what precision each needs for integer inference.
2. State the activation precision and accumulator widths the existing RSP kernels use (cite files; UNVERIFIED if not read).
3. A CPU toy (SYNTHETIC, under 5 minutes, numpy only): emulate integer activations of 8, 12 and 16 bits through a small stack of blocks with each activation and norm choice and report relative error; place the script in your task output.
4. Recommend one block recipe, and name the cheapest check on a real checkpoint that would confirm it.
Done when: report of at least 2,500 words, the toy runs, and the recommendation is explicit.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- Measured state precision for a scan layer (docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md, re-read 2026-10-25): int16 state with a calibrated per-head range stays near 0.2% rms error on the initialisation prior, but on a trained public Mamba2-130M the median is 0.19% with 5.2% of head-windows above 1% and INT8 state fails (median 42%); the init prior was about 10x optimistic because the trained B and C projections have heavy outliers. A fixed-point Mamba2 scan reference passes its host oracle (docs/research_notes/2026-10-24_mamba2_fixed_point_scan_reference.md, commit 1dba74f1). Your normalisation and activation advice should say what it does to such outliers.
- Gap found 2026-10-25 02:0x AM PDT (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T6-4..T6-8): the scan layer's other nonlinear operations (softplus and exp for the per-head decay, the gated RMS norm, the width-4 conv) have no RSP mapping or timing anywhere in the repo, and the Mamba2 thread mapped only the scan row; do not assume tables or reciprocal-unit operations are free, and say which operations need a lookup table, the CPU, or the RSP reciprocal unit.
- Fixed-point contract gap found 2026-10-25 02:3x AM PDT (disposition note rows T6-12 and T6-11): the repo's old scan overlay takes C as Q15 and writes an exact int32 dot, while the host oracle uses C as Q14 and an int64 exact dot; the worst-case 64-term dot is 2^36 and does not fit int32. Your activation and normalisation advice for fixed point should state the accumulator width it assumes, and which operations are bounded by construction versus only by trained-model ranges (not measured here). The per-mixer ledger there prices gated norm at 1,024..4,096 clk and conv at 1,280..3,200 clk per layer, both the report's own HYPOTHESES, not derived from code.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
