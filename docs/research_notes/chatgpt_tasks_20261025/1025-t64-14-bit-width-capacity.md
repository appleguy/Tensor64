class: writeup
decision: Which weight bit width the cartridge-resident model uses (INT4, INT3, ternary or mixed) and the pre-registration draft for one bit-width arm; t64-codesign owns it, the owner's capacity-maximization priority is the driver.
power: High

# Cartridge capacity versus bit width: QAT evidence, N64 decode cost and a pre-registration draft

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Read first: docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md, docs/research_notes/2026-10-13_moe32_QAT_INT4_physical_next_gates.md, docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv, docs/USER_REQUIREMENTS.md, and the INT4 unpack path in the production GEMV kernel (`rg --files -g 'rsp_gemv_pipeline_cached_wait.S'`).

Do, in order:
1. Evidence (EXTERNAL) on quantisation-aware training at 2, 3 and 4 bits for models of 50-300M parameters: ternary (BitNet-style), INT3, mixed precision per layer, per-channel scales, and KD combined with QAT.
2. N64 decode cost: the INT4 unpack cost is measured in the repo (cite the note and the clk per tile); estimate the INT3 and ternary unpack cost as ANALYTIC from that path and say which RSP constraint binds.
3. Capacity table: parameters that fit in 64, 256 and 512 MB at each bit width, and the PI time to stream all of them once at 19.46 MB/s (this shows which architectures can use the capacity without streaming it all each token: MoE and Engram).
4. A pre-registration draft (in the style of the other arm drafts) for one bit-width arm that can run on CPU or at most one GPU later.
Done when: report of at least 4,000 words; table and draft complete.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
