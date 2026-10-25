class: writeup
decision: Whether a gated delta-rule, RWKV-7 or xLSTM-style layer should join Mamba2 as a hybrid candidate for the RSP, judged by state size, per-token ops and fixed-point precision; the answer extends the architecture family list.
power: High

# Recurrent layer alternatives to Mamba2 on the RSP: state size, ops per token and fixed-point behaviour

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: Mamba2 is already a gated architecture arm; its scan reference exists and showed that the state needs about 20-bit precision. Other recurrent or linear-attention layers have different state shapes (matrix-valued states, delta-rule updates) and different fixed-point sensitivity. The RSP has 4 KB of data memory, so state must stream.

Read first: docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md, docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md, docs/research_notes/2026-10-24_mamba2_fixed_point_scan_reference.md, experiments/mamba2_scan_precision_v1, docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date): gated DeltaNet, RWKV-7, xLSTM and similar layers at 100M scale, with their reported quality against attention and Mamba2, and their kernels' state shapes.
2. For each layer type compute (ANALYTIC): recurrent state bytes per layer per token at candidate widths, multiply-accumulates per token, bytes DMA'd per token for the state, and the required state precision if known.
3. Rank them against Mamba2 on those three costs and on evidence maturity.
4. Recommend whether any joins the architecture list, and the cheapest toy (SYNTHETIC, numpy) that would test its fixed-point sensitivity the way the existing Mamba2 study did; ship the toy script in your task output.
Done when: report of at least 3,000 words with the ranked cost table.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- Measured state precision for the Mamba2 scan (docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md, re-read 2026-10-25): on a trained public Mamba2-130M, int16 state has median 0.19% rms error with 5.2% of head-windows above 1%; INT8 state fails (median 42%). A fixed-point scan reference passes its host oracle (2026-10-24_mamba2_fixed_point_scan_reference.md, commit 1dba74f1). Use these as the bar a delta-rule, RWKV-7 or xLSTM layer must meet or beat for state size and precision.
- The geometry thread landed and was audited (2026-10-25_chatgpt_queue_c_disposition_v1.md rows G1-G6): fast PI moves the bound to the RSP, Mamba-2 stays a separate hybrid arm with no physical scan time, and the KV comparison must use per-unique-block numbers for looped arms (640 KiB for the 10-block 512-wide shape at 256 context). Compare linear-attention options against that baseline, not against 1,280 KiB.
- Reference accounting for ranking (re-read 2026-10-25 02:0x AM PDT, docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T6-1..T6-6): the Mamba2 scan layer at d_inner 512, N 64 has 32,768 state values (64 KiB INT16), about 98,304 scan products per token per layer, a row loop of 102 issued instructions in benchmarks/n64/rsp/rsp_mamba_scan.S (8-row 1 KiB tiles), and no physical timing. Count the other layers the same way (state bytes, products, instructions per row, tiles per layer) and label anything not measured UNKNOWN. State-versus-KV break-even for INT8 GQA attention is context 256 at INT16 state.
- State and contract accounting added 2026-10-25 02:3x AM PDT (disposition note rows T6-10..T6-13): row loop 102 instructions with floors 38,912 / 52,224 clk per scan layer; 1 KiB SP-DMA anchor 249 ticks (332 RSP clk); per mixer 466,097..587,926 clk with the GEMVs dominating (input + output projections 411,569..443,414 clk at the measured 1,060.8 clk per 2,048-MAC tile, not 130 MMAC/s); byte break-evens against INT8 K/V (256 B per context token per layer): INT16 state 256 tokens (storage) and 512 (traffic), 32-bit state 512 and 1,024; arithmetic crossing at 295.5 tokens (ANALYTIC byte counts, not latency). The overlay-versus-oracle contract mismatch (Q15 + int32 dot versus Q14 + int64 dot, worst case 2^36) applies to any recurrent layer you propose: say which accumulator width and rounding it needs.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
