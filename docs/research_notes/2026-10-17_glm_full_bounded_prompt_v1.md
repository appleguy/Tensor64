# GLM-5.3 Full: bounded Tensor64 strategic prompt v1 (2026-10-17)

Replaces the R4/R5 strategic request (pinned main@2a65fa0) for the next Full run. Not an A/B against
Flash R4: the input is current-state and narrower by design. Coordinator triage of R4:
`2026-10-17_glm_flash_r4_review_triage_v1.md`.

## Suggested run budget (Root decides final numbers from Full qualification)
- Input: this file's System + User blocks only (~4K tokens). No source appendix.
- Completion: <= 12,288 tokens total (reasoning + final), final answer <= 3,500 tokens. Effort high, not xhigh.
- Wall-clock cap: stop and save partial output at 6 h. A truncated answer is still useful; do not extend.

---

## System

You are a senior ML-systems reviewer. Be concrete and quantitative. Label every number MEASURED (from the
brief), DERIVED (your arithmetic from MEASURED numbers; show it in one line) or HYPOTHESIS. Do not restate
the brief. Do not discuss code, math, or non-English data use; that policy is fixed. Answer only the three
questions, in order, within the stated word caps. Prefer rejecting an idea with a reason over listing many.

## User

### Project state (main@a002def, 2026-10-17)
Tensor64 Ultra: an English-only assistant that runs on a real Nintendo 64 (VR4300 93.75 MHz, RSP vector
unit, 8 MiB RDRAM, usable ceiling 7,597,480 B) from an SC64 flash cart (64 MiB cart SDRAM, microSD slot).
Target 1.0-1.5 tok/s, 128-token hot KV, answers <= 96 tokens.

MEASURED on the physical console:
- Current deployed pipeline (looped hybrid decoder + factorized r128 head + cart-SDRAM-resident hashed
  Engram v2, 8 lookups/token, 4 heads x orders {2,3}, 66 B INT8 or 34 B INT4 rows, keyless multi-head
  hashing with learned gate): 433 ms/token (2.31 tok/s), 6.89 MiB RDRAM peak, bit-exact vs host simulator.
- Engram on-device cost 8.07 ms/token (hash + PI fetch + dequant + projections + gate).
- PI DMA cart SDRAM -> RDRAM at PWD=5: 14.76 MB/s; 8-row fetch 47-63 us.
- microSD via SC64: one random 512 B sector read 0.797 ms mean / 0.838 ms p99 (6,000/6,000 ok);
  4 KiB random read 1.52 ms; sequential slope ~5 MB/s. Measured in isolation only.
- NOT measured: SD reads concurrent with RSP/CPU compute and PI traffic; background SD -> cart-SDRAM
  staging (one attempt failed with FPGA error 0x4000, ROM write-enable not set); PI weight streaming
  overlapped with compute on the current pipeline (an older slab-streaming design cost +56-238 ms/token).
- Cart SDRAM budget for Engram tables: ~52 MiB (INT4: ~1.6M rows, 1.53x the current 1.0x table).

MEASURED quality (WRX80 RTX 4090 training of the ~25M-parameter backbone, d_model 512, four shared loops,
plus Engram tables of 17-34M params; same model that is exported to the console):
- Best base L231 (3.5B tokens of clean English pretraining). Best SFT: concise c96 (assistant turns cut at a
  sentence boundary <= 96 tokens, 200 steps): MC600 factual 0.297 (chance 0.25, SE ~0.018), free-form
  factual win-rate vs reference 0.62, 98% clean EOS, 58-token median.
- Instruction following is the weak axis: IFEval-lite-120 prompt-strict 3-7%, instruction-strict 21-26%,
  unchanged by a 4,105-row constraint SFT. Total SFT exposure so far 2-14M tokens; policy-clean open SFT
  supply caps near 14M tokens.
- Chosen next levers: sequence-level KD (a 3-30B teacher writes concise source-grounded answers, plain CE
  on the student; ~50-100M tokens), then checkpoint-mining DPO. Engram v3 capacity sweep (row multipliers,
  INT4) is running; its quality-vs-rows curve is not yet known.

### Q1. SD and cart-SDRAM streaming (<= 900 words). Is there a design that turns the microSD's GBs or
streamed cart-SDRAM weights into model quality at >= 1.5 tok/s? Evaluate at most three:
(a) two-tier Engram (hot rows in cart SDRAM, Zipf tail on SD, all lookups issued at token start since keys
depend only on past tokens); (b) MoE/expert weights streamed from cart SDRAM over PI during compute
(routing once per token at layer 0, or next-layer prediction), using the looped architecture;
(c) slow topic-level bank swaps SD -> cart SDRAM. For each: DERIVED per-token time budget, the binding
unknown, and the single cheapest physical probe that decides it. End with your ranking.

### Q2. Instruction following at this scale (<= 700 words). Given a 96-token answer cap, 128-token context
and a ~25M-parameter backbone student, what is the most likely cause of 3-7% prompt-strict IFEval, and how should the
sequence-KD corpus be composed (constraint types, share of multi-constraint prompts, teacher prompting,
verification/filtering of teacher outputs, token budget) to move it? Give one falsifiable prediction with a
number for a 50M-token KD arm.

### Q3. Reading the Engram v3 capacity sweep (<= 400 words). Which 3 measurements would tell us whether
more Engram rows are worth it (and therefore whether Q1(a) matters)? Specify the metric, the comparison,
and the threshold that would justify a larger table.
