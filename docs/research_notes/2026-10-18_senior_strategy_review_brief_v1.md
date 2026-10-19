# Senior strategy review brief v1 (2026-10-18) - Sol 6.1 xhigh (with web) and GLM-5.3 Full (no web)

Owner (10:45 PDT selector): "Do we need a more senior review to help guide us? It feels like we are doing a lot of primary
research when we should be able to learn from existing publications on creating small models. Perhaps we should be doing
larger training runs in addition to deep research on best practices in training and data sets?" Reviewers chosen: Sol xhigh,
GLM Full with a large budget; later compare with Opus 5.5.

## Fixed facts (all reviewers)
- Goal: Tensor64 Ultra v1, the most capable English-only assistant that runs bit-exact on a real N64 (8 MiB RDRAM, 64 MiB cart
  SDRAM, RSP vector unit) at >= 1.0 tok/s (stretch 1.5), 128-token hot KV. Deployed today: 433 ms/token with an INT8 table.
- Model (param counts MEASURED from the L255 checkpoint 2026-10-19; an earlier "~25M" counted looped block applications): 11.4M
  unique dense params = 3 physical blocks 6.69M (each applied 4x, so ~27M block-param applications per token) + tied 8192x512
  embedding/head 4.19M + 0.53M Engram projections/norms (d_model 512, GQA 8/2 heads, shared FFN 1024), INT4 QAT, plus a
  hashed n-gram "Engram" table (orders 2+3, 4 heads x 64, ~100M INT4 params at 1.5x rows, fits cart SDRAM) with a learned gate.
- Policy (owner, fixed): English text only; no code, no math, no non-English; no refusals (keep genuine "I'm not sure");
  clean licences; nothing private uploaded.
- Data: refined_v3 = policy-screened slices of FineWeb-Edu-dedup, DCLM-Edu, Cosmopedia v1, English Wikipedia: **961.6M unique
  general tokens**; plus knowledge_v1 (simplewiki + facts families). The best base so far (3.5B tokens) already saw general
  data ~3.6 epochs; a 10B run would be ~8-10 epochs.
- Hardware: WRX80 with 2x RTX 4090 (no NVLink, 300 W cap) + 1x RTX 3090 (245 W; serves a 31B teacher, Artemis IQ4_XS, ~94 tok/s
  aggregate). Single-GPU training ~175-195K tok/s (1B tokens ~1.5 h); the trainer has no DDP. Owner job rule: <= 6 h per job
  (owner just approved one 10B-token run as an exception).
- MEASURED (val NLL on one fixed 1,024-seq general set; seed spread 0.006): cosine 1x table 3.1766; WSD (10% cooldown) 3.1499;
  1.5x table 3.1575 (replicated on a 2nd seed: -0.016); INT8 vs INT4 table +0.005 (noise); head layout ~0; knowledge mix at 1B
  3.1974, at 2.8B 3.1275; facts upsampled 3x (same fact set) 3.2782 (worse, and held-out fact NLL worse). MC600 factual
  (chance .245) flat at .27-.30 across all arms; free-form factual win-rate .57-.64 with no replicated differences.
- SFT: open chat SFT 5M -> 41M tokens left IFEval-lite prompt-strict at 3-8% (instruction-strict .16-.24).
- UPDATE 2026-10-19 00:10 PDT: 2.8B runs: 1.5x table confirmed on 3 seeds (-0.014 to -0.017); WSD at 2.8B -0.022; best base
  L255 (2.8B knowledge, 1.5x INT4, WSD) val 3.0917. Teacher IF SFT (ifc1: 16K verifier-passing 31B-teacher constraint answers +
  4K general, 3.06M tokens, <=96 tokens) on L231 and L255, 1 and 2 epochs: IFEval-lite prompt-strict pooled over 5 sampling
  seeds x 120 prompts = .063-.092 vs .053 for the prior constraint SFT (best arms CI just disjoint), instruction-strict .22-.26;
  epoch and base effects inconsistent; gate .15 not met. Next: ifc1+ifc2 (60K teacher rows) 1 epoch on L255; fallback DPO by
  checkpoint mining. Teacher throughput ~4.9K answers/h on the 3090.
- Prior literature work: three ChatGPT Deep Research reports (tiny instruction following; knowledge capacity; hashed n-gram
  memory) and a synthesis (`2026-10-17_dr_reports_synthesis_v1.md`), plus `2026-10-17_gap_D_open_data_v1.md`. WSD came from
  them and was confirmed; "fewer facts, more exposures" was tried as plain repetition and failed.

## Questions
Q1. What does published work on very small LMs (roughly 10M-300M params) already settle that we should stop testing ourselves?
    Name the result, the paper, and the experiment of ours it replaces. Cover at least: data-constrained scaling/epochs, data
    quality filtering and synthetic textbooks, over-training far past Chinchilla, depth vs width and layer sharing at small
    scale, schedules (WSD and decay branching), QAT at 4 bits, distillation during pretraining (logit KD from a larger
    teacher), and n-gram/hash memory tables.
Q2. Data: how do we reach 5-20B unique policy-clean English tokens (sources, licences, filtering, synthetic generation with
    the local teacher), and what unique-token target is worth it for this model size?
Q3. Larger runs: given the data cap, what is the next big run (tokens, epochs, mix, schedule, distillation or not), and is
    DDP across the two 4090s (PCIe only) worth building versus running two independent arms?
Q4. Instruction-following and factuality at 11M unique dense params (4x looped) plus a 67-100M-param sparse table: what do published tiny-model results say is achievable, and what is
    the most efficient path (teacher SFT, DPO, KD, curriculum)?
Q5. Evaluation: what minimal suite and seed count would let us rank arms reliably?
Q6. A ranked 2-week plan with GPU-hours per item, and which current plans to drop.

## Sol 6.1 xhigh instructions
- Research only. Read the repo files named above (Tensor64 repo, main), `docs/research_notes/ULTRA_DECISION_LEDGER.md` (last
  ~40 entries) and the cursor top block. Use the web; open every page you cite (a search snippet is not a source) and link it.
- Label numbers MEASURED (ours), CLAIMED (paper/card), DERIVED (your arithmetic, one line) or HYPOTHESIS.
- Output: `docs/research_notes/2026-10-18_senior_strategy_review_sol_v1.md`, <= 3,000 words, answers in Q order, then the
  ranked plan table. Commit only that file on main (run scripts/check_upstream_main_only.sh first; never create branches;
  commit trailer as in recent commits). No training, no WRX80/N64 access, no dataset downloads beyond small samples.
- When done, report the commit to the T64 Lead (claude session, pane w1:p5) via herdr.

## GLM-5.3 Full instructions (no web)
Send the System block of `2026-10-18_glm_bounded_prompts_v2.md`, then "Fixed facts" and "Questions" above as the User block,
with this note: "Answer from your own knowledge of the literature; name papers and say when you are unsure of a number."
Budget: completion <= 24,576 tokens, final answer <= 6,000 tokens, effort high, 32K context, partial output kept.
