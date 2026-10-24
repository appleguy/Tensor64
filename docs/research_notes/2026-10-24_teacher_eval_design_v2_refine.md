# Teacher eval design v2: power table, gaps, scoring order (refines the frozen spec; does not change its decision rule)
Spec: `docs/research_notes/2026-10-24_teacher_benchmark_v2_spec.md` (frozen in ledger 10-24 10:4x). Written 2026-10-24 12:0x PDT by t64-training. Distillation runs are PAUSED by the owner (10-24 11:55); this is evaluation design only.

## Power table (ANALYTIC; paired per-window sd 0.106 bits/byte from the 48-window v1 set, so the sd itself is uncertain: recompute from the per-window rows when v2 is scored and replace this table)
| set | windows | 95% CI half-width | smallest gap detected at 80% power |
|---|---|---|---|
| all v2 windows | 1,848 | 0.0048 | 0.0069 |
| web-edu | 600 | 0.0085 | 0.0121 |
| books / code / math / dialogue | 300 each | 0.0120 | 0.0171 |
| Wikipedia | 48 | 0.0300 | 0.0428 |

Windows needed for the CI half-width to equal a gap: gap 0.0441 (our 9B KD-vs-CE delta scale) 22; 0.02 108; 0.01 432; 0.005 1,727; 0.003 4,796; 0.0009 (the top-tier gap seen in v1) 53,289.

Reading: T1 separates the 35B (gap to the 9B -0.1243, CI [-0.1435, -0.1085] already on 48 windows) from the 9B with a wide margin. T1 cannot separate teachers inside the top tier (gaps near 0.001): at 1,848 windows anything under ~0.007 is a tie. Per the frozen rule, ties go to tok/s, then tokenizer fit, then cache reuse, and T3 (entropy, top-32 mass, aligned KL vs the 8K student) is the relevance measure; the 50 M-token KD pair stays the only real test, and it is paused.

## Gaps in the v2 set (reported, not filled)
- Wikipedia 48 of 250 (held-out views gave only 48 eligible articles); its row is descriptive only (half-width 0.030).
- Recent text after every teacher's data cutoff (post Sep 2026): MISSING. No older text substituted, so no claim about recency or contamination-free ranking.
- Disjointness vs the student train views and locked eval: `q16_disjointness_gate.py` exists only as an unreviewed ChatGPT proposal (state/zd/20261024-092915-3251/); overlap check requested from t64-data 11:2x, result pending. No scoring on a window set before that returns clean.

## Scoring order once the gate is clean and a GPU1 slot exists (via wrx-lead)
1. T1 on all 1,848 windows: Qwen3.5-35B-A3B-Base Q4_K_M, Qwen 9B bf16, then the other teachers that fit a 24 GB card (Gemma-4-26B-A4B Q4_K_M; Nemotron only with a quant that fits). Keep per-window rows (sha16, bytes, bits). Paired bootstrap over documents, 10,000 draws.
2. T2 lm-eval suite with version and task YAML pinned: primary mmlu, mmlu_pro, arc_challenge, lambada_openai; diagnostic the saturated tasks. Base checkpoints ranked; post-trained labelled and not ranked against bases.
3. T3 from the same forward pass (entropy, top-32/64 mass, tail mass); aligned KL needs the P1 map and is Qwen-family only today.

Window file: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/teacher_v2/teacher_v2_windows_all.jsonl`, sha256 f547ea8e7effca296aa7484412d4778a76223e47b77f220c42573916694a8530 (scratch, erase after 10-31; the staging README there describes it).
