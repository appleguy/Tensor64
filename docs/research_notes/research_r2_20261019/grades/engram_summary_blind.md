# R2-ENGRAM blind grading summary (written by t64-codesign from the grader's reply; harness blocked its own write)
Ranking: R2 > R1 > R3. All three cover deliverables (1)-(7).
- R1: careful labels, every check held, uses measured PI/SD serialization, whole-model RDRAM fit (16K exceeds 7.60 MB), teachers to Oct 2026; thin small-scale table evidence, misses COUNT, Q4 break-even (5.81/7.75 B/token) counts head time only, assumes 512-wide rows.
- R2: closest-scale evidence (d512), frozen-random-table control, real engram_v2 row bytes, measured BPE + trimmed-Qwen sweeps, costed adaptive head, KD gain <= ~0.02 BPB, compute table; WRONG "no open >=1B teacher has vocab <= 32K" (Phi-3.5-mini 32,064); misses MiniCPM5/Dory/Granite 4.2/COUNT; depth-vs-width conflation; over ~3,000 words.
- R3: found COUNT + count-based init, verified LR precedents, correct total-time break-even; unresolved citation placeholders, Qwen-only teacher survey, GPU-hours unshown and likely 2-4x low, no tokenizer measurement or RDRAM pricing.
Fact-check tally (HELD/WRONG/UNVERIFIABLE, 5 each): R1 5/0/0, R2 4/1/0, R3 5/0/0.
Best per question: Q1 R2, Q2 R2, Q3 R2 (R1 close), Q4 R2.
Cut-off: R2 first pass hit a usage limit and was redone (final complete); R3 unrendered citation placeholders, approximate search counts; R1 none.
