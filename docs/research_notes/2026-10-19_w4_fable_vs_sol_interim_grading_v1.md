# W4 capacity review: Fable vs Sol (interim grading, 10-19)

Source: Tensor64 `docs/research_notes/ULTRA_DECISION_LEDGER.md` line 179 (the same content, split by question).
Answers: `docs/research_notes/2026-10-19_w4_review_fable_v1.md` (Fable 5.1, effort xhigh) and
`docs/research_notes/2026-10-19_w4_review_sol_v1.md` (Codex Sol 6.1 xhigh). GLM Full and Flash: not run yet (Mac memory).
Graded only against evidence we already have (tonight's physical console runs, past GPU runs). "Pending" = needs
the W5 GPU proxies, 2.8B runs or synthetic physical plans.

| Q | Topic | Fable | Sol | Verdict so far |
|---|---|---|---|---|
| Q1 | Rank the families | (d) lookup 1st, (b) streamed cores 2nd, (c) MoE 3rd; drops dense/INT2/spec-decode | (d) 1st, (b) 2nd, (a) dense 3rd, MoE 6th | Agree on top two (matches tonight's SD data). MoE vs dense: pending W5. Fable drops INT2 in Q1 but calls it the top lever in Q4 (inconsistent) |
| Q2 | Pre-registered predictions | numeric table | numeric table | Pending (scored when proxies land) |
| Q3 | Resolve L255 vs L257 | No-training stratified cloze re-score (cheap, decisive) | Capacity-by-data training factorial (costs GPU) | Fable better; re-score queued as a candidate action |
| Q4 | Kernel levers | per-row INT4 150 MMAC/s; INT2 125 (at or below INT4) | per-row INT4 165; INT2 160 | Both over-predicted per-row gain (measured: none). Fable right on INT2 direction (INT2 is slower than INT4); Sol's "top lever = per-row INT4" contradicted |
| Q5 | MoE design | prev-token routing; table on SD | same | Both match measured +0.012 routing penalty and SD data; quality odds pending |
| Q6 | SD per-token lookups | build them; risk = tail latency | build them; risk = undertrained rare rows | Both right to build. Fable's risk tested tonight and did not occur (max 1.33 ms over 201,600 reads); Sol's pending W5 |
| Q7 | Synthetic physical plans | MoE slot-reuse + SD, ping-pong + SD | same plans | Sol better on independence (own predictions 560/550 ms; Fable reused the brief's SIM numbers); physical runs pending |
| Q8 | Data / evaluation | data diet, teacher distillation, >=5k cloze + >=1k IF eval | not yet graded | Fable concrete and cheap |

Interim: Fable is more decisive and proposes cheaper tests; Sol hedges more but is more independent on Q7.
Neither is clearly better overall. The final grade waits for GLM Full/Flash and the pending runs.
