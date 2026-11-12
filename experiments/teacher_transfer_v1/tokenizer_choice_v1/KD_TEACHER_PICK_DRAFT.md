# KD teacher pick and per-teacher tokenizer table (DRAFT, b-tox / t-train.8)

Status: draft written 2026-11-12 while the e3v2 held-out evals and the DeepSeek-reference rescoring run. No teacher is
picked yet: the owner rule (b-tox, 2026-11-12) is to pick only from the family-neutral arms below. Numbers marked
OLD come from the 391-answer panel whose reference author is unresolved (family-biased); do not decide on them.

## Evidence so far

| Teacher | OLD ref BPB (391, T=1) | DeepSeek-ref BPB | Human-ref BPB (E0 v2 dev) | Temp-fit BPB | Notes |
|---|---|---|---|---|---|
| Qwen | 0.849 | pending | pending | pending | strongest on OLD panel |
| Ling-3.0-tiny | 0.855 | pending | pending | pending | strong new candidate |
| Nemotron | 0.867 | pending | pending | pending | |
| Mellum2 | 0.927 | pending | pending | pending | Q8_0 GGUF only; vLLM cannot load it |
| Granite 4.1 | 1.166 | pending | pending | pending | |
| Gemma4 | 1.428 | pending | pending | pending | confidently-wrong, not a template fault (top-1 match 35.5%, NLL/token 5.14); temp rescore is the fair check |
| Xing4.0 | n/a | pending | pending | pending | job 322 failed, needs llama.cpp b12174 |
| LFM2.5 | n/a | pending | pending | pending | final-answer SeqKD only; think arms (a)/(b) via lfm_think_arms.py |

Inputs on disk: DeepSeek refs `Tensor64-Private/working/b-tox-dsref/dsref391.jsonl` (391 rows, author, effort 100, seed
1996 per row); human arm `humanref_dev860.jsonl`; temperature fit `kd_engine_v1/temp_rescore.py`.

## Pick rule (predeclared)

1. Rank by report-fold BPB at the fit-fold temperature T*, on DeepSeek refs and on human refs; a teacher must be in the
   top three on both arms. Disagreement between arms is reported, not averaged away.
2. Hard gates: factual non-regression and EOT/stop behaviour (teacher must end answers), and a tokenizer route
   (below) that gives exact or cheap KD.
3. Ties: lower teacher cost per position (b-rd6e batched scorer, ~3,000 tok/s measured on a shared 4090 with top-32).

## Per-teacher student tokenizer (from the 11-10 Web design review; the 11-11 kd-teacher-selection review wins on overlap)

| Teacher | First tokenizer to test | Why / constraint |
|---|---|---|
| Nemotron | P16 | existing frozen P16 route |
| Gemma4 | P16 | |
| Qwen | C16 | closure route |
| Ling | C16 | |
| Mellum2 | C16 | E2b: one fp32-logZ score cache (64-128 positions) replayed against P16, I12, C16 |
| LFM2.5 | P16 | final-answer SeqKD only; no faked no-think soft labels |
| Xing4.0, Granite | undecided | no data yet |

Candidates: P16, I12, C16, T16/T8/T4, S16 (S16 gated on b-7bk.10). Rank experiments to run, not winners; re-rank on one
predeclared measurement: two-seed paired held-out answer BPB at matched FLOPs, factual and EOT non-regression as a hard
gate, console ms per completed answer as tiebreak. Status of the e3v2 P16 vs C16 held-out numbers: pending (evals running).
