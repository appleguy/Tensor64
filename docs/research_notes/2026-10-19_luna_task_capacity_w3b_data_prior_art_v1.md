# Luna task: W3b training-data prior art (2026-10-19)

Delegate task (Codex gpt-6-luna), assigned by the T64 Lead (t64-lead, Herdr pane w1:p5). Part of the owner's P0 capacity plan
`docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md` (read its "Why now" section first). Owner's words (2026-10-19):
"Is there anything we can do to make the model larger and more capable before we invest in much more highly detailed training? Are we fully utilizing the compute of both CPU and RSP to the extent it could be conceivably valuable, pegging the data transfer busses (both RDRAM and PI Bus), using the full space of SC64 SDRAM and ideally SD Card space up to 512MB, etc? Do we need a more senior analysis from Sol 6.1 xhigh or potentially even a scoped Cloud Fable 5 run, or more GLM Full runs focused on this question of maximizing model size and capability within the 1-1.5 tok/s target? Does our simulator allow us to iterate on more model design concepts accurately? Let me know if you need an N64 reset. Are we researching broadly enough in terms of prior art on both model architecture and training data? Are we using the available compute effectively for experiments? [...] Tensor64 is my highest priority project and I'm concerned that we are missing upstream insights."

Rules: evidence labels on every number: MEASURED-PHYS (physical N64+SC64), MEASURED-GPU, SIM, ANALYTIC (state the arithmetic), CLAIMED
(external, not reproduced). Every Tensor64 number cites a repo or Tensor64-Private file path; every external claim cites a primary
source you opened (paper, official repo/model card, vendor doc) with its date. Read only what you need; do not paste raw logs.
Key facts already fixed (ledger `ULTRA_DECISION_LEDGER.md`): L255 = 11.4M unique dense params + 67.1M/100.7M-param INT4 Engram table
(the old "25M" counted looped blocks); L257 (FFN 2048, ~16.1M dense) val NLL 3.0240 vs 3.0917 but MC600 acc_norm -0.030 paired.

## Never touch
Running WRX80 jobs, GPUs, the queue state files or wave JSONs; the N64 console / SC64 / serial ports (no hardware runs); other
agents' uncommitted files (e.g. `docs/research_notes/2026-10-18_data_lead_cursor.md`); nothing under `~`; no new hidden dirs; no
paid APIs. `nice -n 10` for any compute. Commit only your output files (`git pull --rebase --autostash`, commit, push). Never commit
anything under Tensor64-Private.

## Result and stop
Commit + push your output doc. Finish by writing the zd result file this tab was given (that is your receipt; no herdr message and
no selector needed). If a needed input is missing, record the gap in the doc and continue; stop only on a blocking failure, and then
still write the result file with state failed and the reason.

## Goal
A broad, current (through 2026-10) prior-art sweep on training data and recipes for 10-100M-param English models: what most improves
knowledge recall, instruction following and fluency at this scale, so we stop missing upstream insights.

## Cover (at least; add what you find)
Open pretraining corpora and their filters (FineWeb/FineWeb-Edu, DCLM, Nemotron-CC, SmolLM corpora, Dolma/OLMo releases and newer),
quality classifiers and their effect at small scale, synthetic data (textbooks, stories, QA, rephrasing of web text), distillation
(logit KD vs sequence KD from big teachers, cross-tokenizer KD), data repetition/epoch limits, tokens-per-param for tiny models,
data mixing/curriculum and annealing on high-quality data in the decay phase, knowledge-dense data (facts, Wikipedia-style) and
how tiny models store facts, instruction/IF data at small scale (verifiable constraints, DPO/on-policy preference data),
decontamination practice. Note licenses briefly.

## Our current recipe (check against the ledger before claiming novelty)
G1 corpus (general + simplewiki + facts mix, MinHash dedup; a dedup bug over-dropped 24%, being fixed), 2.8B-token runs, WSD
schedule, 1.5x knowledge rows, teacher IF SFT (ifc1/ifc2 constraint data from a local teacher), DPO path just built, 10B run L256.

## Deliverable: `docs/research_notes/2026-10-19_capacity_prior_art_training_data_v1.md`
Per idea: mechanism; best evidence (source, date, model scale, CLAIMED numbers); relevance at 10-30M dense params; what we do today
(cite the ledger); expected gain; cost (GPU hours, teacher tokens, storage); license. End with a ranked top-10 and rejected ideas.
