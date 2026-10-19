# Luna task: W5 experiment compute audit (2026-10-19)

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
Measure how well the experiment compute is used and propose concrete changes that give more decisions per GPU-day.

## Inputs (WRX80 is READ-ONLY for you: ssh wrx80, cmd shell, `cd /d X && ...`; never write there)
- Queue: `T:\z-scratch\t64q1\repo\experiments\t64_quality\queue_english_facts_long_wrx80_v2.py --status` (read-only), queue
  dir `T:\z-scratch\t64q1\queue\english_facts_long_20261013\` (state.json, appended_jobs.json: read only), run dirs
  `T:\z-scratch\t64q1\runs\*\progress.json(l)` and `receipt.json`, eval dirs `T:\z-scratch\t64q1\evals\`.
- Ledger entries 2026-10-13 .. 10-19 for what each run decided.
- GPUs: 2x RTX 4090 (lanes 0/1), 1x RTX 3090 (direct runs, z-voice, teacher serving); the Mac Pro (GLM Full, teacher runs).

## Deliverable: `docs/research_notes/2026-10-19_experiment_compute_audit_v1.md`
1. Last 7 days per GPU lane: busy hours by job kind (pretrain, SFT, eval, factual, ifeval), idle hours, gaps between jobs, runs that
   failed or were rerun (hours lost).
2. Throughput: tok/s per run family and an MFU estimate (state the FLOP/token formula; loops count as compute; Engram lookups not).
3. Decisions per GPU-hour: which runs changed a decision (ledger) vs confirmations or noise-level results.
4. Proposals ranked by GPU-hours saved or decisions gained: a proxy-scale ladder (short runs at 2-3 sizes to rank architecture
   candidates before full 2.8B runs, with the evidence that rankings transfer at this scale), seed policy, eval batching/offload,
   lane plan given the owner's rule (free GPUs go to Qwen labeling; IF arms outrank labeling), Mac use.
