# Luna task: W3a architecture prior art (2026-10-19)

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
A broad, current (through 2026-10) prior-art sweep on getting the most capability out of a tiny LM under hard memory/bandwidth/compute
limits, so we stop missing upstream insights. Our setting: ~10-30M unique dense params resident in 7.6 MB RAM, ~120M INT4 MAC/s,
a 14.8 MB/s streaming bus from 64 MiB of cartridge SDRAM, an SD card (512 MB+) for lookup tables, 1-1.5 tok/s, 8K vocab.

## Cover (at least; add what you find)
Streamed / flash-resident weights (e.g. LLM-in-a-flash style), per-layer embeddings (e.g. Gemma 3n PLE), MatFormer/elastic models,
MoE at small scale (expert count, granularity, top-k, shared experts, fetch cost), memory layers / product-key memory /
n-gram embedding memories (Engram-style, hash collisions, table size scaling), looped / recurrent-depth / shared-weight transformers,
depth vs width at <100M params (MobileLLM-style findings), low-bit training (ternary/BitNet, 2-bit QAT) and its quality at tiny
scale, tokenizer/vocab size for tiny models, attention variants for short context on weak hardware, tiny-model distillation recipes.
Also: any project that runs LMs on retro or microcontroller-class hardware and what they learned.

## Deliverable: `docs/research_notes/2026-10-19_capacity_prior_art_architecture_v1.md`
Per idea: one-paragraph mechanism; best evidence (source, date, scale, CLAIMED numbers); does it transfer to our constraints (which
bus/unit it spends, ANALYTIC estimate of cost per token on our hardware using the plan doc's numbers); have we tried it (grep the
ledger and research_notes; cite the entry) and with what result; expected gain; cost to test. End with a ranked top-10 to test and
a list of ideas rejected and why. Include ideas that contradict our current direction.
