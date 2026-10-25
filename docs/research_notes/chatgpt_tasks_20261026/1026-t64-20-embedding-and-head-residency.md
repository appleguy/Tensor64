class: writeup
decision: Where the embedding table and the output head live (RDRAM, cartridge streamed, factorised or tied) at 8K, 12K and 16K vocabularies, judged by RDRAM bytes, PI bytes per token and quality risk; the answer feeds geometry choices in the next probe ROM.
power: High

# Embedding and output-head residency at 8K, 12K and 16K vocabularies

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the output head is a matrix-vector product over the whole vocabulary every token; the embedding is a row lookup. A dense 16K head costs real milliseconds and about 2 MB of RDRAM or an extra PI stream; factorised and shortlisted heads change quality in ways not yet tested. Vocabulary pricing in Tick and a head probe already exist.

Read first: docs/research_notes/2026-10-24_chatgpt_task_head16k_bottom_out_v1.md, docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md, docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md, docs/research_notes/2026-10-22_event_token_sim_v1_increment6_capacity_partial.md.

Do, in order:
1. List the head and embedding designs already priced or measured (PHYS or SIM-TICK, file and section) and the numbers.
2. Enumerate residency options: embedding in RDRAM versus streamed rows; head tied or untied; dense, factorised (rank r), two-stage clustered or adaptive softmax, and candidate shortlist from the Engram or an n-gram draft.
3. For each, RDRAM bytes, PI bytes per token and RSP ops per token at 8K, 12K and 16K (ANALYTIC from cited constants).
4. Evidence (EXTERNAL, URL and date) on quality of factorised, clustered and shortlisted heads at 100M scale.
5. Recommend a primary design and a fallback, and the single physical probe or Tick run that would decide between them.
Done when: report of at least 2,500 words with the comparison table.

## Latest evidence (added 2026-10-25 00:2x AM PDT, after this task was drafted; read before the steps above and use it)
- The per-pack weight check is measured: +36.69 ms/token end to end at fast PI (PHYS, 5 paired sessions; docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md). A head streamed from the cartridge pays it per pack: show head bytes per token with and without it. Owner decision on record (2026-10-23): design around a Qwen-mix 16K tokenizer with 12K then 8K fallback; 8K stays the shipping size until a factorised-head quality test exists.
- The geometry audit priced head work as part of matched compute: an 8K tied full-rank head is 4,194,304 MACs at width 512 and its measured time is 34.416 ms/token PHYS (2026-10-20_vocab_cost_n64_v1.md); head MACs grow linearly with width, so a wider trunk moves the head's share. The audited K/V-first-loop-only semantics also change the active-MAC totals by about 2% (rows G2). Use these when you trade head rank against residency.
- A teacher-projected rank-128 head is only partly defined: on the one real table measured (proxy Qwen3.5-0.8B-Base, d 1024, tied, 16,383 exact rows) the table projected to 512 keeps 48.0 % of its energy at rank 128 and 35.1 % at rank 64 (Gaussian same shape 30.9 % / 16.2 %), `experiments/teacher_transfer_v1/init_table_spectrum_RESULT.json`, energy shares not loss. A9 head factors are 2,162,688 parameters and the input table 8,388,608 (tests assert both). If you propose residency or streaming changes to the head, say what happens to a teacher-initialised head under the same rank cut.
- Looped-depth thread landed and was audited (t64-codesign 2026-10-25 09:3x AM PDT, rows T17-3 and T17-8): a resident 2-block core is 3,014,656 B of INT4 codes, a full 16K tied head 4,194,304 B and the rank-128 head 1,081,344 B (recomputed), against 8,388,608 B of RDRAM; the PHYS resident looped decoder (8K full head) peaked at 6,498,368 B, so a resident core plus a full 16K head is the tight case and a resident head must be priced with the per-pack check absent (resident tables are not covered by it).

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
