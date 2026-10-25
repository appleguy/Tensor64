class: writeup
decision: What training sequence length, document packing and attention masking the student uses so its quality at the N64 deployment context is not hurt by train-test mismatch; t64-codesign hands the answer to t64-training and to the KV-budget work.
power: High

# Training context length, packing and masking for a student deployed at a short fixed context

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the deployed context is limited by RDRAM (KV bytes per token) and by prefill cost, so it will be much shorter than web-LLM contexts; the manifests record context_tokens for the physical ROMs. Training at a different length than deployment can silently cost quality, and cross-document attention in packed batches adds noise.

Read first: docs/research_notes/2026-10-23_prefix_cache_plan_v1.md, docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md, experiments/t64_quality/README_q16_trainer.md, docs/research_notes/2026-10-22_kd_first_plan_v2.md.

Do, in order:
1. State the deployed context lengths already used in physical ROMs and capacity plans (cite files) and what limits them (ANALYTIC where derivable).
2. Evidence table (EXTERNAL, URL and date) on short-context training for small models, packing versus padding, document masking, sequence-length warmup, and length extrapolation from short training.
3. Recommend train length, packing rule and mask for the first KD trial and for CE-only controls, and the evaluation that detects a mismatch at the deployed length.
4. Say how the choice interacts with soft-label caching (cache records are per position).
Done when: report of at least 2,500 words with the recommendation table.

## Latest evidence (added 2026-10-25 01:1x AM PDT, after this task was drafted; read before the steps above and use it)
- Bytes per context differ by vocabulary on the audit corpus (ANALYTIC, prereg Errata 1 item 3 of 2026-10-24_q16_trial_prereg_freeze_packet_v1.md): 256 tokens cover about 1,017 bytes at frozen 8K and 1,096 bytes at 16K, so any context-length or packing comparison across vocabularies must say whether it holds tokens or bytes fixed. A shared-byte scorer exists (experiments/teacher_transfer_v1/shared_byte_bpb.py) that holds bytes fixed with explicit resets; its byte budget is still unchosen. Use it to state what your packing proposal does to the 8K-vs-16K comparison.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
