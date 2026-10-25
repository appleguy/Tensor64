class: repo-work
decision: How 8K, 12K and 16K students are scored on identical byte spans so the vocabulary choice is not decided by scorer artifacts; t64-codesign reviews the diff, t64-training adopts the scorer.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Tokenizer-fair scorer: shared-byte-span bits per byte across 8K, 12K and 16K students

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: students with different tokenizers need bits per byte on identical byte spans. Open item from the harvested tokenizer thread: grapheme-aware and shared-byte reset scorers were drafted but never built, and the reset policy changes the scored distribution so it must be pre-declared, not chosen after seeing BPB.

Read first: experiments/teacher_transfer_v1/{subset_exact_scorer.py,span_fixtures.py,marginalization_fixture.py} and tests/, docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md, docs/research_notes/2026-10-24_task_q16_scorer_8k_and_head_binding_v1.md, docs/research_notes/2026-10-24_task_q16_scorer_adapter_v1.md.

Do, in order:
1. List the gaps in the existing scorers (grapheme splits, mid-word cuts, re-tokenised span drift) with a test that demonstrates each.
2. Implement a CPU scorer (extend experiments/teacher_transfer_v1 or the existing scorer module, whichever the code already uses) with: the reset policy as an explicit parameter, a grapheme-aware boundary option, byte-exact accounting (the sum of token NLL over a span equals the span's byte-attributed NLL), and an executable oracle on crafted public documents.
3. At least 25 tests, including property tests (random segmentations conserve total bytes; BPB is invariant under re-chunking when the model is a fixed byte-level oracle).
4. README with one-command usage; RESULT with a policy table and the measured byte coverage on the public fixtures only. Do NOT run on any Private corpus.
Done when: tests pass in your worktree and the policy table is in RESULT.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
