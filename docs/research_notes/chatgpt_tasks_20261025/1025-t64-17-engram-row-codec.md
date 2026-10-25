class: repo-work
decision: Whether any Engram-on physical claim is unblocked: one canonical row codec and a trained-checkpoint to SD-bank exporter; t64-codesign reviews the diff and integrates, the hardware lane uses it.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Engram row formats: verify the three-format claim, write one canonical codec and the missing exporter skeleton

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Context: an earlier thread claimed three incompatible Engram row formats (INT8 66 bytes in export_engram_v2.py; INT4 low-nibble-first two's complement in engram_reference.c; INT4 high-nibble-first offset-binary in x5r_decode_row), that the same quantised values pack to different bytes, that K/V quantisation order differs between the generic exporter and the SOL11 bank, and that no trained-checkpoint to SD-bank exporter exists. These were reproduced by hand but the sources were NOT re-read. Treat all of it as UNVERIFIED.

Read first: experiments/t64_quality/{engram_v2.py,export_engram_v2.py,test_engram_v2.py,test_export_engram_v2.py}, benchmarks/n64/{engram_reference.c,test_engram_reference.c}, benchmarks/n64/heldout_x5_v6/{x5v6_engram_real.h,test_x5v6_engram_real.c}, docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md, docs/research_notes/2026-10-14_engram_v2_diagnosis_and_design_v1.md.

Do, in order:
1. Re-read the sources and write down, with file and line, which claims hold.
2. Write one canonical row codec spec (docs/research_notes/2026-10-25_engram_row_codec_spec_v1.md), a Python reference codec, and shared test vectors consumed by both the Python tests and the existing C host tests.
3. Conversion functions between the formats that really exist, with round-trip property tests.
4. If the exporter gap is real, an exporter skeleton that writes the SOL11 bank format from an engram_v2 state dict, tested on a tiny random-initialised fixture (no real checkpoint; never read Private).
Done when: all Python and C host tests pass in your worktree (quote counts), and RESULT lists which of the earlier claims were confirmed, refuted or UNVERIFIED.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
