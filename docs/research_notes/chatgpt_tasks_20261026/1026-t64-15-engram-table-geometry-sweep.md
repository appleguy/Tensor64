class: repo-work
decision: Which Engram table geometry (n-gram orders, rows, hash heads, row dimension, bits per value) maximises quality per cartridge megabyte across 64 MB, 256 MB and 512 MB budgets; t64-codesign reviews the sweep code and uses it to pick probe geometries.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Engram table geometry sweep: capacity, collisions and bytes per row

Owner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Facts: the Engram design stores hashed n-gram rows in cartridge memory (and on microSD for larger tables). Earlier audits measured hash aliasing and collision-aware pilots on small data. A table that is too large wastes capacity; too small collides. The sweep must use the existing audits' definitions of aliasing.

Read first: experiments/t64_quality/{audit_ultra_engram_hash_aliasing.py,audit_engram_v2_compaction_and_collisions.py,audit_collision_aware_engram_lm_pilot.py}, docs/research_notes/2026-10-14_engram_v2_diagnosis_and_design_v1.md, docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md, docs/research_notes/2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md.

Do, in order:
1. Summarise what each audit established (collision rate, quality effect, assumptions); mark UNVERIFIED if you did not read the code.
2. Write a CPU sweep tool (new file under experiments/t64_quality) that, given a token stream (use a public fixture already in the repo or SYNTHETIC Zipfian data; no Private reads), orders 2 to 4, row counts, head counts and bits per value, reports the unique n-gram coverage, the collision rate and the cartridge bytes, and ranks configurations at 64 MB, 256 MB and 512 MB.
3. At least 20 tests, including property tests (a bigger table never collides more; bytes equal the stated formula).
4. A recommendation table with one geometry per budget and what a trained-quality trial must measure to confirm it.
Done when: tests pass in your worktree (quote counts) and the recommendation table is in RESULT.

## Latest evidence (added 2026-10-25 02:3x AM PDT, after this task was drafted; read before the steps above and use it)
- The tokenizer-fair scorer landed and was audited (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T3-1..T3-6): experiments/teacher_transfer_v1/shared_byte_bpb.py (shared-byte reset bits-per-byte, 51 test cases pass on main). A trained-quality trial that confirms a geometry must report bits per byte on that scorer's contract, not token loss, because the Engram key hash and row count interact with the tokenizer; label the scorer row as a pre-declared secondary sensitivity row next to the frozen primary.
- The capacity cost model for distillation data landed (rows T5-1..T5-8 in the same note): quality per cartridge megabyte comparisons must say which token budget and which corpus bin mix each row was trained on; the books bin is above the G4a ~4% cap.
- Architecture cards landed and were audited (t64-codesign 2026-10-25 03:1x AM PDT, rows T8-1..T8-9 of docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md; frozen numbers in codesign/architecture_family_cards_v1/): the packed layout is 15 rows x 34 B = 510 B per 512 B sector (ANALYTIC, 2 B slack), 8 sector reads per token = 4,096 B staged; the 12x table is about 434 MB on the SD card (2026-10-22_capacity_plan_v2_fast_pi.md lines 35 and 42), so Engram adds no cartridge bytes. Cartridge INT4 codes before scales and padding: dense card 17,793,024 B, lookahead MoE 62,029,824 B (92.4% of 64 MiB, already fitted by the A2 console builds), hybrid 11,791,844 B (v2 card with FFN 1472, rows T8-10 and T8-11; the v1 figure 12,037,604 B is superseded).
- Capacity and headroom arithmetic was independently recomputed and corrected (2026-10-25, rows T16-1..T16-7 of the queue C disposition; tests in `audits/fastpi_capacity/`, 12 pass): the G6 MoE total is 0.918B unique parameters (not 0.94B), the 12x Engram image is 1.611 GB in the 4-rows-per-sector layout and 433.715 MB packed 15 rows per sector (the 429.521 MB builder figure is still to be re-derived), and the checked production token is 875.998 ms (+36.689 ms for the per-pack integrity check) while the older SIM table excludes that check.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
