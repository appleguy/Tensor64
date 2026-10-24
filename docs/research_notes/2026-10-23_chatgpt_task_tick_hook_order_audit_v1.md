class: deep-review
decision: Which Tick (codesign/event_sim) event hooks disagree with the ROM's real call order in benchmarks/n64/heldout_x5_v6/x5v6_main.c, beyond the router_finish() position already fixed, and which failing tests and fixes enforce ROM order; t64-codesign (Tensor64 co-design Lead) applies the result to Tick.

# Audit Tick's hook order against the ROM call order (read-only on repositories; drafts go in the task directory)

Tick is the repo's event-based token simulator (SimPy). It replays a calibrated per-token program (trace events: TOKEN_BEG, STAGE_*, PASS_BEG/END, FENCE_*, RSP_*, TOKEN_END) and attaches policy/extension hooks at chosen events. A bug of this kind was just found: the ROM runs `router_finish()` in `stream_token_end()` right after the last layer pass and BEFORE the final norm/head, but Tick ran the forced router block at TOKEN_END (after the head) and let the next token's first load issue after 40 chunks. It put the next token's first PI load about 26 ms late at no-SD fast PI and caused a 9.85 ms error in the scored wall. Read `docs/research_notes/2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md` section 20 for the evidence and the fix (commit e4370bb7, `forced_at="pass_end"`).

Read (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, via Desktop Commander):
- benchmarks/n64/heldout_x5_v6/x5v6_main.c (stream loop, fence loop around lines 1170-1260, `stream_token_end`, `sd_service`, token start/end, router code), x5v6_router_defer.h, and the overlap headers it includes (x5v6_overlap.h, w7_pipe.h, x5v6_trace.h)
- codesign/event_sim/resim.py (`_cpu`, `_try_issue`, `_service`, SD hold logic), router_extension.py, overlap_model.py, policy.py, predict.py
- codesign/tools/a2_fastpi_posthoc/ (README and the three scripts), docs/research_notes/2026-10-22_event_token_sim_increment10_overlap_freeze.md
Never open anything under /Volumes/NVM/Tensor64-Private (any path), nor edit any repository file, nor touch running processes or other agents. Public repo paths only.

Do:
1. List, in ROM execution order for one decoded token, every point where the CPU's order of work decides when a PI load is issued, when SD is serviced, when router chunks run, when an RSP command is submitted or waited, or when overlap stages start. Give file:line and the quoted code for each.
2. For each point name the Tick event or hook that stands for it (resim.py case or extension method, file:line). Mark each MATCH, MISMATCH or UNVERIFIABLE (for example Tick has no event for it). A mismatch needs the ROM line, the Tick line, and a plain statement of what Tick does differently.
3. For each MISMATCH say which cases it could change (no SD, SD hold, SD scheduled, ctrl PI, fast PI, overlap ROM, MoE/router ROM) and the expected SIGN of the wall error. Give a size only if public numbers in the files above support it; otherwise write UNKNOWN. Do not guess sizes.
4. For each MISMATCH write a failing test and a minimal fix as drafts in the task directory (pytest style, using only synthetic programs in the test, no capture files), keeping the default behaviour of existing freezes unchanged (add an opt-in option the way `forced_at` was added).
5. Rank the mismatches by how much held-out error they could explain, and name the single physical measurement (a trace field or small probe) that would confirm the top one.

Output: one Markdown report in the task directory, a table first (point, ROM file:line, Tick file:line, verdict, cases affected, sign), then evidence and the draft tests/fixes as separate files. Every claim cites file:line. If you cannot determine something, say so and stop; do not guess.
