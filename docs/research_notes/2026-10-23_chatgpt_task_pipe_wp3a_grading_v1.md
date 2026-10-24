class: grading
decision: Which constants of the Pipe WP3a softmax inventory (VR4300 FP latencies, per-block cycle model, 44.18 ms scenario) may feed the first Pipe-to-Tick interface table (kernel -> cycles and stall causes) and which must stay UNKNOWN until a console measurement; t64-codesign (Tensor64 co-design Lead) applies the result.

# Blind second grade: Pipe WP3a, instruction inventory of the VR4300 CPU softmax stage (read-only on repositories)

You are an independent grader. Another worker produced a reproducible inventory and a cycle model; grade it from the sources, not from anyone's opinion of it. Read via Desktop Commander on the Mac Pro, repo root /Volumes/NVM/AI_Coding_Projects/Tensor64.

Read:
- docs/research_notes/2026-10-23_pipe_wp3a_softmax_inventory_task.md (the task that was given)
- docs/research_notes/pipe_wp3a_20261023/ : RESULT.md, inventory.md, inventory.json, ideal_cycles.md, deep_research.md, gen_inventory.go, fv3_r1_attention.objdump.txt
- benchmarks/n64/e2e_decoder_v1/e2e_core.c (softmax loop, about lines 240-260) and the definition of t64_expf (find it under benchmarks/n64)
- docs/research_notes/2026-10-22_pipe_microarch_scheduling_plan_v1.md (what Pipe is for)
Do NOT read docs/research_notes/pipe_wp3a_20261023/REVIEW_t64-codesign.md (a previous grade; you are the blind second grader).

Context: CPU is a VR4300 at 93.75 MHz. MEASURED-PHYS anchor from the console: softmax stage 82.043 ms in capture fv3_r1 token 3. The worker's scenario sums FPU latencies to ANALYTIC 44.18048 ms (53.85% of the anchor) and states this is not an attribution of measured time.

Grade each item PASS, FAIL or UNVERIFIABLE with line-quoted evidence (file:line plus the quoted text):
1. Inventory vs objdump: recount instructions per basic block from fv3_r1_attention.objdump.txt independently (not by running gen_inventory.go first); report any block or count that differs.
2. Operation counts and the 202-cycle row table: recompute from the blocks; check the trip counts (20 calls per token, rows per call) against the C source and say which are scenario assumptions rather than facts.
3. VR4300 latency and interlock claims (ADD.S, SUB.S, MUL.S, DIV.S, CVT.S.W, C.cond, dependent-result stall rules, load-use, branch-delay): for each, find a public primary source (NEC VR4300 user's manual public copies, GCC vr4300 machine description, binutils, n64brew documentation, MAME/ares/cen64 source) and state which claims you could confirm, which contradict, which you could not find. Page citations the worker gave that you cannot open must be marked UNVERIFIABLE, not accepted.
4. Caveats: does RESULT.md claim more than the evidence supports anywhere (for example attributing measured time, or treating the n=128 ceiling as the actual token position)? Quote the sentences.
5. Interface use: list which numbers from this inventory could safely go into a table of the form kernel -> {cycles, stall breakdown by cause, issue pairs} that an event simulator reads, and which cannot; name the single console measurement that would most reduce the remaining uncertainty.

Output: one Markdown report in the task directory, concise (a table of the five items first, then evidence), every claim with file:line or a URL and the date you read it. If you cannot determine something, say so and stop; do not guess. Never touch: repositories, running processes, other agents; do not edit files outside the task directory.
