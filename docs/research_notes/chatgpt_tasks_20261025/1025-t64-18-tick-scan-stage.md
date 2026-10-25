class: repo-work
decision: Whether Tick can price a Mamba2 hybrid arm the moment probe measurements exist; t64-codesign reviews the diff and integrates, the Mamba2 arm draft cites it.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
power: High

# Add an opt-in scan stage to the Tick event simulator (default off, existing results byte-identical)

Owner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.

Context: Tick is codesign/event_sim (the event simulator); Sum (older analytical stage-sum) is frozen and must not be touched. The Mamba2 hybrid arm (docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md) cannot be priced because Tick has no scan stage. The scan parameters are UNMEASURED today; this task builds the plumbing, not the numbers.

Read first: codesign/event_sim/README.md, engine.py, policy.py, arm_pricing_v1.py, calibration.py and their tests.

Do, in order:
1. Record the baseline: `python3 -m pytest codesign/event_sim -q` (expected about 256 passed, 2 skipped; quote what you see) and hash the golden or frozen outputs the suite compares so you can prove they are unchanged.
2. Add an opt-in scan stage: parameters (clk per element, state bytes, DMA bytes in and out, RSP or CPU placement) read from a JSON that names each value MEASURED or UNMEASURED; with UNMEASURED values the result must carry an `unmeasured_inputs` list and refuse to claim a prediction.
3. At least 15 tests: default-off leaves every existing result byte-identical, unit tests of the stage timing, and the refusal behaviour. Add a README section and an example priced arm with placeholder values clearly marked UNMEASURED.
Done when: the full event_sim suite passes with the same counts plus your tests, and the frozen-output hashes are unchanged. Never edit freeze_*.py or anything under codesign/event_sim/frozen.

## Latest evidence (added 2026-10-24 11:3x PM PDT, after this task was drafted; read before the steps above and use it)
- Scan-state precision (HOST numerical, no cost): docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md and experiments/mamba2_scan_precision_v1/. The repo's int16 scan arithmetic (Q15 r, c, B; floor((acc+16384)/32768), saturating; exact dot) tracks a float64 scan within a 0.03% median error on the Mamba2 initialisation prior, but on the trained public Mamba2-130M (24 layers, 24 heads x 64, N 128) the median is 0.19% with 5.2% of head-windows above 1%; INT8 state fails (42% median); a 20-bit state removes the excess (median 0.024%); clipping B and C makes it worse. A wider state means 32-bit words (double the state bytes and vector work, cost UNKNOWN), so price the scan both ways.
- Fixed-point scan-row reference now on main: codesign/mamba2_ref/ (commit 1dba74f1; scan stage only: Q15 state, B, r, c, Q14 C, floor rounding, saturating).
- Scan-row facts re-read 2026-10-25 02:0x AM PDT (docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md rows T6-1..T6-9): the scan overlay benchmarks/n64/rsp/rsp_mamba_scan.S works in 8-row tiles of 1 KiB (128 B per row = N 64 INT16), double-buffered, with 32 B of (r, c) pairs in and 32 B of dots out per tile; at d_inner 512 that is 512 rows = 64 tiles per layer. The row loop issues 102 instructions (76 scalar-side, 26 vector-ALU, counted from the file), so 8 x 102 = 816 issue clk per tile before hazards (ANALYTIC, not a latency). The only PHYS DMA anchors in the repo are the SP-DMA API windows 1 KiB = 249 and 4 KiB = 589.5 CP0 Count ticks (docs/research_notes/2026-10-20_rdram_bp2_predictions_v1.json line 8). There is no scan stopwatch, so every scan clk parameter is UNMEASURED; use codesign/event_sim/rsp_pipe.py rules for any issue-stream estimate, labelled SIM-PIPE-UNVALIDATED.
- State per scan layer at d_inner 512, N 64: 65,536 B at INT16 (131,072 B at 32-bit) resident and 128 KiB read + write per token at INT16. The stage must take the state width as a parameter: the 20-bit state needs int32 limbs and a different kernel, not just wider loads.

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
