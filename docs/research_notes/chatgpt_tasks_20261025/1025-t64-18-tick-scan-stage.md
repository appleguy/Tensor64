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

## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
