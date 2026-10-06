# Original Tensor64 audit prompt

This is an exact copy of the task prompt supplied to the GLM-5.3 Flash audit harness.

~~~text
You are performing a source-grounded architecture audit of Tensor64's current co-design evidence pipeline. The project priority is NOT further Falcon micro-optimization; it is collecting physical N64 telemetry and building a calibrated co-design simulator that can discriminate prospective neural-network architectures before checkpoints exist, then connecting those architectural hypotheses to training/evaluation.

Repository: /Volumes/NVM/AI Coding Projects/Tensor64

Read first:
1. AGENTS.md
2. docs/REPOSITORY_WORKFLOW.md
3. the current benchmark-ladder / living-plan documents you discover
4. codesign simulator/calibration code
5. benchmark extraction/schema code and tests
6. recent physical-result manifests or summaries that are already in the repository when useful

Do not modify files, run hardware, upload ROMs, access the serial channel, or change repository state. You have read_file, grep_search, and glob for repository inspection plus web_search and web_fetch for bounded public Internet research. Never send repository contents, local paths, secrets, credentials, or private data to a web tool; use web evidence only as supplementary context and distinguish it clearly from repository evidence.

Question:
Given the evidence Tensor64 can collect today and the current co-design simulator/calibration architecture, what are the highest-value missing measurements, model abstractions, or validation experiments needed to make architecture decisions for a custom N64 neural model?

Work agentically through the codebase. Trace physical telemetry from capture/extraction through calibration and simulator consumption. Distinguish what is already measured, what is inferred, and what is currently unidentifiable. Pay special attention to CPU/RSP/RDP/PI overlap, memory movement and contention, DMA boundaries, cache effects, synchronization/stall costs, primitive costs, sequence/prefill/decode scaling, and any mismatch between available telemetry and simulator parameters.

Return:
- a concise current-state map of the evidence pipeline;
- at most 7 prioritized gaps, each with exact source files/functions or schemas, the mechanism that makes it a decision blocker, and the smallest hardware experiment or software change that would resolve it;
- which candidate architecture dimensions can already be compared credibly today versus which cannot;
- a recommended next 3 physical benchmark experiments and next 3 simulator/code changes;
- any apparently redundant/deprecated evidence requirements that should be retired so they do not distract future agents;
- explicit rejected concerns where source inspection showed the issue is already handled.

Prefer deep source-grounded analysis over breadth. Cite exact paths/functions/fields. Zero findings is acceptable if the system is already sufficient; do not invent gaps.
~~~
