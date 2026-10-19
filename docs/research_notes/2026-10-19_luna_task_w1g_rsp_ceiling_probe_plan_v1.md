# Luna task: W1(e)(f)(g) RSP/CPU compute ceiling, RDRAM bandwidth, probe plan (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Co-design Lead (`t64-codesign`). The receipt to me is authorized: finish
by writing the zd result file this tab was given (no herdr message, no selector). Context: owner P0 capacity plan
`docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md`. Owner (2026-10-19): "Are we fully utilizing the compute of both CPU
and RSP to the extent it could be conceivably valuable, pegging the data transfer busses (both RDRAM and PI Bus) [...]?"
Measured today: INT4 GEMV 120.7 MMAC/s = 24% of the 500 M 16-bit MAC/s analytic RSP peak; the CPU is blocked during RSP calls
(270 ms RSP-call wall + 169 ms CPU stages per token); RDRAM bandwidth was never measured (W0 budget sheet
`docs/research_notes/2026-10-19_n64_resource_budget_sheet_v1.md`).

## Rules
Before hardware reasoning, load and follow `.agents/skills/n64-reference-research/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`,
`.agents/skills/physical-evidence/SKILL.md`; use the corpus `/Volumes/NVM/n64-research` (read its `AGENTS.md`,
`n64-reference/RESEARCH_MAP.md`, `skills/n64-corpus-navigation/SKILL.md`, then `n64-rsp-and-sp-dma`, `n64-rdram-and-ri`,
`n64-cache-and-dma-coherency`, `n64-pi-dma-analysis`) and cite primary locators. Do not copy private/restricted source text into the repo.
Labels: MEASURED-PHYS / ARES (emulator) / HOST / SIM / ANALYTIC / CLAIMED, each with a path. NO console, SC64 or serial use in this task
(physical runs come later under the HIL lock). Never touch running WRX80 jobs, GPUs, queue files, other agents' uncommitted files,
anything under `~`, paid APIs. Commit only your files (`git pull --rebase --autostash`, commit, push). Tests (if you add code):
`/opt/anaconda3/bin/python3 -m pytest -q <file>` from repo root (no -I).

## Deliverable: `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`
1. Inventory of existing physical/emulator results that already answer parts of this (do this first; the W0 sheet may have missed them):
   `benchmarks/n64/cost_primitives_rev4_cpu_rsp.z64`, `cost_primitives_rev4_rsp_compute.z64`, `cost_primitives*` PI ROMs,
   `build_ternary_probe` + `2026-10-10_ternary_rsp_decode_probe.md`, `2026-10-10_bitnet_ternary_simd.md`, codesign_probe packed-format
   cases, any SP DMA RDRAM<->DMEM rate, CPU memcpy/cached-read rate, CPU GEMV or CPU INT8 dot timing. Results live in
   `benchmarks/n64/results/physical-sc64` (symlink to Tensor64-Private) and `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/`.
   Table: quantity, value, label, path, still-valid? (code changed since?).
2. Cycle accounting of the promoted INT4 kernel `benchmarks/n64/kernels/rsp_scaled_i4.S` (HEAD copy, see `2026-10-17_rsp_ucode_audit_v1.md`):
   per 64-weight group and per output chunk: vector loads, unpack ops, multiply-accumulate ops, scale/zero-point ops, reductions,
   DMA issue/wait, scalar overhead, NOPs/stalls. Decompose the gap from 500 to 120.7 MMAC/s into named causes (cycles/MAC each) and
   reconcile with the measured rate (state the residual you cannot explain).
3. Analytic ceilings (cycles/MAC, MMAC/s, DMEM layout feasibility in 4 KiB, RDRAM->DMEM bytes/s needed) for:
   (a) current INT4 with the audit's safe fixes; (b) symmetric INT4 with per-output-row scale (no zero point, no per-64 group scale)
   - this changes the quantization contract, so also say what QAT change it needs; (c) INT8 weights; (d) INT2 and ternary (5-trit
   and 2-bit packings; reuse the ternary probe design); (e) batch-k GEMM, k = 2, 4, 8 activation columns sharing one weight unpack
   (multi-token verify / speculative decode), including DMEM and accumulator limits; (f) VR4300 CPU GEMV for INT8/INT4 weights (cycles/MAC
   from instruction counts + cache behavior; use any measured CPU numbers), and a CPU+RSP split (CPU takes a row slice while RSP runs)
   with the RDRAM contention risk. For each: the binding limit (vector issue, unpack, DMEM, SP DMA, RDRAM) and a confidence.
4. RDRAM bandwidth: what the corpus says (primary locators) about RDRAM peak and sustained rates for SP DMA, PI DMA and CPU cache-line
   fills; the concurrent PI + SP DMA + CPU case. Then a probe design that measures: SP DMA RDRAM->DMEM sustained MB/s vs transfer size;
   CPU cached sequential read MB/s; both while a PI DMA runs (PWD=5); and RSP GEMV rate with and without a concurrent PI stream.
5. Probe plan: at most 3 physical probe ROMs (reuse existing harnesses: `cost_primitives*`, `codesign_probe.c`, SOL5 build scripts), each
   with the exact cases, FROZEN predicted values with 80% intervals (from items 2-4), acceptance checks (exact output CRCs vs a CPU
   oracle), the `benchmarks/n64/crash_recovery.c` requirement (AGENTS.md), and estimated build effort. Rank by decision value for W1:
   which measurement most changes the Pareto table (e.g., if per-row-scale INT4 or batch-k doubles MMAC/s, the whole frontier moves).
Do not implement the ROMs in this task; I review the plan first.
