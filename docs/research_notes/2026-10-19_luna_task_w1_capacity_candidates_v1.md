# Luna task: W1 capacity candidate calculator + Pareto table (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh), assigned by the T64 Co-design Lead (`t64-codesign`). The receipt to me is authorized: finish
by writing the zd result file this tab was given (no herdr message, no selector). Part of the owner's P0 capacity plan
`docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md` (read "Why now" + W1/W2 rows). Owner's words (2026-10-19 14:5x):
"Is there anything we can do to make the model larger and more capable before we invest in much more highly detailed training? Are we
fully utilizing the compute of both CPU and RSP to the extent it could be conceivably valuable, pegging the data transfer busses (both
RDRAM and PI Bus), using the full space of SC64 SDRAM and ideally SD Card space up to 512MB, etc? [...] Does our simulator allow us to
iterate on more model design concepts accurately?"

## Rules
Label every number MEASURED-PHYS / MEASURED-GPU / SIM / ANALYTIC / CLAIMED with a file path (or the arithmetic). Never collapse labels.
SIM terms outside a calibrated domain are marked SIM-EXTRAP; scenario knobs without any measurement are ANALYTIC-SCENARIO.
Never touch: running WRX80 jobs, GPUs, queue state/wave JSONs, the N64 console / SC64 / serial ports, other agents' uncommitted files
(e.g. `docs/research_notes/2026-10-18_data_lead_cursor.md`, untracked `experiments/t64_quality/g3b_*`), anything under `~`, paid APIs.
Read-only on WRX80 (ssh via `sudo -n ssh` if plain ssh fails) only for finding eval JSONs. `nice -n 10` for compute. Commit only your
files (`git pull --rebase --autostash`, commit, push); never commit Tensor64-Private content. Tests:
`/opt/anaconda3/bin/python3 -m pytest -q <your test file>` from repo root (no -I). If an input is missing, record the gap and continue.

## Inputs (read only what you need)
- W0 budget sheet `docs/research_notes/2026-10-19_n64_resource_budget_sheet_v1.md` (all current hardware numbers; start here)
- Stage model `codesign/tools/e2e_stage_model_v1.py` + its calibration under `codesign/results/e2e-stage-primitives-v1/` and held-out
  `codesign/results/e2e-heldout-L6F1536-v1/`; `codesign/tools/recalibrated_simulator_v2.py` (stream term 2.07x optimistic, W0 item 7)
- SOL5 streamed-FFN physical evidence: `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` ("Streamed knowledge-layer
  probe") and `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_stream_run3/strict.json` (per-stage
  rows for resident + knowledge work, serial and overlapped, 3 byte sizes)
- Engram/SD: `2026-10-15_engram_e2e_integration_v1.md`, `2026-10-16_engram_capacity_recommendation_v1.md`, `2026-10-17_sd_measured_v1.md`,
  `2026-10-18_flash_probe_rerun_v1.md`
- Prior MoE work (history to recover): `2026-10-14_moe_lookahead_routing_v1.md`, `2026-10-13_moe32_QAT_INT4_physical_next_gates.md`,
  `2026-10-13_moe_router_and_physical_overlap_gates_v1.json`, `2026-10-12_ultra_g3_physical_rsp_and_mature_moe_checkpoint.md`,
  `2026-10-10_moe_64mb_cartridge_optimization.md` (+ addendum), `2026-10-12_moe_capacity_cpu_probe_all_v1.json`
- Prior art card `docs/research_notes/2026-10-19_capacity_prior_art_architecture_v1.md`; ledger `ULTRA_DECISION_LEDGER.md` (L255/L257 facts)

## Part 1: MoE history (short, first)
Find out what happened to the MoE line: M3 (route-tied top-2 MoE, 91.0M, best NLL in the Oct-12 matched Mac 12k arms), MoE32 QAT,
`L120_rcsk_moe_prevtoken_early` and `L130` on WRX80. Find their eval results (repo `experiments/t64_quality/`, docs, or WRX80
`T:\z-scratch\t64q1\` eval JSONs, read-only) and any decision that parked MoE. Output: a table (run, params total/active, tokens,
val NLL / MC / other evals vs the matched dense control, decision + source). If no decision exists, say so.

## Part 2: calculator `codesign/tools/capacity_candidates_v1.py` (+ `codesign/tools/test_capacity_candidates_v1.py`)
Input: a candidate JSON (list). Output: per candidate, a JSON row and a Markdown table row with: unique params by class (resident dense,
streamed dense, expert total, lookup tables), active params/token, MAC/token (RSP GEMV, attention), PI bytes/token, SC64 SDRAM bytes,
SD bytes, RDRAM high-water estimate, predicted ms/token with per-stage breakdown and an 80% interval, the evidence label of each term,
and feasibility flags (RDRAM <= 7,597,480 B; SDRAM <= 64 MiB minus an 8 MiB ROM/code reserve; ms/token <= 1000 and <= 667).
Primitives (each documented with its calibration source and domain):
1. Resident dense: reuse the e2e stage model coefficients; generalize counts to d_model, layers, loops, FFN, heads/KV heads, vocab,
   head type (tied full / low-rank). Flag SIM-EXTRAP outside FFN 1024-1536, loops 4-6, d 512.
2. Streamed FFN over PI (fit from `video_stream_run3` per-stage rows): knowledge-layer compute = stage-model counts for its norm, quant,
   GEMV, epilogue, act at the streamed shape (the 2.07x gap is CPU per-row/per-element work, check it); PI time = bytes / measured PWD=5
   rate + per-transfer setup; hidden only if the concurrent compute window >= transfer time; residual wait and RDRAM/RSP contention
   slowdown during PI DMA fit from the serial-vs-overlapped deltas. Validate leave-one-out across the 3 byte sizes (fit 2, predict 1)
   and report residuals. Fix or deprecate the optimistic stream term in `recalibrated_simulator_v2.py` (do not silently change old
   frozen predictions; add a note). Schedule knobs: where the fetch can start (token start / after layer l), reuse count.
3. MoE with streamed experts: router GEMV (d x n_experts) + CPU top-k; expert bytes = top-k x expert size via primitive 2; routing
   source knob: `token_id_hash` (known at token start, full prefetch window), `prev_token` (known one token ahead), `early_layer`, `at_layer`
   (fetch serializes behind compute). Expert held in an RDRAM bank across loops (bank bytes counted in RDRAM) vs refetched per pass.
4. Lookup memories (Engram rows, per-layer embeddings): PI row reads using the measured 528 B / 46.7 us coalesced and 8.070 ms Engram E2E
   (L110) evidence; SD random reads at 793 us / 512 B p50, serialized with PI DMA (MEASURED-PHYS); SD bulk staging 22.17 MB/s for
   "SD-staged banks" (whole banks copied SD -> SDRAM at prompt/topic switch, cost reported per switch, not per token).
5. Weight format per tensor class: INT4 (current kernel), INT8, INT2/ternary as ANALYTIC-SCENARIO with a kernel-rate multiplier knob
   (default rows at 0.5x, 1.0x and 1.5x the INT4 MAC rate); bytes include the 2 B per 64 weights scale overhead.
6. CPU+RSP split GEMV: ANALYTIC-SCENARIO knob (CPU MAC rate, join cost); default off.
7. Batch-k verify (speculative / multi-token): ANALYTIC-SCENARIO knob for a GEMM rate multiplier at k columns and an acceptance rate;
   report effective ms per accepted token; default off.

## Part 3: candidate set + Pareto (`codesign/results/capacity-candidates-v1/` JSON + `docs/research_notes/2026-10-19_capacity_candidates_pareto_v1.md`)
Must include: R0 L255 (must reproduce ~439.8 ms + Engram ~8 ms within the stage model's error; if not, stop and report), R1 L257
(FFN 2048; ledger SIM 615 ms), R2 L258 (6 loops). Then grids (prune infeasible, keep the frontier):
(a) resident dense: d {512, 640, 768}, physical layers {3, 4, 6}, FFN {1024, 1536, 2048}, loops {1, 2, 3, 4};
(b) resident core + streamed unshared FFNs: one streamed FFN per pass or per layer, widths {512, 1024, 2048}, INT4 and INT2-scenario;
(c) MoE: shared resident FFN + top-1 (and top-2) streamed expert per layer, n_experts {8, 16, 32, 64, 128}, expert width {512, 1024},
    each routing source; SDRAM bytes shared with the Engram table (show the trade: Engram rows vs experts at fixed 56 MiB);
(d) lookups: Engram base / 1.5x, per-layer embeddings 8K x {128, 256, 512} x layers, SD-staged banks;
(e) INT2 scenario applied to resident, streamed and experts; (f)/(g) knobs at their defaults plus one optimistic row each.
Report: the Pareto frontier unique params (and active params) vs ms/token, separately at <= 1000 and <= 667 ms; the binding resource per
frontier point (RSP time, CPU time, PI bytes, RDRAM, SDRAM); the 8-10 most interesting points with a one-line "why"; and which terms are
SIM-EXTRAP or ANALYTIC-SCENARIO (these decide which physical probes matter most). Do NOT pick the final candidates; I do.
