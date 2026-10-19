# Luna task v2: W1 capacity candidate calculator + Pareto table (2026-10-19 16:15 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). This REPLACES v1
(`2026-10-19_luna_task_w1_capacity_candidates_v1.md`): read v1 in full for Rules, Inputs, Part 2 primitives and Part 3 candidate set;
everything there still applies except the changes below. v1's worker stopped at the R0 gate; its diagnostic and the recovered MoE
history are in `/Volumes/NVM/AI Agent Runtime/state/zd/20261019-154939-1f93/baseline_gate.md` (copy the MoE history table into your
Pareto doc as Part 1; do not redo it).

## Changes vs v1
1. Calibration basis. The e2e stage table (`codesign/results/e2e-stage-primitives-v1/`) was fitted on the pre-SOL5 e2e L30 hw_run2
   build at context 5-42; it predicts 586 ms at context 128 vs the SOL5 default build's measured 439.815 ms. That is a stale-build
   calibration, not a model error to stop on. Recalibrate the same per-stage primitive form on the SOL5 default build
   (`/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_cached_wait_run2/strict.json` and
   `decoder_analysis_resume_20261016_v2.json`; use prefill rows where present for per-element terms, as `calibrate()` does) and write it
   as a NEW table `codesign/results/e2e-stage-primitives-sol5-v1/` (never edit the old one). R0 gate becomes: (a) in-sample reproduction
   of 439.815 ms within 1%; (b) cross-build consistency check against `video_stream_run3` resident-only control (416.488 ms, no head,
   older build without the cached-ACT overlay that saved 10.349 ms): report the residual, do not stop on it. Label the SOL5 table
   "SIM, SOL5-calibrated, no held-out yet" everywhere (its held-out comes from W2 physical runs).
2. Kernel scenarios: use the frozen predictions in `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` section 3
   (current INT4 121; per-row-scale INT4 150 [115,185]; INT8 65; signed INT2 145 [80,230]; batch-k INT4 k=2/4/8 160/205/245) as
   ANALYTIC-FROZEN-PREDICTION knobs (median and both interval ends), instead of v1's 0.5x/1.0x/1.5x defaults. CPU GEMV: 9-13 MMAC/s
   frozen prediction; the CPU/RSP split row uses that doc's 1/16-split estimate.
3. Batch-k only helps decode through speculative / multi-token verification. Model it as: draft cost (knob: prompt-lookup ~0, n-gram
   table lookup, or early-loop self-draft = loops_draft/loops of the body) + one verify pass at batch-k GEMV rate, where per-token CPU
   stages (norm, quant, epilogue, act, asoft, rope, kvstore) and attention scale with k (no amortization) and the head scales with k.
   Report ms per accepted token vs acceptance rate (0.3 / 0.5 / 0.7 / 0.9) so the break-even acceptance is visible. Acceptance itself is
   being measured separately; do not assume a value.
4. Also report, for the baseline and the frontier points, Amdahl shares: RSP GEMV+head, attention RSP, CPU stages, PI wait. If CPU
   stages dominate after a kernel speedup, say so explicitly (it decides whether kernel work or CPU-stage work comes first).
5. The candidate JSON maps 1:1 onto `experiments/t64_quality/t64cs_hybrid.py` T64CSConfig (d_model, n_heads, n_kv_heads,
   n_physical_layers, loops, loops_per_group, shared_ffn_hidden, use_moe, num_experts, expert_ffn_hidden, top_k, route_mode,
   moe_route_source, core_resident, n_groups, engram_v2, head_rank); model the streamed family also as the trainer's ping-pong cores
   (core_resident=False, n_groups>1: each group PI-streamed once per token then looped in RDRAM; count prefetch bank(s) and say when
   double-buffering does not fit 7,597,480 B). Mark what the trainer cannot express (per-layer embeddings, INT2 QAT, per-loop LoRA
   deltas) as needs-trainer-work. Add family (i): per-loop low-rank deltas (rank 2/4/8 on q,o,gate,up,down) on the shared core:
   params and MACs per loop (Q8 gap card rank 1, `2026-10-19_capacity_prior_art_gaps_v1.md`).

Deliverables unchanged: calculator + tests, `codesign/results/capacity-candidates-v1/`, `docs/research_notes/2026-10-19_capacity_candidates_pareto_v1.md`
(Part 1 MoE history, Part 2 calibration + R0 gate, Part 3 Pareto at <=1000 and <=667 ms with binding resource, 8-10 most interesting
points with a one-line why, SIM-EXTRAP / scenario flags). Do NOT pick final candidates.
