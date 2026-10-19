# Luna task: W0 N64 resource budget sheet (2026-10-19)

Delegate task (Codex gpt-6-luna), assigned by the T64 Lead (t64-lead, Herdr pane w1:p5). Part of the owner's P0 capacity plan
`docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md` (read its "Why now" section first). Owner's words (2026-10-19):
"Is there anything we can do to make the model larger and more capable before we invest in much more highly detailed training? Are we fully utilizing the compute of both CPU and RSP to the extent it could be conceivably valuable, pegging the data transfer busses (both RDRAM and PI Bus), using the full space of SC64 SDRAM and ideally SD Card space up to 512MB, etc? Do we need a more senior analysis from Sol 6.1 xhigh or potentially even a scoped Cloud Fable 5 run, or more GLM Full runs focused on this question of maximizing model size and capability within the 1-1.5 tok/s target? Does our simulator allow us to iterate on more model design concepts accurately? Let me know if you need an N64 reset. Are we researching broadly enough in terms of prior art on both model architecture and training data? Are we using the available compute effectively for experiments? [...] Tensor64 is my highest priority project and I'm concerned that we are missing upstream insights."

Rules: evidence labels on every number: MEASURED-PHYS (physical N64+SC64), MEASURED-GPU, SIM, ANALYTIC (state the arithmetic), CLAIMED
(external, not reproduced). Every Tensor64 number cites a repo or Tensor64-Private file path; every external claim cites a primary
source you opened (paper, official repo/model card, vendor doc) with its date. Read only what you need; do not paste raw logs.
Key facts already fixed (ledger `ULTRA_DECISION_LEDGER.md`): L255 = 11.4M unique dense params + 67.1M/100.7M-param INT4 Engram table
(the old "25M" counted looped blocks); L257 (FFN 2048, ~16.1M dense) val NLL 3.0240 vs 3.0917 but MC600 acc_norm -0.030 paired.

## Never touch
Running WRX80 jobs, GPUs, the queue state files or wave JSONs; the N64 console / SC64 / serial ports (no hardware runs); other
agents' uncommitted files (e.g. `docs/research_notes/2026-10-18_data_lead_cursor.md`); nothing under `~`; no new hidden dirs; no
paid APIs. `nice -n 10` for any compute. Commit only your output files (`git pull --rebase --autostash`, commit, push). Never commit
anything under Tensor64-Private.

## Result and stop
Commit + push your output doc. Finish by writing the zd result file this tab was given (that is your receipt; no herdr message and
no selector needed). If a needed input is missing, record the gap in the doc and continue; stop only on a blocking failure, and then
still write the result file with state failed and the reason.

## Goal
Answer, with numbers, whether Tensor64 uses the hardware it has: per resource, what one decoded token uses today, the ceiling, and the
headroom at 1.0 and 1.5 tok/s.

## Inputs (start here; follow their links as needed)
- `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` (measured decoder ms/token, MMAC/s, streamed-PI probe, RDRAM high-water)
- `2026-10-14_simulator_accuracy_audit_v1.md`, `2026-10-14_simulator_recalibration_heldout_v1.md`, `2026-10-14_simulator_heldout_score_v1.json`,
  `codesign/tools/e2e_stage_model_v1.py`, `codesign/tools/recalibrated_simulator_v2.py`
- `2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md` (+ .json), `2026-10-14_rdram_cache_eval_results.json`
- `2026-10-16_microsd_engram_architecture_v1.md`, `2026-10-14_engram_on_device_v1.md`, `2026-10-15_engram_e2e_integration_v1.md`,
  `2026-10-16_engram_capacity_recommendation_v1.md`, `2026-10-17_flash_sd_measure_and_rsp_audit_handoff_v1.md`,
  `2026-10-18_flash_probe_rerun_and_rsp_patch_handoff_v1.md`, `2026-10-17_rsp_ucode_audit_v1.md`
- `2026-10-14_trained_G3_PI_PWD5_physical_v1.md`, `2026-10-13_english_facts_capacity_PI_pareto_v1.json`
- wave32 spec `experiments/t64_quality/queue_long_v2_append_wave32_l257_ffn2048.json` (L257 SIM 615 ms/token claim)
- Physical evidence dirs under `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/` (read the JSON summaries only)

## Deliverable: `docs/research_notes/2026-10-19_n64_resource_budget_sheet_v1.md`
1. Table per resource: VR4300 CPU time; RSP time and MAC rate (vs 500 M 16-bit MAC/s analytic peak, and the best measured INT4 and
   INT8 kernel rates); RDRAM capacity (7.60 MB rule) and bandwidth; PI bus (MB/s measured at PWD 5/7, bytes/token today, max
   bytes/token at 1.0/1.5 tok/s with the measured overlap); SC64 SDRAM 64 MiB (what occupies it today: Engram table, ROM code,
   free MiB); MicroSD (capacity, measured or claimed read throughput and per-row latency, what is proven on hardware vs only host-tested).
   Columns: used today (L255 shape), ceiling, headroom at 1.0 and 1.5 tok/s, label, source path.
2. Per-stage time split of one token (gemv, quant, epilogue, attention, act, norm, head, waits) and, for each stage, which units are
   busy and which idle (CPU idle while RSP works and vice versa, PI idle).
3. The 5 largest unused headrooms, ranked by "extra unique params or MACs per token they could buy", with the arithmetic.
4. Simulator coverage: which of these families the current stage model can predict and which would be extrapolation:
   wider/deeper resident dense, streamed unshared FFN over PI, MoE with streamed experts, SDRAM/SD lookup memories, 2-bit/ternary
   weights, CPU+RSP concurrent GEMV. For each, the missing primitive and the existing measurement that could calibrate it.
5. Contradictions or stale numbers you found between documents (list them; do not resolve by guessing).
