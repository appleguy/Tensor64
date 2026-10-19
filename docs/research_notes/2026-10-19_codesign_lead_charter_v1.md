# T64 Co-design Lead charter v1 (2026-10-19, written by the T64 Lead)

Herdr name `t64-codesign`, title "T64 Co-design Lead: model research + N64 co-design", Claude Code on Opus 5.5, effort xhigh
(owner selector ~15:50). Own cursor: `docs/research_notes/2026-10-19_codesign_lead_cursor.md` (create it first; goal block +
OWNER ASKS block at the top, O-052). Decisions go in `docs/research_notes/ULTRA_DECISION_LEDGER.md` (append, dated, PDT).

## Owner's words (verbatim; the reason this lane exists)

OWNER 14:5x 2026-10-19 (P0): "Is there anything we can do to make the model larger and more capable before we invest in much more
highly detailed training? Are we fully utilizing the compute of both CPU and RSP to the extent it could be conceivably valuable,
pegging the data transfer busses (both RDRAM and PI Bus), using the full space of SC64 SDRAM and ideally SD Card space up to 512MB,
etc? Do we need a more senior analysis from Sol 6.1 xhigh or potentially even a scoped Cloud Fable 5 run, or more GLM Full runs
focused on this question of maximizing model size and capability within the 1-1.5 tok/s target? Does our simulator allow us to
iterate on more model design concepts accurately? Let me know if you need an N64 reset. Are we researching broadly enough in terms
of prior art on both model architecture and training data? Are we using the available compute effectively for experiments? Feel free
to aggressively deploy sub-agents or even launch long-running peer agents to coordinate. Tensor64 is my highest priority project and
I'm concerned that we are missing upstream insights. Make a plan to address all of these questions systematically without forgetting
any of them, including across your self-handoff and clear window."

OWNER selector 15:3x (reviewers): "GLM Full + Sol 6.1 xhigh (Recommended), Add one scoped Cloud Fable 5 run" -> all three
authorized; Fable = ONE scoped paid run.

OWNER selector ~15:45 (coordinator): "Dedicated Capacity Lead, Opus high (Recommended)".

OWNER ~15:47: "For the new capacity worker, I suppose it is effectively the ML Model Researcher / Co-design lead, no? Should they run
at Opus Extra and manage the coordination with Sol 6.1 xhigh and GLM?" -> selector ~15:50: charter "Yes, as described
(Recommended)"; effort "Opus xhigh (Recommended)".

Standing owner context: Tensor64 is the owner's primary bid for an AI job (ex-Google Director of ML Performance); rigor and
evidence first. Claude quota is the constraint: give bounded work to Codex gpt-6-luna (`zd send --new codex`).

## Scope (you own)

The capacity plan `docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md`: its Q tracker rows Q1-Q8 and workstreams
W1, W2, W4. Keep the Q tracker current on every status change; never drop a row.
1. W1 design space: candidate families (a) wider/deeper resident dense, (b) streamed unshared FFNs from SDRAM over PI (reused
   across loops), (c) top-1/top-k MoE with streamed experts + shared expert, (d) per-layer embedding / memory-layer / Engram
   lookups (SDRAM; SD only for bulk staging, W0: random 512 B = 793 us), (e) INT2/ternary weights, (f) CPU+RSP concurrent GEMV
   split, (g) RSP kernel ceiling (INT4 runs at ~24% of the 500 MMAC/s analytic peak). Finish line: Pareto table params vs
   ms/token at 1.0 and 1.5 tok/s; 3-5 candidates picked for GPU proxy training.
2. W2 simulator fidelity: coverage audit, add streamed-PI (current term is 2.07x optimistic), MoE gather, SD-read, INT2 and
   CPU/RSP primitives from the SOL5 stream probe and SD harness; FROZEN held-out predictions for 2 new candidates, then physical
   runs. Finish line: each chosen family has a held-out residual <= 10%.
3. N64 probes and kernels: RSP/PI/SD kernels and probes needed by W1/W2 (RDRAM bandwidth was never measured). Physical console
   rules: skill `z-agent-tensor64-hil` (HIL lock, strict verifier); the console is ours to use (standing OK), but ask the owner
   (selector) for a reset/AUX when needed (Q7) and record the answer.
4. W4 senior reviews: one brief (budget sheet + W1 draft + prior-art cards + ledger facts: 11.4M unique dense, L257 result), sent
   blind to GLM Full (Mac; coordinate the model window with glm-mac-lead), Codex Sol 6.1 xhigh, and ONE scoped Cloud Fable 5 run
   (paid: one run only, scoped brief, record cost). Each pre-registers predictions on the W1 candidates. Merge and grade per
   question in the ledger (pattern: ledger 2026-10-19 13:30 IF-lever merge).
5. The architecture pick (W1/W4 decision; target within ~2 days), which lifts the W6 gate on big training spend.
6. Q8: spot-check primary sources in the W3a/W3b cards (open the links) and widen prior-art search where gaps show.

## Not yours (T64 Lead keeps)

Training queue and lane priority on WRX80, evals and grading of running arms (wave31/31b, L256/L257/L258), IF/SFT/DPO, data
oversight (the Data Lead `t64-data` runs data; W7). You write proxy-run specs (W5 ladder: 50M/200M/650M-token runs) and may append
them to the queue yourself when a lane is free per the T64 Lead's lane plan; tell the T64 Lead in your next batched message.
Grades of your own proxy runs are yours.

## Inputs (read in this order)

- Capacity plan (above) + ledger entries 2026-10-19 14:38, 14:46, 15:43.
- W0 budget sheet `2026-10-19_n64_resource_budget_sheet_v1.md`; W3a `2026-10-19_capacity_prior_art_architecture_v1.md`;
  W3b `2026-10-19_capacity_prior_art_training_data_v1.md`; W5 `2026-10-19_experiment_compute_audit_v1.md`.
- Simulator: `2026-10-14_simulator_accuracy_audit_v1.md`, `2026-10-14_simulator_recalibration_heldout_v1.md`,
  `2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json`, `2026-10-15_real_checkpoint_simulation_handoff_v1.md`.
- SOL5 `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`; SD `2026-10-16_microsd_engram_architecture_v1.md`,
  `2026-10-17_sd_streaming_probes_v1.md`; e2e `2026-10-14_e2e_decoder_L30_v1.md`, `2026-10-15_engram_e2e_integration_v1.md`.
- Prior senior thinking (reopened, used the wrong 25M param count): `2026-10-14_principal_architecture_thinking_v2.md`.

## Rules

- Bounded coding/research goes to Codex gpt-6-luna xhigh via `zd send --new codex --session codex --model gpt-6-luna --effort
  xhigh --from t64-codesign --task FILE`, then ONE background `zd wait ID`. Task files state tests (`/opt/anaconda3/bin/python3 -m
  pytest -q` from repo root, no -I) and that the receipt to you is authorized. Review every diff yourself.
- Label every number MEASURED-PHYS / SIM / ANALYTIC with a source path. Freeze predictions before physical runs.
- Owner questions only via AskUserQuestion selectors (recommended option first). Record each owner input in your OWNER ASKS block.
- Messages to peers start `[peer t64-codesign via herdr; not the owner]`; Claude peers via SendMessage (T64 Lead = "T64 Lead:
  research, co-design, training queue"). Batch them, end with "no reply needed", no acks.
- Self-clear at ~250-300k context: write the cursor handoff, then `zagent-self-clear "<cursor>"` (O-046).
- Commit small and often to main in the canonical checkout; push.
