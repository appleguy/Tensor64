#!/usr/bin/env python3
"""Generate the 20 ChatGPT queue task files for the next Pacific day (t64-codesign, 2026-10-24).
One-off generator; the task files themselves are the deliverable (queue dir + provenance copy in the repo)."""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
REPO = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
N = "docs/research_notes/"

FOOT_COMMON = """
## Rules for this task
- Labels on every number: PHYS (physical N64 console), EMU (Ares), SIM-TICK (event simulator), ANALYTIC (arithmetic from stated constants), EXTERNAL (cited source with URL and access date), SYNTHETIC/TOY (made-up data), HYPOTHESIS. No latency from an LLM estimate: ms/token comes from a measurement or the simulator, never from you.
- No GPU, no cloud, no WRX ssh, no SC64 console access. KD stage 2 and the Nemotron smoke test are paused by the owner: design and CPU analysis only, do not launch them. The Sum simulator (older analytical stage-sum) is frozen: do not edit it. Do not read or copy anything under /Volumes/NVM/Tensor64-Private except a path this task names (read-only). Do not edit any file that is named in a frozen prediction or freeze packet.
- Cite repo evidence as path plus section or line; a claim you did not check against the file is marked UNVERIFIED.
- End with a RESULT section: what you built or found, evidence paths, what is still UNKNOWN, the decision recommendation, and a last line `STATUS: DONE` or `STATUS: CONTINUE`. Use at most 9 turns; stop earlier when done.
"""

FOOT_REPO = FOOT_COMMON + """- Repo-work: work only in your locked worktree; the canonical checkout is never touched. Commit small, logical units in the worktree; never push; keep generated outputs small. Run `python3 -m pytest` on the touched test directories before every commit and quote the pass counts in RESULT.
"""

TASKS = []


def T(slug, cls, decision, title, body, repo=False):
    TASKS.append((slug, cls, decision, title, body, repo))


# ---------------- distillation (10) ----------------
T("kd-loss-recipe", "writeup",
  "Which KD loss form, CE-to-KD schedule and arm set the next Tensor64 KD pre-registration uses for the 90M student; t64-codesign drafts it, t64-training freezes it once the owner lifts the KD pause.",
  "KD loss and schedule for the 90M student: what 2025-26 evidence adds beyond our v2 plan",
  f"""Read first (repo root {REPO}): {N}2026-10-22_kd_first_plan_v2.md, {N}2026-10-17_gap_A_distillation_schedules_v2.md, {N}2026-10-19_distillation_upstream_survey_v1.md, {N}2026-10-23_kd_teacher_conditioning_v1.md, experiments/teacher_transfer_v1/alm_loss.py and kd_cache_v1.py.

Do, in order:
1. Evidence table (EXTERNAL, URL and date each) on loss form (forward KL, reverse KL, JSD or skew divergences, top-k truncated KL), CE:KD mixing, temperature, on-policy versus off-policy targets and CE-then-KD curricula, for students up to about 200M parameters. Keep only results at that scale or label them extrapolation.
2. List each assumption in kd_first_plan_v2 and mark it SUPPORTED, CONTRADICTED or UNTESTED by that evidence.
3. Write kd_toy_losses.py as a draft in your task output directory (this class is read-only on the repo; t64-codesign will place it) (CPU, numpy or torch CPU, under 5 minutes): a synthetic teacher and student pair with tail-heavy teacher distributions that shows how top-k forward KL, full forward KL and reverse KL behave. Label all output SYNTHETIC.
4. Recommend ONE default recipe and at most three arms, each with the measurement that separates it, using the effect sizes experiments/teacher_transfer_v1/paired_kd_power.py says we can detect.
Done when: a report of at least 4,000 words with citations, the toy script runs, and the arm list is complete.""")

T("bpb-fair-scorer", "repo-work",
  "How 8K, 12K and 16K students are scored on identical byte spans so the vocabulary choice is not decided by scorer artifacts; t64-codesign reviews the diff, t64-training adopts the scorer.",
  "Tokenizer-fair scorer: shared-byte-span bits per byte across 8K, 12K and 16K students",
  f"""Facts: students with different tokenizers need bits per byte on identical byte spans. Open item from the harvested tokenizer thread: grapheme-aware and shared-byte reset scorers were drafted but never built, and the reset policy changes the scored distribution so it must be pre-declared, not chosen after seeing BPB.

Read first: experiments/teacher_transfer_v1/{{subset_exact_scorer.py,span_fixtures.py,marginalization_fixture.py}} and tests/, {N}2026-10-24_q16_trial_prereg_freeze_packet_v1.md, {N}2026-10-24_task_q16_scorer_8k_and_head_binding_v1.md, {N}2026-10-24_task_q16_scorer_adapter_v1.md.

Do, in order:
1. List the gaps in the existing scorers (grapheme splits, mid-word cuts, re-tokenised span drift) with a test that demonstrates each.
2. Implement a CPU scorer (extend experiments/teacher_transfer_v1 or the existing scorer module, whichever the code already uses) with: the reset policy as an explicit parameter, a grapheme-aware boundary option, byte-exact accounting (the sum of token NLL over a span equals the span's byte-attributed NLL), and an executable oracle on crafted public documents.
3. At least 25 tests, including property tests (random segmentations conserve total bytes; BPB is invariant under re-chunking when the model is a fixed byte-level oracle).
4. README with one-command usage; RESULT with a policy table and the measured byte coverage on the public fixtures only. Do NOT run on any Private corpus.
Done when: tests pass in your worktree and the policy table is in RESULT.""", repo=True)

T("target-construction", "writeup",
  "Which teacher-to-student target construction the 16K Qwen-derived student trial uses (first-piece projection, vocabulary-pruned teacher, chunk alignment or byte marginalisation); t64-codesign applies it to the draft, t64-training freezes it.",
  "Pruned teacher versus first-piece projection versus byte alignment for a teacher-derived 16K student",
  f"""Read first: {N}2026-10-23_tokenizer_design_packet_v1.md, {N}2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md, experiments/teacher_transfer_v1/{{teacher_p1_map.py,pruned_qwen_tokenizer.py,measure_pruned_qwen.py,alm_loss.py,marginalization_fixture.py,RESULT.md}}.

Do, in order:
1. Define each construction exactly: first-piece projection with renormalisation, vocabulary-pruned teacher (restrict the teacher to the student vocabulary subset and renormalise), ALM-style chunk alignment, byte-level marginalisation. For each, state which probability event the target represents.
2. For each: eligible-position fraction (use the measured repo numbers, cite them), bias direction, compute overhead, trainer implementation risk.
3. A CPU toy using the existing fixtures that measures distortion of each target against the exact marginal; label it TOY.
4. Recommend one construction and the cheapest experiment (CPU now, or at most one GPU-hour later) that separates the finalists.
Done when: a report of at least 3,500 words, the toy script as a draft in your task output directory, and the recommendation stated with its failure condition.""")

T("what-to-distill-on", "writeup",
  "Whether the next KD pre-registration adds a teacher-generated-text arm (sequence-level distillation) next to the logit cache, and how big a teacher-covered data slice to request GPU time for once the owner lifts the pause.",
  "What to distill on: logit cache versus teacher-generated text versus both, with a cost model",
  f"""Read first: {N}2026-10-23_teacher_route_cost_v1.md, {N}2026-10-23_teacher_cache_writer_v1.md, {N}2026-10-22_distillation_tokenizer_action_v1.md, {N}2026-10-22_kd_first_plan_v2.md, {N}2026-10-19_capacity_maximization_plan_v1.md.

Do, in order:
1. Cost model (ANALYTIC, every input labeled with its source file) for a soft-label logit cache (positions times bytes per position) versus teacher-generated text (tokens generated times measured teacher throughput) for the three candidate teachers in the v3 report, in GPU-hours per student token.
2. Evidence (EXTERNAL) on sequence-level or synthetic-data distillation versus logit distillation for students up to about 200M parameters, including collapse and diversity risks.
3. Data-mix design: what share of the student token budget is teacher-covered and from which sources; read the data lead's corpus notes (docs/research_notes/2026-10-18_data_lead_cursor.md) for what exists.
4. Recommend whether to add a teacher-generated-text arm, with the pre-registerable measure and the sample size the repo's paired-seed power tool supports.
Done when: a report of at least 4,000 words and a cost table with no unlabeled input.""")

T("post-kd-instruct", "writeup",
  "Which post-distillation instruction-tuning arms run first and what 'high quality' means in measured evals for a 90M model; t64-codesign amends the instruction-mix arm draft, t64-training schedules it.",
  "Instruction tuning a student of 100M parameters or less: data, template, loss masking and evals",
  f"""Read first: {N}2026-10-24_arm_prereg_draft_instruction_mix_v1.md (including its amendments), {N}2026-10-23_kd_replacement_prereg_draft_v1.md, docs/USER_REQUIREMENTS.md (the 1-2 tokens per second high-quality target), and the instruct pipeline notes under experiments/t64_quality.

Do, in order:
1. Evidence (EXTERNAL) for instruction tuning of language models up to about 200M parameters: data mixes, token counts, packing, loss masking, forgetting, and whether preference optimisation is viable at this size.
2. Design a minimal chat template that keeps the prompt token count low on the N64 (every prompt token costs a full forward pass at prefill; quote the repo's per-token cost note if one exists, otherwise mark UNKNOWN).
3. Propose at most three ordered instruct arms with sample sizes from the repo's paired-seed power tool.
4. Define the eval: six concrete eval sets with licence, CPU cost to run and what each can and cannot tell us about a 90M model.
Done when: report of at least 4,000 words; arm list and eval list complete.""")

T("grade-teacher-benchmark", "grading",
  "Whether the teacher benchmark v2 specification actually implements the v3 selection methodology before any GPU time is requested for it; t64-codesign fixes the spec, t64-training runs it.",
  "Blind grade: teacher benchmark v2 spec and eval design against the v3 methodology",
  f"""Read only: {N}2026-10-24_teacher_benchmark_v2_spec.md, {N}2026-10-24_teacher_eval_design_v2_refine.md, and the methodology and criteria sections of {N}2026-10-24_teacher_selection_v3_fresh_eval_report.md.

Do: list every requirement the v3 report states (base-only models, held-out target-domain text, KD-minus-CE gain per end-to-end GPU-hour, tokenizer compatibility, runtime feasibility on one 24 GB GPU, domain coverage, post-trained track kept separate, and any other you find). Grade each MET, PARTIAL or MISSING in the two spec documents with a line-quoted piece of evidence. Name the three highest-risk gaps. Do not propose a redesign and do not rewrite the spec.
Output: a markdown table and a JSON file with the same grades. One to three turns.""")

T("student-quality-predictor", "tensor64-sol",
  "Which student geometries (width, depth, FFN ratio, vocabulary size, dense or MoE) are pre-registered first, from a quality predictor fitted only to runs we measured; t64-codesign owns the brief, t64-training schedules the arms.",
  "Student quality predictor with held-out validation and frozen predictions for candidate geometries",
  f"""Brief (SOL10/11 style). Read-only data: {N}2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv and every measured training result you can find in docs/research_notes (search for verdict, fixedset and result notes, for example 2026-10-22_a2_3b_fixedset_verdict_v1.md and 2026-10-23_cdb3_10b_fixedset_review_v1.md). Private result files may be read only if a repo note names the path.

Do, in order:
1. A table of the measured runs you will use (config, tokens seen, vocabulary, result, source path). Never invent or round a result; if a number is missing say so.
2. Fit a small predictor of held-out loss against parameters, tokens and vocabulary size with explicit uncertainty. Hold out at least three runs and report the held-out error BEFORE predicting anything new.
3. Freeze predictions with intervals for at least six candidate geometries in a JSON in your task output directory (name it 2026-10-25_student_quality_predictor_frozen_v1.json); t64-codesign commits it unchanged on receipt, so its content hash is the freeze. The candidates must differ in more than one axis only where the data allows it; say where the predictor is extrapolating.
4. List the missing measurements that would most change the predictions.
Done when: script, JSON, held-out table and note exist in the task output directory.""")

T("token-budget-plan", "writeup",
  "How large a teacher-covered slice of the 50B-token target corpus to request GPU time for when the KD pause lifts, and how many epochs the student sees; t64-training sizes the request from it.",
  "Data-constrained token budget plan for a 90M to 200M distilled student",
  f"""Read first: {N}2026-10-19_capacity_maximization_plan_v1.md, {N}2026-10-22_kd_first_plan_v2.md, {N}2026-10-23_teacher_route_cost_v1.md, {N}2026-10-18_data_lead_cursor.md (for what the corpus holds), docs/USER_REQUIREMENTS.md.

Do, in order:
1. Evidence (EXTERNAL) on data-constrained scaling: repetition and epochs, token needs of 90M and 200M models under CE and under KD, quality saturation.
2. A planning table (ANALYTIC; every input sourced) for the number of student tokens, number of cached teacher positions and bytes, and GPU-hours for the three candidate teachers; show the sensitivity to the cache fraction (10 percent, 30 percent, 100 percent of the student tokens).
3. Recommend slice sizes and epoch counts with intervals, and name the one measurement that would most change them.
Done when: a report of at least 3,500 words and a table with no unsourced input.""")

T("review-cache-and-power-code", "deep-review",
  "Whether the soft-label cache audit and paired-seed power code that were accepted last night can be trusted for the next pre-registration; t64-codesign applies the confirmed fixes, t64-training relies on the modules.",
  "Independent review with failing tests: soft-label cache audit and paired-seed analysis code",
  f"""Read first: experiments/teacher_transfer_v1/{{soft_label_cache_audit.py,soft_label_cache_audit_RESULT.md,paired_kd_analysis.py,paired_kd_power.py,PAIRED_KD_ANALYSIS_README.md}} and tests/. You did not write this code; treat it as a stranger's.

Do, in order:
1. Write at least eight review hypotheses (numerical stability: log-sum-exp, fp16 clipping, zero retained mass; off-by-one in top-k and tail handling; paired-design assumptions; multiplicity; power under non-normal seed effects; unit mix-ups in storage-size arithmetic).
2. For each hypothesis write the failing pytest FIRST, run it, then either fix the code minimally (test passes) or refute the hypothesis (test documents the behaviour as correct).
3. A findings table: hypothesis, outcome (CONFIRMED, REFUTED, INCONCLUSIVE), severity, commit.
Done when: every hypothesis has a test, confirmed ones are fixed in your worktree with before and after pass counts quoted, and the table is in RESULT.""", repo=True)

T("embedding-head-init", "writeup",
  "Which embedding and output-head initialisation arms the 16K Qwen-derived student trial includes (random, teacher-projected, or rank-128 head with projected input); t64-codesign amends the trial draft.",
  "Initialising a teacher-derived 16K student's embeddings and head from the teacher",
  f"""Read first: experiments/teacher_transfer_v1/transfer_init.py, {N}2026-10-23_tokenizer_design_packet_v1.md, {N}2026-10-20_vocab_cost_n64_v1.md, {N}2026-10-24_q16_head16k_prereg_review_v1.md, {N}2026-10-24_q16_compact_trunk_manifest_v1.md.

Do, in order:
1. Evidence (EXTERNAL) on initialising student embeddings from a larger model (projection or PCA of teacher embeddings, WECHSEL and FOCUS-style methods) for from-scratch students of about 90M parameters. Report what transfers at this scale and what does not.
2. Measure from public repo artifacts, or specify the measurement if the data is Private: the share of student 16K tokens that have a one-to-one identical-string teacher token, and the dimension mismatch (student d=512 against the teacher's width) with the projection it forces.
3. Interaction with the rank-128 output head (parameters 2,162,688 at d=512 from the repo ledger): which init arms are even defined for it.
4. Propose at most two init arms and one CPU-only probe (for example initial CE of random versus projected embeddings on a frozen tiny trunk, labelled TOY) that separates them.
Done when: a report of at least 3,000 words, the probe script as a draft in your task output directory, and the arm list.""")

# ---------------- architecture (10) ----------------
T("mamba2-scan-cost", "writeup",
  "Whether the Mamba2 hybrid arm moves from gated to scheduled: the analytic RSP cost of the scan stage and the first probe ROMs to build; t64-codesign owns the arm, the owner decides the gate.",
  "Mamba2 decode on the N64 RSP: analytic cost model, state footprint and the cheapest probes",
  f"""Read first: {N}2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md, {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-24_rsp_residual_account_and_probe_design_v1.md, {N}2026-10-24_rsp_dma_stopwatch_physical_v1.md, codesign/event_sim/README.md. Find the production GEMV kernel with `rg --files -g 'rsp_gemv_pipeline_cached_wait.S'`. Measured constants to use (PHYS): fast PI 19.46 MB/s, RSP GEMV mix about 130 MMAC/s, 1060.8 clk per tile at stage scope; RSP has 4 KiB IMEM, 4 KiB DMEM and 8 lanes of 16 bits.

Do, in order:
1. Write the per-token decode recurrence of one Mamba2 (SSD) layer for candidate configurations at d=512 (state size, heads, d_state, conv width) and count multiply-adds, elementwise ops and bytes of state read and written in RDRAM per token.
2. Map each operation onto RSP vector instructions and the DMEM/IMEM limits; say whether the state fits in DMEM or must be tiled; estimate clk per token as ANALYTIC with every assumption listed.
3. Compare with attention decode cost and KV bytes at contexts 128, 256, 512, 1024 for the same d, and give the break-even context.
4. List the three smallest probe ROMs (kernel, input, expected measured quantity, falsifier) that would turn the ANALYTIC numbers into PHYS numbers, ordered by information gain.
Done when: report of at least 4,000 words; no clk number without its derivation.""")

T("tick-scan-stage", "repo-work",
  "Whether Tick can price a Mamba2 hybrid arm the moment probe measurements exist; t64-codesign reviews the diff and integrates, the Mamba2 arm draft cites it.",
  "Add an opt-in scan stage to the Tick event simulator (default off, existing results byte-identical)",
  f"""Context: Tick is codesign/event_sim (the event simulator); Sum (older analytical stage-sum) is frozen and must not be touched. The Mamba2 hybrid arm ({N}2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md) cannot be priced because Tick has no scan stage. The scan parameters are UNMEASURED today; this task builds the plumbing, not the numbers.

Read first: codesign/event_sim/README.md, engine.py, policy.py, arm_pricing_v1.py, calibration.py and their tests.

Do, in order:
1. Record the baseline: `python3 -m pytest codesign/event_sim -q` (expected about 256 passed, 2 skipped; quote what you see) and hash the golden or frozen outputs the suite compares so you can prove they are unchanged.
2. Add an opt-in scan stage: parameters (clk per element, state bytes, DMA bytes in and out, RSP or CPU placement) read from a JSON that names each value MEASURED or UNMEASURED; with UNMEASURED values the result must carry an `unmeasured_inputs` list and refuse to claim a prediction.
3. At least 15 tests: default-off leaves every existing result byte-identical, unit tests of the stage timing, and the refusal behaviour. Add a README section and an example priced arm with placeholder values clearly marked UNMEASURED.
Done when: the full event_sim suite passes with the same counts plus your tests, and the frozen-output hashes are unchanged. Never edit freeze_*.py or anything under codesign/event_sim/frozen.""", repo=True)

T("looped-depth", "writeup",
  "Whether a looped or weight-shared block arm joins the architecture list, given the 64-512 MB cartridge capacity priority and that dense streaming is PI-bound; t64-codesign drafts the arm, the owner decides.",
  "Looped and weight-shared depth for a bandwidth-bound machine: evidence and N64 cost model",
  f"""Read first: {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md (to see how an arm is specified), docs/CURRENT_PROGRAM_STATUS.md, docs/USER_REQUIREMENTS.md (the owner wants cartridge capacity of 64-512 MB used).

Do, in order:
1. Evidence (EXTERNAL) on looped or recurrent-depth and weight-shared transformers at or below 300M parameters: quality per parameter and per FLOP, whether distillation works with them.
2. N64 cost (ANALYTIC from repo constants, cited): a resident block run L times avoids PI streaming for L-1 passes but adds compute. Find the break-even where a looped design beats a streamed deep design in ms/token at equal FLOPs, at equal parameters and at equal cartridge bytes.
3. Address the tension with the owner's capacity goal: loops waste cartridge capacity, so evaluate the hybrid of a few resident looped blocks plus a large streamed memory (Engram or MoE experts).
4. Give two concrete arm specs and the cheapest experiment that settles quality at small scale (CPU or at most one GPU-hour later).
Done when: a report of at least 4,000 words with the break-even table.""")

T("bit-width-capacity", "writeup",
  "Which weight bit width the cartridge-resident model uses (INT4, INT3, ternary or mixed) and the pre-registration draft for one bit-width arm; t64-codesign owns it, the owner's capacity-maximization priority is the driver.",
  "Cartridge capacity versus bit width: QAT evidence, N64 decode cost and a pre-registration draft",
  f"""Read first: {N}2026-10-19_capacity_maximization_plan_v1.md, {N}2026-10-13_moe32_QAT_INT4_physical_next_gates.md, {N}2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv, docs/USER_REQUIREMENTS.md, and the INT4 unpack path in the production GEMV kernel (`rg --files -g 'rsp_gemv_pipeline_cached_wait.S'`).

Do, in order:
1. Evidence (EXTERNAL) on quantisation-aware training at 2, 3 and 4 bits for models of 50-300M parameters: ternary (BitNet-style), INT3, mixed precision per layer, per-channel scales, and KD combined with QAT.
2. N64 decode cost: the INT4 unpack cost is measured in the repo (cite the note and the clk per tile); estimate the INT3 and ternary unpack cost as ANALYTIC from that path and say which RSP constraint binds.
3. Capacity table: parameters that fit in 64, 256 and 512 MB at each bit width, and the PI time to stream all of them once at 19.46 MB/s (this shows which architectures can use the capacity without streaming it all each token: MoE and Engram).
4. A pre-registration draft (in the style of the other arm drafts) for one bit-width arm that can run on CPU or at most one GPU later.
Done when: report of at least 4,000 words; table and draft complete.""")

T("architecture-family-cards", "tensor64-sol",
  "Which two prospective N64-native architectures get probe ROMs and simulator pricing first; t64-codesign owns the brief, the hardware lane builds the probes.",
  "Three prospective architecture family cards with frozen analytic predictions and a probe ladder",
  f"""Brief (SOL10/11 style). The architectures have no checkpoints; the point is to decide which ones deserve probe ROMs. Candidates: (i) a dense streamed INT4 trunk with Engram memory on the SD card; (ii) a mixture of experts with a lookahead router; (iii) a hybrid of state-space layers, sparse attention and Engram.

Read first: docs/CURRENT_PROGRAM_STATUS.md, docs/USER_REQUIREMENTS.md, {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-14_moe_lookahead_routing_v1.md, {N}2026-10-16_microsd_engram_architecture_v1.md, {N}2026-10-22_a2_cdb3moe_physical_results_v1.md.

Do, in order:
1. For each candidate a card: parameter budget by component, cartridge layout, per-token PI bytes, RSP multiply-accumulates, DMA operation counts, state bytes, and the bound classification (PI-bound, RSP-bound or CPU-bound) using the repo's measured constants (cite each: fast PI 19.46 MB/s PHYS, RSP GEMV mix about 130 MMAC/s PHYS).
2. An ANALYTIC ms/token with interval per card and an empty `sim_tick` field to be filled by the simulator later. Freeze the numbers in a JSON in your task output directory (2026-10-25_architecture_family_cards_frozen_v1.json; t64-codesign commits it unchanged on receipt, so its hash is the freeze), with the assumptions that would invalidate them.
3. A probe ladder per card: smallest ROM, measured quantity, falsifier, order by information gain.
4. Recommend which two cards proceed and why.
Done when: three cards, the frozen JSON and the ladder exist in the task output directory.""")

T("geometry-compute-bound", "writeup",
  "Which layer geometry (width, heads, grouped-query ratio, FFN ratio, depth) the next dense probe uses now that fast PI shifts the bound toward the RSP; t64-codesign picks the probe, t64-training prepares the matching student.",
  "Model geometry when compute binds: ranked candidates and the three measurements that matter",
  f"""Read first: {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv, {N}2026-10-24_a2_fastpi_heldout_n3_result_v1.md, {N}2026-10-24_rsp_residual_account_and_probe_design_v1.md.

Do, in order:
1. Explain which quantities move when PI stops being the only bound (the repo says a dense 10-pack token goes to about 85 percent PI use and RSP compute binds next): per-token time as a function of d_model, heads, GQA ratio, FFN ratio and depth, split into PHYS-measured terms and extrapolated terms.
2. Rank the top ten geometries for a fixed cartridge capacity and fixed active compute, with a quality prior from external small-model evidence on width versus depth (EXTERNAL, cited).
3. Name the three probe measurements that most reduce the uncertainty in the ranking.
Done when: a report of at least 3,500 words with the ranked table and the probe list.""")

T("engram-row-codec", "repo-work",
  "Whether any Engram-on physical claim is unblocked: one canonical row codec and a trained-checkpoint to SD-bank exporter; t64-codesign reviews the diff and integrates, the hardware lane uses it.",
  "Engram row formats: verify the three-format claim, write one canonical codec and the missing exporter skeleton",
  f"""Context: an earlier thread claimed three incompatible Engram row formats (INT8 66 bytes in export_engram_v2.py; INT4 low-nibble-first two's complement in engram_reference.c; INT4 high-nibble-first offset-binary in x5r_decode_row), that the same quantised values pack to different bytes, that K/V quantisation order differs between the generic exporter and the SOL11 bank, and that no trained-checkpoint to SD-bank exporter exists. These were reproduced by hand but the sources were NOT re-read. Treat all of it as UNVERIFIED.

Read first: experiments/t64_quality/{{engram_v2.py,export_engram_v2.py,test_engram_v2.py,test_export_engram_v2.py}}, benchmarks/n64/{{engram_reference.c,test_engram_reference.c}}, benchmarks/n64/heldout_x5_v6/{{x5v6_engram_real.h,test_x5v6_engram_real.c}}, {N}2026-10-16_microsd_engram_architecture_v1.md, {N}2026-10-14_engram_v2_diagnosis_and_design_v1.md.

Do, in order:
1. Re-read the sources and write down, with file and line, which claims hold.
2. Write one canonical row codec spec (docs/research_notes/2026-10-25_engram_row_codec_spec_v1.md), a Python reference codec, and shared test vectors consumed by both the Python tests and the existing C host tests.
3. Conversion functions between the formats that really exist, with round-trip property tests.
4. If the exporter gap is real, an exporter skeleton that writes the SOL11 bank format from an engram_v2 state dict, tested on a tiny random-initialised fixture (no real checkpoint; never read Private).
Done when: all Python and C host tests pass in your worktree (quote counts), and RESULT lists which of the earlier claims were confirmed, refuted or UNVERIFIED.""", repo=True)

T("engram-cold-start", "repo-work",
  "Whether the zero-initialised value projection in Engram v2 delays table learning and which init the next Engram training run uses; t64-codesign reviews the diff, t64-training adopts the init if the toy supports it.",
  "Engram v2 cold start: gradient dynamics of the zero-initialised value projection on a tiny CPU model",
  f"""Context: engram_v2.py initialises the value projection to zero (nn.init.zeros_ near line 150), so the first-step gradients for the table and the key projection are zero by construction. The claim that table gradients become non-zero after the first updates, and how long the delay lasts, was accepted from code reading but never run.

Read first: experiments/t64_quality/{{engram_v2.py,test_engram_v2.py}}, {N}2026-10-14_engram_v2_diagnosis_and_design_v1.md.

Do, in order:
1. A CPU-only script (under 10 minutes on a Mac): train a model of about 2M parameters with an Engram v2 module on a small synthetic or public-domain text; log per-step gradient norms of the table, key projection and value projection.
2. Compare zero init, small-random init and zero init with a warm-up of the table learning rate, at least three seeds each; report the dynamics and final held-out loss with intervals. Label everything TOY: this is not evidence at 90M scale.
3. Tests for the instrumentation (norm logging is correct, seeds reproduce). Recommend an init and say what would be needed to confirm it at real scale.
Done when: script and tests pass in your worktree, results table in RESULT.""", repo=True)

T("review-capacity-arithmetic", "deep-review",
  "Whether the fast-PI capacity and headroom numbers can be used for architecture choices; t64-codesign corrects the notes and scripts with every confirmed finding.",
  "Independent recomputation with failing tests: capacity plan v2 and fast-PI headroom notes",
  f"""Read first: {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv, codesign/event_sim/{{capacity.py,engram_capacity.py}} and their tests.

Do, in order:
1. Recompute every numeric claim in the two notes from the constants they cite, with an independent script (not the repo's code path).
2. Hunt specifically for: MB versus MiB mix-ups (19.46 MB/s against MiB figures), double counts, wrong bound classification (PI versus RSP), cases with and without the SD Engram hold, and hidden extrapolation beyond the measured range.
3. For every discrepancy write the failing pytest first, then fix the script or correct the note; for every claim that checks out, record it as CONFIRMED with the recomputation.
4. A verdict table per claim.
Done when: each claim has a verdict, failing tests were seen failing before fixes, and counts before and after are quoted.""", repo=True)

T("moe-vs-dense-fast-pi", "writeup",
  "Whether the MoE arm continues now that fast PI changed the streaming economics, and the quality gain that would justify it; t64-codesign amends the MoE arm, the owner decides.",
  "MoE versus dense under fast PI: what the console already tells us and the threshold for keeping MoE",
  f"""Read first: {N}2026-10-22_a2_cdb3moe_physical_results_v1.md, {N}2026-10-24_a2_fastpi_heldout_n3_result_v1.md, {N}2026-10-14_moe_lookahead_routing_v1.md, {N}2026-10-13_moe32_QAT_INT4_physical_next_gates.md, {N}2026-10-22_a2_3b_fixedset_verdict_v1.md, {N}2026-10-23_cdb3_10b_fixedset_review_v1.md.

Do, in order:
1. A table of what is PHYS, what is SIM-TICK and what is only predicted for the MoE arm on the console; quote the numbers with their files. Include the known fast-ROM bias of about 3 ms per token.
2. Evidence (EXTERNAL) on small MoE versus dense quality at equal active parameters and at equal total bytes, and on distilling into MoE students.
3. Decision matrix at fast PI (19.46 MB/s): expert streaming cost per token, the router accuracy or lookahead hit rate that is required, and the quality gain (in held-out loss or named eval points) that would justify keeping an MoE arm; state the threshold as a number with its derivation.
4. List what the existing physical runs cannot answer and the cheapest experiment for each.
Done when: report of at least 3,500 words with the decision matrix.""")


def render(i, slug, cls, decision, title, body, repo):
    hdr = [f"class: {cls}", f"decision: {decision}"]
    if repo:
        hdr.append(f"repo: {REPO}")
    hdr.append("power: High")
    foot = FOOT_REPO if repo else FOOT_COMMON
    return "\n".join(hdr) + f"\n\n# {title}\n\nOwner priority (relayed 2026-10-24 late evening): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.\n\n{body}\n{foot}"


assert len(TASKS) == 20, len(TASKS)
OUT.mkdir(parents=True, exist_ok=True)
for i, t in enumerate(TASKS, 1):
    p = OUT / f"1025-t64-{i:02d}-{t[0]}.md"
    p.write_text(render(i, *t))
    print(p.name, t[1], len(p.read_text().split()))
