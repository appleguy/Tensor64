#!/usr/bin/env python3
"""Generate the 20 ChatGPT queue task files for 2026-10-26 (t64-codesign, written 2026-10-24 late evening).
Ten on distillation, ten on model architecture; none repeats queue B (chatgpt_tasks_20261024b) or queue C (chatgpt_tasks_20261025).
Usage: make_tasks.py OUTDIR. The task files themselves are the deliverable (queue dir + provenance copy in the repo)."""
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
T("hidden-state-distillation", "writeup",
  "Whether the 90M student's KD recipe adds intermediate-layer (hidden-state or attention-relation) losses on top of logit KD, and with which projector, or stays logit-only; t64-codesign folds the answer into the next KD pre-registration draft.",
  "Hidden-state and relation distillation for a 90M student with a much wider teacher: does it beat logit-only KD?",
  f"""Facts: the planned teachers (Qwen-family MoE, Nemotron, Gemma) are 20 to 400 times wider than the 90M student; the cached targets are top-k logits only (no hidden states), so any intermediate loss needs a second, much more expensive cache or an online teacher pass.

Read first (repo root {REPO}): {N}2026-10-22_kd_first_plan_v2.md, {N}2026-10-23_kd_teacher_conditioning_v1.md, {N}2026-10-23_teacher_cache_writer_v1.md, experiments/teacher_transfer_v1/{{alm_loss.py,kd_cache_v1.py,transfer_init.py}}.

Do, in order:
1. Evidence table (EXTERNAL, URL and date each, 2024-2026 preferred) on hidden-state matching, attention-map or relation distillation, projector design for width mismatch, and results at or below 150M student size.
2. Price it (ANALYTIC): extra cache bytes per token for the cheapest useful intermediate target versus the logit cache we already plan, and extra student-side compute per step.
3. Decide: logit-only, or add ONE intermediate loss. Name the arm, the layer-mapping rule, the projector, the loss weight schedule, and the measurement that separates it from logit-only given the effect sizes in experiments/teacher_transfer_v1/paired_kd_power.py.
Done when: a report of at least 3,000 words with citations and a one-paragraph recommendation that a pre-registration could copy.""")

T("multi-teacher-ensemble", "writeup",
  "Whether the Tensor64 student should be distilled from one teacher or from a small ensemble (domain-routed or logit-mixed), given a fixed total teacher-GPU-hour budget; t64-codesign feeds the answer into teacher selection v3 Stage B.",
  "One teacher or several: ensemble, routed and sequential teachers under a fixed cache budget",
  f"""Facts: the owner has said any model may be a teacher and asked for quality-versus-total-GPU-hour tradeoffs, not a fixed top-k cutoff. Cached logits are teacher-tokenizer specific; a second teacher with a different tokenizer needs its own projection map and cache.

Read first: {N}2026-10-24_teacher_selection_v3_fresh_eval_report.md, {N}2026-10-24_aggregated_rankings_luna_v1.md, {N}2026-10-23_teacher_route_cost_v1.md, {N}2026-10-23_teacher_cache_writer_v1.md, experiments/teacher_transfer_v1/{{teacher_p1_map.py,tokenizer_compat_v3.py,bakeoff_compare.py}}.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on multi-teacher KD: averaged logits, per-domain routing, sequential curricula (large then small), and agreement-filtered targets, with sizes and gains reported.
2. Cost model (ANALYTIC, stated constants): GPU-hours and cache bytes for 1, 2 and 3 teachers over the planned token budget, including the second tokenizer's projection loss.
3. A decision rule: the marginal quality a second teacher must add (in bits per byte, with the paired-seed noise floor from paired_kd_power.py) to beat spending the same GPU-hours on more tokens from the first.
4. Recommend one configuration for the first trial and one stopping rule.
Done when: report of at least 3,000 words, the cost table, and the decision rule as a formula with numbers.""")

T("qat-with-kd", "writeup",
  "How INT4 quantisation-aware training combines with KD for the cartridge-resident student (when fake-quant switches on, what is learned, which scale form), so the first KD trial does not need a second training run for quantisation; t64-codesign drafts the arm.",
  "Quantisation-aware training together with distillation for INT4 cartridge weights",
  f"""Facts: the shipped model streams INT4 packed weights from the cartridge; earlier audits tested QAT weight error and a QAT head in isolation. Whether QAT should start from step 0, from a late fraction, or after KD is not decided.

Read first: experiments/t64_quality/{{audit_G11_qat_weight_error_v1.py,audit_qat_head_causal_v1.py}}, {N}2026-10-22_kd_first_plan_v2.md, {N}2026-10-24_arm_prereg_draft_instruction_mix_v1.md, docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on QAT versus post-training quantisation at 4 bits for sub-200M models, QAT plus KD, learned versus fixed scales, group size effects, and straight-through estimator variants.
2. Read the two audit scripts and state exactly what they did and did not show (UNVERIFIED if not checked).
3. Propose the QAT schedule for the first KD trial (start step as a fraction of training, scale learning, group size, whether the teacher sees quantised inputs) and the cheapest CPU toy that would catch a bad choice before any GPU time.
4. List what the physical RSP INT4 path forces (group size, scale format), citing the repo.
Done when: report of at least 3,000 words and a one-page arm specification.""")

T("soft-label-cache-codec", "repo-work",
  "Which on-disk codec the teacher soft-label cache uses (top-k, dtype, tail mass, index width) to fit the planned token budget in the disk caps; t64-codesign reviews the diff and t64-training adopts the codec in the cache writer.",
  "Soft-label cache codec: bytes per token versus distillation fidelity",
  f"""Facts: the teacher cache stores a sparse distribution per token position over a 16K-class student vocabulary mapped from a 150K-class teacher vocabulary. The existing writer and audit are in experiments/teacher_transfer_v1; disk caps are about 1 TB per host. A smaller codec means more tokens fit.

Read first: experiments/teacher_transfer_v1/{{kd_cache_v1.py,soft_label_mass.py,soft_label_cache_audit.py,soft_label_cache_audit_RESULT.md,teacher_cache_packet.py}}, {N}2026-10-23_teacher_cache_writer_v1.md.

Do, in order:
1. State the current record layout and its bytes per position (read the code).
2. Implement a codec module (new file next to kd_cache_v1.py) with the knobs: top-k, probability dtype (fp16, 8-bit log-scale, 4-bit), index width, tail-mass handling (one residual bucket or none), temperature stored or applied at write. Lossless round trip for the integer parts, a bounded error for the quantised parts, both tested.
3. A fidelity harness on SYNTHETIC logits from a heavy-tailed generator and on any public fixture already in the repo (no Private reads): KL and top-1 agreement versus bytes per position for at least eight settings.
4. A table of cache size at 1B, 5B and 20B tokens per setting and a recommendation with its cost.
Done when: at least 20 tests pass in your worktree (quote counts) and RESULT holds the table.""", repo=True)

T("domain-mixture-weights", "writeup",
  "How the domain mixture of the 50B-token student set is chosen and which CPU-cheap proxy experiments set the weights before GPU time is spent; t64-data owns the corpora, t64-codesign hands over the method and the first mixture to test.",
  "Choosing domain mixture weights for a 90M student: proxy-run methods and a first mixture",
  f"""Facts: the data lead is fetching, screening and deduplicating corpora toward a 50B-token set; the student is tiny, so mixture effects are large and proxy runs are cheap compared with the main run. The N64 target favours short factual and instruction-like text over long web prose, but that preference is HYPOTHESIS.

Read first: {N}2026-10-22_distillation_tokenizer_action_v1.md, {N}2026-10-24_arm_prereg_draft_instruction_mix_v1.md, {N}2026-10-24_retro_peer_sources_decision_v1.md, {N}2026-10-24_repo_artifact_inventory_v1.md, experiments/t64_quality/build_document_disjoint_corpus_v2.py.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on mixture optimisation: DoReMi-style group DRO, RegMix-style regression from small proxy runs, data-mixing laws, and online mixing; note which methods survived replication.
2. Choose ONE method that fits a 90M proxy on one GPU in hours and state its inputs, its outputs and its failure mode.
3. Propose the first mixture over the corpora listed in the repo inventory (shares as numbers, with the reason for each), and the evaluation set that scores it.
4. State how teacher-covered tokens (KD) and CE-only tokens should be mixed differently.
Done when: report of at least 3,000 words, the mixture table and the proxy-run plan.""")

T("eval-signal-at-90m", "writeup",
  "Which evaluations and how many items give a usable signal for 90M-class students (and when a difference is below the noise floor), so the common evaluation set for architecture and KD comparisons is chosen by measurement, not habit; t64-training adopts the set.",
  "Evaluations that carry signal at 90M parameters: noise floors, item counts and metric choice",
  f"""Facts: public multiple-choice benchmarks are near chance for most 90M models; bits per byte on held-out text is stable but does not show factual or instruction ability; the repo has factual-likelihood items and an English-facts audit chain.

Read first: experiments/t64_quality/{{build_factual_likelihood_items_v1.py,audit_english_facts_v1.py,build_ifeval_paraphrase_v1.py,bpb_perdoc_diag_v1.py}}, experiments/teacher_transfer_v1/paired_kd_power.py, {N}2026-10-24_q16_trial_prereg_freeze_packet_v1.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on benchmarks that discriminate at 50M to 200M parameters (cloze and likelihood forms, BLiMP-style, small-model suites such as those used by BabyLM and Pythia-class studies), with reported chance-level behaviour.
2. For each candidate eval, derive from the repo's own paired-seed machinery the number of items needed to detect a 0.5 and a 1.0 point difference (ANALYTIC, formulas shown).
3. Choose a common set of at most six evals that together cover language modelling, facts, grammar and instruction following, with the metric and the item count for each, and mark which already exist in the repo.
4. Flag any eval whose items overlap the planned training corpora (state how you checked).
Done when: report of at least 3,000 words and the table of evals with item counts.""")

T("eval-leakage-red-team", "deep-review",
  "Whether the frozen evaluation sets and the document-disjointness claims survive an independent leakage review against the planned training corpora and the teacher's likely pretraining data; t64-training fixes confirmed leaks before the next freeze.",
  "Independent leakage and disjointness review of the evaluation builders",
  f"""Facts: several builders and audits claim disjointness (document-disjoint corpus v2, SFT external-prompt disjointness, contamination audits). A single leaked eval set silently invalidates a KD-versus-CE comparison.

Read first: experiments/t64_quality/{{build_document_disjoint_corpus_v2.py,certify_sft_external_prompt_disjoint_v1.py,audit_contamination_independent_v1.py,audit_eos_document_overlap.py,audit_english_facts_sft_overlap_v1.py,audit_compiled_english_facts_eval_leakage_v1.py}}, {N}2026-10-24_q16_trial_prereg_freeze_packet_v1.md.

Do, in order:
1. For each script list the exact disjointness claim it makes and the matching rule used (exact, normalised, n-gram, fuzzy); mark claims you verified in code and claims you could not.
2. Find ways a leak survives the matching rule (case and whitespace, unicode normalisation, near duplicates, translation or paraphrase, shared boilerplate, sharded duplicates).
3. For the three highest-risk gaps write a small failing test on SYNTHETIC documents in your worktree, then the minimal fix.
4. A one-page risk table (likelihood, effect on a KD comparison, fix cost).
Done when: tests pass (quote counts) and RESULT includes the risk table.""", repo=True)

T("q16-trial-red-team-2", "deep-review",
  "Whether the 16K-tokenizer, factorised-head student trial packet is ready to freeze, after a second independent red-team that assumes the first round's fixes were applied; t64-training freezes or returns it.",
  "Second red-team round on the 16K student trial pre-registration packet",
  f"""Facts: the freeze packet and its review exist; the first red-team and the scorer work have been applied or are in progress. This round must read the CURRENT packet, not summaries.

Read first (repo root {REPO}): {N}2026-10-24_q16_trial_prereg_freeze_packet_v1.md, {N}2026-10-24_q16_trial_prereg_draft_v1.md, {N}2026-10-24_q16_head16k_prereg_review_v1.md, {N}2026-10-24_q16_compact_trunk_manifest_v1.md, experiments/t64_quality/Q16_EXACT_ONCE_SCORER_README.md, experiments/t64_quality/README_q16_trainer.md.

Do, in order:
1. List every number in the packet that gates a decision (thresholds, seeds, steps, token counts) and check that each is derived, not asserted; mark UNVERIFIED where the derivation is missing.
2. Look for the failure classes that red teams usually find: a metric computed on different spans for different arms, a stop rule that can be gamed by checkpoint choice, a multiple-comparison problem across arms, an unblinded tuning split, a pass rule that the control arm can also meet.
3. Say which outcomes of the trial would change the decision and which would not (a decision table); if some outcome changes nothing, say so.
4. Return a ranked defect list with the exact edit proposed for each, no more than ten items.
Done when: the defect list and the decision table are in RESULT; do not edit the packet itself.""", repo=True)

T("self-distillation-and-averaging", "writeup",
  "Which cheap end-of-training quality steps (learning-rate decay shape, EMA, checkpoint averaging, self-distillation from the student's own best checkpoint) the next student runs include by default; t64-training adds them to the trainer lanes.",
  "Cheap final-stage gains for small students: decay shape, EMA, checkpoint averaging, self-distillation",
  f"""Facts: the student trainer, its resume memory and its lanes exist; gains from the final 10 to 20 percent of training are often larger than architecture tweaks at this size, yet we have not recorded a decision on any of them.

Read first: {N}2026-10-22_training_resume_memory_v1.md, {N}2026-10-23_task_l18d_normuon_1b_v1.md, {N}2026-10-23_task_trainopt_diff_review_v1.md, experiments/teacher_transfer_v1/alm_self_distill.py, experiments/t64_quality/README_q16_trainer.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on warmup-stable-decay schedules, EMA and weight averaging for small LMs, model soups, and self-distillation or born-again training, with the effect sizes reported.
2. Mark which are already in our trainer (read the code, UNVERIFIED if not checked).
3. Rank the unadopted ones by expected gain per extra compute and risk to the paired-seed comparisons (an EMA that exists in one arm only is a confound: say how to apply it to all arms).
4. Recommend a default recipe and one ablation to confirm it.
Done when: report of at least 2,500 words and the ranked table.""")

T("context-length-and-packing", "writeup",
  "What training sequence length, document packing and attention masking the student uses so its quality at the N64 deployment context is not hurt by train-test mismatch; t64-codesign hands the answer to t64-training and to the KV-budget work.",
  "Training context length, packing and masking for a student deployed at a short fixed context",
  f"""Facts: the deployed context is limited by RDRAM (KV bytes per token) and by prefill cost, so it will be much shorter than web-LLM contexts; the manifests record context_tokens for the physical ROMs. Training at a different length than deployment can silently cost quality, and cross-document attention in packed batches adds noise.

Read first: {N}2026-10-23_prefix_cache_plan_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, experiments/t64_quality/README_q16_trainer.md, {N}2026-10-22_kd_first_plan_v2.md.

Do, in order:
1. State the deployed context lengths already used in physical ROMs and capacity plans (cite files) and what limits them (ANALYTIC where derivable).
2. Evidence table (EXTERNAL, URL and date) on short-context training for small models, packing versus padding, document masking, sequence-length warmup, and length extrapolation from short training.
3. Recommend train length, packing rule and mask for the first KD trial and for CE-only controls, and the evaluation that detects a mismatch at the deployed length.
4. Say how the choice interacts with soft-label caching (cache records are per position).
Done when: report of at least 2,500 words with the recommendation table.""")

# ---------------- architecture (10) ----------------
T("kv-cache-budget", "writeup",
  "Which attention pattern (full, sliding window, global tokens) and KV cache format (grouped-query ratio, INT8 or INT4 KV) fit the Expansion Pak RDRAM budget at the deployed context; the answer feeds the geometry and probe-ROM choices.",
  "KV cache budget in 8 MB of RDRAM: attention pattern, grouped-query ratio and KV precision",
  f"""Facts: the N64 with Expansion Pak has 8 MB of RDRAM shared with code, stacks, activation buffers and weight staging; the decoder ROMs already hold a KV cache for their tested contexts. RSP data memory is 4 KB, so KV reads stream through DMA.

Read first: {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-23_prefix_cache_plan_v1.md, {N}2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md, docs/RESEARCH_512MB_ARCHITECTURES_AND_ADVANCED_COGNITION.md.

Do, in order:
1. Write the RDRAM budget table (ANALYTIC) with every line sourced to a repo file: what is left for KV at the contexts 256, 512, 1024 and 2048.
2. KV bytes per token and per layer for MHA, GQA and MQA at the candidate geometries in the repo, in FP16, INT8 and INT4.
3. Attention read cost: bytes DMA'd per token per layer as a function of window size, and the attention share of a token at fast PI using existing physical or Tick numbers (cite them; none from memory).
4. Evidence (EXTERNAL, URL and date) on quality cost of sliding-window, attention sinks, GQA ratios and KV quantisation at 100M scale.
5. Recommend one pattern plus one precision per candidate context, with the quality-risk hypothesis that a student trial would test.
Done when: report of at least 3,000 words with the budget table.""")

T("speculative-decoding-n64", "writeup",
  "Whether multi-token prediction or self-speculative decoding is worth building into the student because it amortises the cartridge weight stream over several tokens; the answer decides if a verify-k kernel probe is scheduled.",
  "Amortising the weight stream: speculative and multi-token decoding on a PI-bound console",
  f"""Facts: with fast PI the dense token is mostly weight streaming from the cartridge; verifying several candidate tokens in one pass would reuse each streamed weight block for all of them. The RSP then does more compute per block, and compute binds next (see the owner's fast-PI question in the cursor and {N}2026-10-24_fast_pi_headroom_v1.md). Acceptance rates of cheap drafts at 90M are the unknown.

Read first: {N}2026-10-24_fast_pi_headroom_v1.md, {N}2026-10-24_rsp_dma_hide_arms_physical_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-22_event_token_sim_v1_increment7_pifast_calibration_fix.md, docs/SPECULATIVE_ARCHITECTURES_AND_512MB_INNOVATIONS.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date): multi-token prediction heads, Medusa-style heads, self-speculation with early exit or layer skipping, n-gram or Engram-table drafts, and the acceptance rates reported for small models.
2. A closed-form model (ANALYTIC): tokens per second as a function of draft length k, acceptance rate a, and the PI-bound versus compute-bound split from the cited physical numbers; plot the break-even surface in a table.
3. The cheapest draft source available to us: could the cartridge Engram table propose the next token? State what accuracy it would need.
4. The smallest physical probe that would settle feasibility (what to time, with which existing kernels) and the stop rule.
Done when: report of at least 3,000 words, the model with numbers, and a probe proposal under 300 words.""")

T("position-encoding-n64", "writeup",
  "Which position encoding (rotary with a fixed-point table, no position encoding, ALiBi-style bias, learned) the N64 student uses, balancing RSP cost, table bytes and quality at the deployed context.",
  "Position encoding under fixed-point and a 4 KB RSP data memory",
  f"""Facts: rotary encodings need per-position sine and cosine tables or a recurrence, applied to queries and keys on every layer; the RSP has 4 KB of data memory and fixed-point vector ops. Some small models do well with no explicit positions.

Read first: docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md, {N}2026-10-24_mamba2_fixed_point_scan_reference.md, {N}2026-10-22_ares_rsp_x5v6_results_v1.md, docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md.

Do, in order:
1. State what the existing decoder ROMs do for positions (read the sources named in the specification; UNVERIFIED if not located).
2. Evidence table (EXTERNAL, URL and date): RoPE variants and partial-rotary, NoPE, ALiBi, and short-context results at 100M scale.
3. Table of costs (ANALYTIC): table bytes, per-token RSP vector ops and DMA for each option at heads 4 to 12, head dim 32 to 64, context up to 2048; fixed-point error of a rotary table at 16-bit and 12-bit precision.
4. Recommend one option, the quality test that would falsify it, and what changes in the cached KV (rotated or unrotated keys).
Done when: report of at least 2,500 words with the cost table.""")

T("activation-and-norm-for-fixed-point", "writeup",
  "Which normalisation placement and FFN activation (RMSNorm or none, QK-norm, SwiGLU, squared ReLU, GELU) the student uses so that INT8 or INT16 activations stay accurate on the RSP; t64-codesign passes the choice to the geometry and trainer drafts.",
  "Normalisation and activation choices that survive INT8 and INT16 activations on the RSP",
  f"""Facts: the physical kernels use integer weights with integer or fixed-point activations; outlier channels, norm placement and activation shape decide how much precision is needed. The Mamba2 scan-state study showed that a 20-bit state is needed there; the dense path has its own limits.

Read first: {N}2026-10-24_mamba2_scan_state_precision_v1.md, experiments/mamba2_scan_precision_v1, {N}2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date) on activation outliers in small LMs, pre-norm versus post-norm, QK-norm, squared ReLU and gated activations, and what precision each needs for integer inference.
2. State the activation precision and accumulator widths the existing RSP kernels use (cite files; UNVERIFIED if not read).
3. A CPU toy (SYNTHETIC, under 5 minutes, numpy only): emulate integer activations of 8, 12 and 16 bits through a small stack of blocks with each activation and norm choice and report relative error; place the script in your task output.
4. Recommend one block recipe, and name the cheapest check on a real checkpoint that would confirm it.
Done when: report of at least 2,500 words, the toy runs, and the recommendation is explicit.""")

T("engram-table-geometry-sweep", "repo-work",
  "Which Engram table geometry (n-gram orders, rows, hash heads, row dimension, bits per value) maximises quality per cartridge megabyte across 64 MB, 256 MB and 512 MB budgets; t64-codesign reviews the sweep code and uses it to pick probe geometries.",
  "Engram table geometry sweep: capacity, collisions and bytes per row",
  f"""Facts: the Engram design stores hashed n-gram rows in cartridge memory (and on microSD for larger tables). Earlier audits measured hash aliasing and collision-aware pilots on small data. A table that is too large wastes capacity; too small collides. The sweep must use the existing audits' definitions of aliasing.

Read first: experiments/t64_quality/{{audit_ultra_engram_hash_aliasing.py,audit_engram_v2_compaction_and_collisions.py,audit_collision_aware_engram_lm_pilot.py}}, {N}2026-10-14_engram_v2_diagnosis_and_design_v1.md, {N}2026-10-16_microsd_engram_architecture_v1.md, {N}2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md.

Do, in order:
1. Summarise what each audit established (collision rate, quality effect, assumptions); mark UNVERIFIED if you did not read the code.
2. Write a CPU sweep tool (new file under experiments/t64_quality) that, given a token stream (use a public fixture already in the repo or SYNTHETIC Zipfian data; no Private reads), orders 2 to 4, row counts, head counts and bits per value, reports the unique n-gram coverage, the collision rate and the cartridge bytes, and ranks configurations at 64 MB, 256 MB and 512 MB.
3. At least 20 tests, including property tests (a bigger table never collides more; bytes equal the stated formula).
4. A recommendation table with one geometry per budget and what a trained-quality trial must measure to confirm it.
Done when: tests pass in your worktree (quote counts) and the recommendation table is in RESULT.""", repo=True)

T("sd-engram-prefetch-overlap", "writeup",
  "Whether microSD-resident Engram lookups can be hidden behind compute by hash-ahead prefetch, and what lookahead depth and cache hit rate are required; the answer decides which Engram-on probe ROM is built first.",
  "Hiding microSD latency for Engram rows: lookahead depth, prefetch cache and the physical evidence",
  f"""Facts: large Engram tables would live on the microSD card behind the SummerCart64; physical SD reads are slow and bursty compared with cartridge SDRAM. Because Engram keys depend only on the input token history, rows for upcoming positions can be prefetched during the current token during prefill but not during free-running decode unless drafts are used.

Read first: {N}2026-10-16_microsd_engram_architecture_v1.md, {N}2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md, {N}2026-10-22_sol10_sd_sched_physical_results_v1.md, {N}2026-10-22_cdb3_g5l2_sched_physical_results_v1.md, {N}2026-10-24_cpsat_v2_sd_router_choices_v1.md.

Do, in order:
1. Extract the physical SD numbers (PHYS, with file and section): latency, burst throughput, and the measured overlap with compute.
2. Model (ANALYTIC): for decode and for prefill, the number of rows per token, the exposed SD time per token with and without lookahead d, and the minimum cache hit rate that keeps SD off the critical path.
3. List the ways to get lookahead in free-running decode (previous-token prediction of keys, speculative drafts, key sets limited to input-token n-grams) and which are valid under the Engram definition.
4. Recommend the first Engram-on probe ROM design and the single number it must measure.
Done when: report of at least 2,500 words with the model and the probe design.""")

T("moe-router-distillation", "writeup",
  "Whether the student's MoE router should be trained or initialised from a teacher's routing, and how to make routing predictable enough for expert prefetch from the cartridge; the answer decides if the MoE arm needs a router-specific loss.",
  "Routers for a streamed MoE student: distillation, load balance and prefetchability",
  f"""Facts: the MoE arm streams experts from the cartridge, so a router whose choice is known one layer early lets the PI stream start before compute needs it. Earlier A2 experiments priced router choices and found where the physical gap sits.

Read first: {N}2026-10-22_a2_3b_fixedset_verdict_v1.md, {N}2026-10-22_a2_cdb3moe_physical_results_v1.md, {N}2026-10-22_a2_p2_router_host_fix_v1.md, {N}2026-10-24_cpsat_v2_sd_router_choices_v1.md, {N}2026-10-24_a2_fastpi_heldout_n3_result_v1.md.

Do, in order:
1. State the router design and its measured cost in the physical A2 runs (PHYS, file and section).
2. Evidence table (EXTERNAL, URL and date) on router training with KD, auxiliary-loss-free balancing, expert-choice versus token-choice, routing stability across layers, and look-ahead routing for offloaded experts.
3. Design the loss terms (balance, stability, prefetch-friendliness such as predicting layer L+1's choice from layer L's input) and the diagnostics that show a router is prefetchable.
4. Give the experiment on the cheapest GPU-free surrogate (a toy MoE on SYNTHETIC data with CPU numpy) that shows whether prefetch-friendly routing costs quality; ship the toy script in your task output.
Done when: report of at least 2,500 words, the toy runs, and a recommendation on whether the MoE arm adds a router loss.""")

T("linear-attention-alternatives", "writeup",
  "Whether a gated delta-rule, RWKV-7 or xLSTM-style layer should join Mamba2 as a hybrid candidate for the RSP, judged by state size, per-token ops and fixed-point precision; the answer extends the architecture family list.",
  "Recurrent layer alternatives to Mamba2 on the RSP: state size, ops per token and fixed-point behaviour",
  f"""Facts: Mamba2 is already a gated architecture arm; its scan reference exists and showed that the state needs about 20-bit precision. Other recurrent or linear-attention layers have different state shapes (matrix-valued states, delta-rule updates) and different fixed-point sensitivity. The RSP has 4 KB of data memory, so state must stream.

Read first: {N}2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md, {N}2026-10-24_mamba2_scan_state_precision_v1.md, {N}2026-10-24_mamba2_fixed_point_scan_reference.md, experiments/mamba2_scan_precision_v1, docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md.

Do, in order:
1. Evidence table (EXTERNAL, URL and date): gated DeltaNet, RWKV-7, xLSTM and similar layers at 100M scale, with their reported quality against attention and Mamba2, and their kernels' state shapes.
2. For each layer type compute (ANALYTIC): recurrent state bytes per layer per token at candidate widths, multiply-accumulates per token, bytes DMA'd per token for the state, and the required state precision if known.
3. Rank them against Mamba2 on those three costs and on evidence maturity.
4. Recommend whether any joins the architecture list, and the cheapest toy (SYNTHETIC, numpy) that would test its fixed-point sensitivity the way the existing Mamba2 study did; ship the toy script in your task output.
Done when: report of at least 3,000 words with the ranked cost table.""")

T("prefix-kv-in-cartridge", "writeup",
  "Whether a fixed system prompt or persona prefix should ship as precomputed KV in the cartridge instead of being prefilled on the console, and what that means for KV precision, layout and update; the answer feeds the prefix-cache plan.",
  "Precomputed prefix KV in the cartridge: what it saves, what it costs and what it constrains",
  f"""Facts: a prefix cache plan exists for the host-side models; on the console, prefill of a fixed prompt costs a full pass of weight streaming per prompt token unless it is batched. A cartridge-resident prefix KV removes that cost but ties the prefix to the exact weights and numeric format.

Read first: {N}2026-10-23_prefix_cache_plan_v1.md, {N}2026-10-24_hardware_lane_ticket_rsp_int4_prefix_overflow_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-24_fast_pi_per_pack_check_design_v1.md.

Do, in order:
1. State what the plan and the ticket establish about prefix handling (cite sections).
2. Cost model (ANALYTIC with constants from repo files): prefill time per prompt token on the current ROMs versus loading precomputed KV for P prefix tokens at fast PI; cartridge bytes for P = 64, 128, 256, 512 by KV format.
3. Constraints: KV must be built with the exact deployed numerics (bit-exact with the ROM kernels) or it silently differs; list how to build and verify it on the host, and whether the per-pack weight check should cover it.
4. Recommend whether to adopt, the first prefix length, and the host-side generator plus verification test to write (design only).
Done when: report of at least 2,500 words with the cost table.""")

T("embedding-and-head-residency", "writeup",
  "Where the embedding table and the output head live (RDRAM, cartridge streamed, factorised or tied) at 8K, 12K and 16K vocabularies, judged by RDRAM bytes, PI bytes per token and quality risk; the answer feeds geometry choices in the next probe ROM.",
  "Embedding and output-head residency at 8K, 12K and 16K vocabularies",
  f"""Facts: the output head is a matrix-vector product over the whole vocabulary every token; the embedding is a row lookup. A dense 16K head costs real milliseconds and about 2 MB of RDRAM or an extra PI stream; factorised and shortlisted heads change quality in ways not yet tested. Vocabulary pricing in Tick and a head probe already exist.

Read first: {N}2026-10-24_chatgpt_task_head16k_bottom_out_v1.md, {N}2026-10-24_q16_head16k_prereg_review_v1.md, {N}2026-10-22_capacity_plan_v2_fast_pi.md, {N}2026-10-23_tokenizer_design_packet_v1.md, {N}2026-10-22_event_token_sim_v1_increment6_capacity_partial.md.

Do, in order:
1. List the head and embedding designs already priced or measured (PHYS or SIM-TICK, file and section) and the numbers.
2. Enumerate residency options: embedding in RDRAM versus streamed rows; head tied or untied; dense, factorised (rank r), two-stage clustered or adaptive softmax, and candidate shortlist from the Engram or an n-gram draft.
3. For each, RDRAM bytes, PI bytes per token and RSP ops per token at 8K, 12K and 16K (ANALYTIC from cited constants).
4. Evidence (EXTERNAL, URL and date) on quality of factorised, clustered and shortlisted heads at 100M scale.
5. Recommend a primary design and a fallback, and the single physical probe or Tick run that would decide between them.
Done when: report of at least 2,500 words with the comparison table.""")


def render(i, slug, cls, decision, title, body, repo):
    hdr = [f"class: {cls}", f"decision: {decision}"]
    if repo:
        hdr.append(f"repo: {REPO}")
    hdr.append("power: High")
    foot = FOOT_REPO if repo else FOOT_COMMON
    return "\n".join(hdr) + f"\n\n# {title}\n\nOwner priority (standing, relayed 2026-10-24): shift to distillation and model architecture; use the ChatGPT High threads with follow-ups. This job is for the Tensor64 N64 language-model co-design program; read AGENTS.md and docs/CURRENT_PROGRAM_STATUS.md in the repo first.\n\n{body}\n{foot}"


assert len(TASKS) == 20, len(TASKS)
OUT.mkdir(parents=True, exist_ok=True)
for i, t in enumerate(TASKS, 1):
    p = OUT / f"1026-t64-{i:02d}-{t[0]}.md"
    p.write_text(render(i, *t))
    print(p.name, t[1], len(p.read_text().split()))
