import json,subprocess,os
SRC="0e203cd5-d2fc-47c3-b162-0fc73d557513"   # Tensor64 Source Worker A (codex_local, full FS)
CW="48dd89eb-e5d3-49f3-a290-7a268841d97f"    # Codex Worker (codex_local)
MR="e370d991-4991-482e-84d0-3cc106ccb8e6"    # Model Research (runner sandbox, web ok)
def ov(model,eff): return {"adapterConfig":{"model":model,"modelReasoningEffort":eff}}
COMMON = """

## Common rules
Owner direction 2026-10-29 (SCO-127): use Codex aggressively; training, teacher scoring and distillation are authorized; the only gate before a GPU job is fresh resource admission (read-only WRX snapshot with timestamp and hash; the CEO provides it on SCO-136/SCO-124). Label every result HOST / EMU / SIM / PHYS / ANALYTIC and state what it does not show. Artifacts carry UNCLEAN + residual list; never train on or score the lockbox role. No console, firmware, voltage, power-cycle or spend. Initiate nothing at or after 2026-10-29 18:00Z. One writer per path; commit only your own paths (`git commit <paths>`); never clean, reset or stash the shared tree. Finish with an issue document `report` (commits, hashes, commands, test output, what it does NOT show, exact next step) and set the issue to in_review."""
CTX_ARCH = """Student context: Tensor64 must generate >=1 token/s on a stock N64 (93.75 MHz VR4300, RSP vector unit with 4 KiB DMEM, 8 MiB RDRAM, up to 512 MB cartridge storage over PI). Candidate student (draft `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`): 16K vocabulary, d~512, 5 shared layer groups looped 2x (recurrent/looped core), MoE feed-forward with routed experts streamed from cartridge, hashed multi-head Engram n-gram tables (`engram_v2`, INT8/INT4 row QAT), rank-128 output head, INT4/Q6 weights; ~90M parameters; 256-token context. Fully resident dense models are excluded. Sparse conditional, Mamba2 and diffusion candidates are compared on measured or calibrated end-to-end throughput, quality, capacity and overlap."""
tasks=[]
tasks.append(dict(key="K1", assignee=SRC, ov=ov("gpt-6.1-sol","high"), priority="critical",
title="Distillation data from LFM2.5: qualify the teacher path and generate teacher-target cache shards (UNCLEAN)",
desc="""**Owner direction (08:30Z):** "Ensure that we are generating distillation training data from LFM2.5, and beginning new training runs based on using distillation as effectively as possible rather than traditional training." Start generating today.

## Facts (verify)
- Teachers: `LiquidAI/LFM2.5-8B-A1B-Base` (BF16 ~16 GB: fits one 24 GB 4090 unquantized, ~1B active) and `LiquidAI/LFM2.5-24B-A2B-Base` (47.9 GB BF16, 2.45B active: needs 4-8 bit on one 4090). Both share one tokenizer (`c4687c00...`, 124,893 entries + 124 added, digits grouped up to 3). Architecture `Lfm2MoeForCausalLM`; HF/llama.cpp/vLLM support on WRX is NOT verified. License LFM 1.0 (research use free; the owner directed this use).
- Existing pipeline: `experiments/teacher_transfer_v1/kd_cache_v1.py` + the `t64_cache_hf` writer (first-piece projection of the teacher softmax onto the student vocabulary, kept only at shared token boundaries; 131 B/position at k=32), loss/schedule draft `docs/research_notes/2026-10-25_kd_prereg_draft_v3_loss_schedule_v1.md`, `tokenizer_compat_v3.py`, LFM card `docs/research_notes/2026-10-27_lfm25_24b_a2b_candidate_card_v1.md` (LFM Global-mass 16K: 3.994 B/token, 89.66% boundary alignment to LFM; existing Lightning 16K: 3.742 B/token).
- Matched baseline: CE-only control seed 1996 on the Lightning-16K tokenizer (SCO-124).

## Work
1. HOST (CPU, now): shared-boundary / valid-target rate of the existing Lightning-16K student tokenizer against the LFM tokenizer on the Stage A / Stage B train documents (never the lockbox), versus the LFM Global-mass 16K and Merge-closed 16K candidates. Recommend the tokenizer for the KD arm (state the matched CE control that implies). Record on this task; do not rebuild Engram tables yet.
2. Teacher availability: look for LFM2.5 weights on WRX (model dirs, HF cache); otherwise download the public weights to E: (public download, no spend; keep the 20 GiB reserve). Pin revisions and hashes. Find a runnable scoring path (transformers `Lfm2Moe`, llama.cpp GGUF, or vLLM). Qualify on 1M positions: tokens/s, peak VRAM, teacher top-k mass percentiles, parity against reference logits on 16 documents. Start with 8B-A1B; then 24B-A2B at the highest precision that fits, with measured loss vs BF16 (<=0.01 bits/byte).
3. After fresh admission (CEO, SCO-136) for the Tensor64 4090 lease: generate target shards over the train role, resumable, atomic writes, manifest with hashes, per-shard stats (positions attempted/valid, drops by reason, top-k mass). Aim for >=50M attempted positions; stop starting new shards at 17:30Z; leave a resume command.
4. Keep the KD arm task (K2) informed: write the cache layout, shard path and reader notes into this task's report as soon as the first shard validates.
"""+COMMON))
tasks.append(dict(key="K2", assignee=SRC, ov=ov("gpt-6.1-sol","high"), priority="critical",
title="Distillation-first student arm: KD trainer glue, matched pair, preregistration and launch",
desc="""**Owner direction (08:30Z):** begin new training runs that use distillation as effectively as possible rather than traditional CE training. Pair this with K1 (teacher targets) and SCO-124 (CE-control seed 1996, the matched baseline).

## Work
1. Read the existing KD pieces: `experiments/teacher_transfer_v1/` (kd_cache_v1.py, kd_toy_losses.py, paired_kd_power*, shared_byte_bpb.py), the student trainer under `experiments/t64_quality/` and `experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md` (the frozen CE control, manifest `55baf3f7...`). Establish exactly what KD support the trainer already has (cache reader, masked per-position loss `(1-lambda m)CE + lambda m KD`, tail bucket, lambda ramp 0->0.5->0 per the v3 draft) and what is missing.
2. Implement the missing parts with host tests: cache reader over K1's shards, KD loss with the tail bucket, per-shard resume, logging of KD/CE terms and valid-target rate. CPU smoke test with a tiny model and a fabricated cache.
3. Design the matched KD arm: same init, tokenizer, roles, replay, seed 1996 and schedule as the CE control; only the target differs. Write an immutable manifest and a short preregistration (primary metric: shared-byte BPB on the frozen panel, unflagged headline; one contrast; descriptive arms for constant lambda and teacher size 8B vs 24B). If K1 recommends a different student tokenizer, specify the matched CE control as well.
4. Launch on the free 4090 as soon as K1 has enough validated shards for the run (partial-coverage runs are acceptable if labelled; use the positions that exist) and the CEO's fresh admission is posted. Record measured step time, ETA and checkpoint policy (15 min / two generations). Mark the run UNCLEAN; no quality claim beyond the preregistered metric.
5. Beyond the first pair, queue: a second KD seed, a KD arm with the larger teacher, and an Engram-table-specific KD ablation, as manifests only (not launched) with GPU-hour estimates.
"""+COMMON))
tasks.append(dict(key="R1", assignee=MR, ov=ov("gpt-6-astra","xhigh"), priority="high",
title="Research: how to train the MoE, Engram tables and looped recurrent core of a tiny N64 student, especially under distillation",
desc="""**Owner direction (08:30Z):** launch new research about the most effective way to train the MoE and Engram parts of the model, and/or the recurrent core; apply new training ideas while building experience with distillation. This is a deep-research task: web research with primary sources; no repo access is needed or available to you (you run in a sandbox that cannot read the repository).

"""+CTX_ARCH+"""

## Questions
1. MoE: best recipes for training small routed-expert FFNs under KD from a MoE teacher (LFM2.5 is itself MoE: 64 experts, 4 active): router training and load balancing at small scale, expert specialization, distilling a teacher's routing vs only its outputs, auxiliary losses, expert dropout, capacity, router z-loss, whether to initialize experts from a dense/teacher FFN split, and how to keep routing deterministic and cheap for streaming (top-1/top-2, static or lookahead routing so the next expert can be prefetched over PI).
2. Engram / hashed n-gram tables: initialization (corpus statistics, SVD of next-token counts), learning rate and sparse optimizers (row-wise Adagrad, SparseAdam), gating by hidden state, distillation into the tables, collision handling, quantization-aware training of INT4/INT8 rows, SCONE-style generate-then-precompute, and how much of the KD signal the tables can absorb.
3. Looped/recurrent core: training recipes for weight-shared layers looped 2-4x (Universal-Transformer / Looped-LM / Ouro-style), per-loop adapters or loop embeddings, KD with per-loop supervision, depth-curriculum, stability, and what survives INT4 quantization.
4. A joint schedule: what to train first, what to freeze, and how to combine CE and KD losses (temperature, lambda, top-k tail bucket, on-policy vs off-policy teacher targets, sequence-level distillation) for a ~90M student with ~100-200M positions of teacher targets.

## Deliverable
Issue document `report`: for each question, the 3-5 best-supported techniques with citations (title, venue/arXiv id, year), the reported effect size and scale, a confidence label (REPORTED / ANALYTIC / HYPOTHESIS), what transfers to a 90M student, and a ranked list of at most 8 concrete experiments with success metrics and rough GPU-hours on one 24 GB GPU. Separate what you verified from what you inferred. Do not claim any result for Tensor64.
"""+COMMON))
tasks.append(dict(key="R2", assignee=MR, ov=ov("gpt-6.1-sol","high"), priority="high",
title="Research: Mamba2 and hybrid-SSM students in the Tensor64 concept: properties, N64 cost, KD fit, take-forward decision",
desc="""**Owner direction (08:30Z):** continue the Mamba2 research lane, figure out its properties in the Tensor64 concept, and consider taking it forward. You run in a sandbox without repository access; use web research and the context below.

"""+CTX_ARCH+"""

Repo facts you cannot read (summarized): a Mamba2 reference exists (`codesign/mamba2_ref`), a scan-precision study (`experiments/mamba2_scan_precision_v1`), and an ARM preregistration draft for a Mamba2 hybrid (`docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md`). Measured N64 anchors: RSP 4 KiB DMEM; SP DMA RDRAM->DMEM ~306-376 MB/s; PI cartridge->RDRAM ~5.3 MB/s in one rung (not a universal rate); uncached CPU loads ~10-19 MB/s; one 512x512 INT4 GEMV at M=1 took 94,929 Count ticks (46.875 MHz nominal); RSP INT4 tile ~160 MMAC/s-class marginal at M>=4.

## Questions
1. Per-token state and compute of Mamba2 / SSD blocks at d~512, state N=64-128, heads, conv width: bytes of recurrent state that must live in RDRAM/DMEM per layer, bytes of weights streamed per token, MACs per token, and how that compares with an attention + KV design at 256 tokens. Is the O(1) state an advantage on this machine once weight streaming dominates?
2. Quantization: INT4/INT8 weights and what precision the scan/state need (cite studies; the repo's own scan-precision study says state precision matters); fixed-point scan feasibility on the RSP's 16-bit vector lanes.
3. Hybrid ratios (Mamba2 + a few attention layers, as in Jamba / Zamba / Nemotron-H / LFM2's short convolutions + attention): what is known about quality at 50-150M parameters and 100-200M tokens, and about distilling from a transformer/MoE teacher into SSM students (e.g., MambaInLlama, LoLCATs, Mamba-in-the-Llama, Phi-Mamba) including cross-tokenizer issues.
4. Training stability and recipe at small scale; what a fair matched comparison against the current looped-MoE-Engram student needs (data, tokens, tokenizer, KD targets).
5. Recommendation: take forward, park, or run a bounded screen? If a screen, specify it (model size, tokens, GPU-hours, metric, decision rule) so the Lead can queue it behind the KD pair.

## Deliverable
Issue document `report` with tables (per-layer bytes/MACs/state), citations with arXiv ids, labels (REPORTED / ANALYTIC / HYPOTHESIS), a go/park recommendation and the screen design. No Tensor64 result claims.
"""+COMMON))
tasks.append(dict(key="R3", assignee=MR, ov=ov("gpt-6.1-sol","high"), priority="high",
title="Research: text-diffusion / block-diffusion students in the Tensor64 concept: properties, N64 cost, KD fit, take-forward decision",
desc="""**Owner direction (08:30Z):** continue the Diffusion Text model research lane, figure out its properties in the Tensor64 concept, and consider taking it forward (this research lane is now open). You run in a sandbox without repository access; use web research and the context below.

"""+CTX_ARCH+"""

Repo facts you cannot read (summarized): mission `diffusion-text-lm` (slices landscape, cost-model, small-scale-screen, n64-fit). Earlier revive trigger: autoregressive quality near K~1 at M>=2 positions per weight pass, or a strict-RDRAM fit. The N64 constraint that matters: weights stream from cartridge at about 5 MB/s (one rung; not universal), so any method that amortizes one weight pass over M positions (speculative decoding, multi-token prediction, block diffusion) can raise tokens/s if acceptance holds. Measured: RSP INT4 tile cost grows sub-linearly with M (M=1/2/4/8: 1,158 / 1,821 / 3,147 / 5,799 Count ticks on one 32x64 tile, diagnostic only).

## Questions
1. Landscape as of late 2026: masked/discrete diffusion LMs (LLaDA, Dream, Mercury-class), block diffusion (BD3-LM), SEDD/MDLM, Gemini Diffusion-style, diffusion-to-AR distillation; reported quality vs AR at 100M-1B scale, steps needed, tokens committed per step, KV/caching tricks (block-wise KV, semi-AR).
2. For M positions per weight pass: expected committed tokens per pass (acceptance) at 16K vocab and 256-token context, versus AR + speculative decoding + multi-token-prediction heads (Medusa / EAGLE / MTP). Which of these actually increases tokens/s on a bandwidth-bound streamed machine?
3. KD: can a diffusion/block-diffusion student be distilled from an AR teacher (LFM2.5)? Cross-tokenizer issues, mask-schedule, loss, reported small-scale results.
4. N64 cost model: bytes streamed and MACs per committed token for a block-diffusion student with block size 4-16 and 4-8 denoising steps, versus AR; memory for bidirectional attention within the block.
5. Recommendation: take forward a bounded small-scale screen, or keep as analysis only? If a screen, specify it (size, tokens, GPU-hours, metric, decision rule).

## Deliverable
Issue document `report` with citations (arXiv ids), labels (REPORTED / ANALYTIC / HYPOTHESIS), cost table, recommendation and screen design. No Tensor64 result claims.
"""+COMMON))
tasks.append(dict(key="R4", assignee=MR, ov=ov("gpt-6-astra","xhigh"), priority="high",
title="Research: cross-tokenizer distillation from LFM2.5 (125K vocab) into a 16K student: best recipe and what to measure",
desc="""**Owner direction (08:30Z):** generate distillation data from LFM2.5 and use distillation as effectively as possible. The tokenizer mismatch is the central technical problem. You run in a sandbox without repository access; use web research and the context below.

"""+CTX_ARCH+"""

Repo facts you cannot read (summarized): teacher LFM2.5 tokenizer: byte-level BPE, 124,893 entries + 124 added, digits grouped up to 3. Student candidates: existing Lightning-matched 16K (3.742 B/token on the panel), LFM Global-mass 16K (3.994 B/token; 89.66% of token boundaries align with LFM; 93.4% of LFM token occurrences retained), 93.6% of the existing 16K entries exist as exact strings in the LFM vocabulary. Existing KD design: first-piece projection of the teacher softmax onto student ids, kept only at shared token boundaries (valid-target rate 80-90%), CE-only elsewhere; top-64 plus a tail bucket; forward KL; lambda ramp. Cache payload 131 B/position at k=32.

## Questions
1. Compare, with citations and reported numbers: first-piece projection (ours), ALM (approximate likelihood matching, tokenkit), DSKD, MinED, ULD (universal logit distillation), byte-level marginalization / chunk-aligned likelihood matching, and sequence-level distillation on teacher-generated text. Which is best for a 16K student of a 125K teacher at ~100-200M positions? Which is cheapest to cache (the teacher runs once, offline)?
2. Is it better to rebuild the student tokenizer to be a subset of the teacher vocabulary (exact-string alignment) than to keep an independent tokenizer? Quantify with the literature and with the numbers above; note the cost: Engram tables and CE baselines must be rebuilt.
3. Cache design: what to store per position to allow later alternative alignments without re-running the teacher (teacher token ids + byte offsets + top-k logprobs + tail mass + entropy), size per 100M positions at k = 16/32/64, and how to store byte-level marginals if useful.
4. Loss: temperature, forward vs reverse KL vs JS/skew, per-token weighting by teacher entropy, annealing, mixing with CE; reported effects at small student scale; failure modes (teacher over-confidence, calibration, base vs instruct teacher).
5. Evaluation: how to show distillation helped (shared-byte BPB on identical spans, paired seeds, teacher-agreement metrics), and the data-quantity vs benefit curve reported for KD at this scale.
6. Give a ranked recipe: "do this first, then this", with the exact loss, hyperparameters to start from, and the 3 experiments that would most reduce uncertainty.

## Deliverable
Issue document `report` with citations (arXiv ids), numbers, labels (REPORTED / ANALYTIC / HYPOTHESIS), the ranked recipe and the experiment list. No Tensor64 result claims.
"""+COMMON))
tasks.append(dict(key="S1", assignee=MR, ov=ov("gpt-6.1-sol","high"), priority="high",
title="Research for the Tick simulator: VR4300 pipeline, RSP scalar/vector dual-issue and hazard rules from primary sources",
desc="""**Owner direction (08:30Z):** keep developing the Tick simulator toward CPU-pipeline-level and RSP dual-issue-level planning, understanding bus and data hazards. This task gathers the rules from primary sources so the implementation task (S2) is not built from memory. You run in a sandbox without repository access; use web research.

## Collect, with exact citations (URL, section, revision) and a confidence label for each rule
1. NEC VR4300 (VR4300 user's manual, N64 CPU): 5-stage pipeline (IC, RF, EX, DC, WB), pipeline interlocks and stalls (load-use, multi-cycle MULT/DIV, COP1 FPU ops, branch delay slot and likely branches, ERET), cache behavior (16 KiB I-cache 32 B lines, 8 KiB D-cache 16 B lines, write-back, miss penalties from RDRAM), uncached and KSEG1 access costs, how an I-cache miss and a D-cache miss interact, and the cost of cache-maintenance ops. Community measurements (n64brew wiki, libdragon notes, ares / cen64 / MAME sources, Rasky/Giovanni Bajo, Marathon/ Angrylion notes) with caveats.
2. RSP (SP): scalar unit and vector unit instruction issue: the RSP can issue one scalar and one vector instruction in the same cycle in some pairings (dual issue); the exact pairing rules, what breaks pairing (branch, memory ops, VU ops reading a scalar-written register), the 3-4 stage structure, hazards that have no interlock (vector write -> dependent vector read distance, VCC/VCO/VCE flag dependencies, accumulator reads, `vmov`/`vrcp` latencies and the divide unit, `mfc2`/`mtc2`, `lqv/sqv` addressing and DMEM bank conflicts), IMEM 4 KiB and instruction-fetch behavior, DMEM access width, and how SP DMA stalls the RSP. Cite ares/cen64/Rasky's RSP notes/n64brew RSP pages and any hardware test ROMs (e.g., krom, PeterLemon, rsp tests by Rasky / hcs / Zilmar).
3. Bus/data hazards system-wide: RCP bus arbitration among RSP DMA, PI DMA, CPU cache fills, VI/AI when enabled; RDRAM row/bank behavior as documented; which of these are documented versus folklore.
4. For each rule: how it can be validated on hardware with a small test ROM (measure with Count ticks at 46.875 MHz nominal; RSP cycle counts via SP registers).

## Deliverable
Issue document `report`: a rules table (rule id, statement, source, confidence, validation test idea), a section "disagreements between sources", and "what a cycle-accurate-enough model needs at minimum". No claims about Tensor64 measurements.
"""+COMMON))
tasks.append(dict(key="S2", assignee=SRC, ov=ov("gpt-6.1-sol","high"), priority="high",
title="Tick simulator: capability audit, then CPU-pipeline and RSP dual-issue/hazard model validated against existing PHYS data",
desc="""**Owner direction (08:30Z):** continue developing the Tick simulator toward CPU-pipeline-level and RSP-dual-issue-level planning, understanding bus and data hazards.

## Context
Tick lives under `codesign/` (`event_sim`, `tensor64_codesign`, `ares_rsp_profiler`) with notes such as `docs/research_notes/2026-10-26_tick_cpu_stage_residual_refit_v1.md`, `2026-10-26_tick_ffn_dcache_profile_v1.md`, `2026-10-26_rsp_microcode_sections_and_swap_cost_note_v1.md`. Today it is an event/stage model with fitted residuals; it prices shared-weight RSP work but leaves PI, SP-DMA, CPU and overlap outside the M-batch result. Physical anchors exist in `docs/research_notes/` and under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/`. Q6 production kernels on the RSP currently give wrong values on hardware (see SCO-131), so RSP hazard behavior is a live question; a model that reproduces hazard-dependent wrong values would be a strong validation.

## Work (two milestones; one writer on `codesign/` files you touch)
1. **Audit (HOST):** list exactly what Tick models today per component (CPU, caches, RSP scalar/vector, SP DMA, PI, RDRAM) and what it assumes; where predictions were scored against PHYS (hit/miss, residuals); the gaps relative to: VR4300 5-stage pipeline with load-use and multi-cycle interlocks, branch-delay behavior, I/D cache with line fills and write-back; RSP scalar+vector dual issue with the pairing rules and hazard distances; DMEM/IMEM access; SP DMA and PI DMA bus arbitration. Write `docs/research_notes/2026-10-29_tick_pipeline_audit_v1.md`. Use research results from SCO-S1 (Model Research) when it lands; until then use the public ares / cen64 sources and VR4300 manual.
2. **Model (SIM):** implement a pipeline-level VR4300 in-order timing model (stage occupancy, interlocks, cache hit/miss with the line-fill cost as a parameter) and an RSP issue model (scalar/vector pairing, vector result latency/hazard distances, flags dependencies, DMEM bank/alignment rules) as a library with unit tests; keep every unmeasured parameter explicit with its source and a prior range. Add a hazard checker that flags RSP instruction sequences whose behavior depends on no-interlock distances.
3. **Validate:** predict, before looking at the numbers, cycle counts for 5 existing PHYS cases (e.g., the RSP INT4 tile M=1/2/4/8 counts, the 512x512 GEMV 94,929 ticks, a CPU loop with known counts) and score them with the repo's scoring convention. Commit predictions first, then compare. Report residuals honestly; no tuning on the scored cases.
4. Output a prioritized list of new physical test ROMs (small, with the question each answers) that would pin the unmeasured parameters; do not run them (the Lead owns the console).
"""+COMMON))
tasks.append(dict(key="O1", assignee=CW, ov=ov("gpt-6-luna","xhigh"), priority="medium",
title="Repository organization and cleanup: inventory and proposal (read-only; no moves or deletions)",
desc="""**Owner direction (08:18Z):** plan for repository organization and cleanup.

Canonical repo: `/Volumes/NVM/AI_Coding_Projects/Tensor64` (shared, dirty tree: ~50 modified paths from several writers). **This task is read-only inventory and proposal. Do not move, delete, rename, clean, reset or stash anything.**

## Work
1. Inventory top-level and second-level directories: size, last commit date, owner mission (`missions/*`, `docs/`, `experiments/*`, `benchmarks/*`, `codesign/*`, `tools/`, `scripts/`, `unvetted/`, `dist/`, `toolchain-cache/`, `training_material/`, `eval_outputs/`, `results/`, `audits/`, `Agent/`, `Runtime/`), tracked vs untracked vs ignored, and large or generated artifacts that should not be tracked.
2. Doc hygiene: stale status documents (e.g., `docs/CURRENT_PROGRAM_STATUS.md` marked historical), duplicated or superseded notes, the mis-named 10-13 cursor, notes that still assert closed holds or stale priorities (list file:line; the CEO task SCO-135 does the text fixes, you only report overlaps), `docs/research_notes/archive-historical-2026-10-27` boundaries.
3. Dirty-tree attribution: for each of the ~50 uncommitted paths, who most likely owns it (task, run, mission) and whether it is safe to commit by its owner, with a suggested commit grouping.
4. Propose a target layout and a naming/index convention (research notes: date_topic_vN; mission slices; experiment dirs with a README and a `RESULT` pointer; a single `docs/INDEX.md`), a retention policy for captures and caches (what stays in git, what lives in `/Volumes/NVM/Tensor64-Private`), and a safe migration order with rollback notes. Estimate effort per step.
5. Write the proposal as `docs/research_notes/2026-10-29_repo_organization_proposal_v1.md` and commit only that file. Do not implement.

Report on this task with the same document as the issue document `report`.
"""+COMMON))
out={}
for t in tasks:
    spec={"title":t["title"],"description":t["desc"],"assigneeAgentId":t["assignee"],"priority":t["priority"],"assigneeAdapterOverrides":t["ov"]}
    json.dump(spec,open(f"task_{t['key']}.json","w"))
    r=subprocess.run(["python3","mk_issue.py",f"task_{t['key']}.json"],capture_output=True,text=True)
    print(t["key"], len(t["desc"]), r.stdout.strip(), r.stderr.strip()[:200])
