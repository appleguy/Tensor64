# Distillation from a larger teacher: upstream-first survey (2026-10-19 PDT)

> **CORRECTION 2026-10-19 22:2x PDT (t64-codesign; owner asked to check assumptions).** The task brief gave a stale data fact
> ("~962M unique general tokens, ~10x repetition", from the 10-18 ledger). Current: G1 = 4.26-4.59B unique general tokens (L256's
> 10B-token run was ~2.2 epochs; `2026-10-19_10b_wsd_run_spec_v1.md`), and G2 is being built on WRX80 (236 GB screened, ~41.8M
> docs, 40-55B tokens before dedup, estimated, not measured; ledger 2026-10-19 09:55). Public English corpora are far larger. So
> repetition is a choice, not a ceiling, for both student and teacher. Read every "data-limited" / "repeated data" / "962M ceiling"
> statement below as superseded. What still holds: the student is parameter-limited (11.4M unique dense params; 250-880 tokens/param,
> ledger 2026-10-19 03:10 and 09:15), and the case for KD must rest on per-parameter quality at fixed N64 cost, not on a
> regularization argument for repeated data. Open question to verify: whether published distillation scaling laws predict that KD's
> advantage shrinks when the student can see abundant fresh data.

Worker: Claude Sonnet medium, for `t64-codesign` (task 20261019-220319-2ea7). Web research only; nothing run locally.
Tags: REPORTED = read in a primary source this session; HYPOTHESIS = my estimate, untested here. No MEASURED-LOCAL claims.
Gaps: the Gemma 2 and Llama 3.2 reports were NOT read directly (search returned only secondary summaries); the MoE-student KD
search returned nothing. Both are flagged where relevant.

## (a) What changed since the 2026-10-17 verdict

Short answer: the verdict holds (sequence-level KD first; no bulk cross-tokenizer logit KD), but one door the verdict closed
too hard should reopen. The verdict's logit-KD concern was cross-tokenizer. With a teacher trained on **our own 8,192-token
tokenizer**, same-tokenizer logit KD is cheap and is the best-evidenced mechanism for small students.

- Pre-training distillation (Peng et al. 2024) is the closest recipe. REPORTED: GLM-4-9B teacher, 1.9B student, 100B tokens;
  +1.6% average over LM-loss baseline; KL ≈ NLL loss, MSE clearly worse; top-p/top-k truncation (p=0.95, k=100 over a 150k vocab)
  cut storage ~4,000x with no significant loss; temperature τ ≤ 2 about equal, τ ≥ 5 worse (use τ=1); **best loss mix is a
  WSD-style schedule for the KD weight α alongside a WSD learning rate (higher KD share while LR is at its maximum)**; larger
  students gain more; a bigger teacher is not always better (capacity gap); gains persisted at 500B tokens; online logits help
  but less than offline logits from a fully trained teacher.
- Distillation Scaling Laws (Busbridge et al., ICML 2025). REPORTED: distillation beats supervised training only if (i) total
  compute/tokens stay below a student-size-dependent threshold and (ii) the teacher already exists or serves several students;
  a single student with a teacher that must be trained is generally better trained supervised. Capacity gap = a gap in *learning
  capacity* (hypothesis space plus optimization), not just parameter ratio; student CE falls with teacher CE only until the gap
  bites. I did not read the threshold numbers (PDF text extracted, not tabulated here).
- Sparse Logit Sampling (Anshumann et al., ACL 2025). REPORTED: plain top-K truncation gives biased, poorly calibrated targets;
  random-sampling KD (importance sampled, unbiased) at <10% overhead over CE, students 300M-3B. At our vocab (8,192) the
  bias issue is smaller and dense is possible (see storage below).
- Small-student evidence. REPORTED: Baby Llama (58M student, 360M+705M teacher ensemble, 10M-word data) beat both teachers and the
  ensemble; BabyLlama-2 repeats this for 345M with limited data. These are the nearest evidence for our data-limited regime
  (~962M tokens, ~10x repetition), but they are BabyLM-scale, not ours. No source found on KD under heavy repetition at ~1B tokens.
- Cross-tokenizer KD matured: ALM (Minixhofer et al., arXiv 2503.20083 v4) in tokenkit. But tokenkit is primarily JAX, Python
  <=3.10, targets HF teachers/students; nothing here reads a custom PyTorch hybrid.
- Rephrasing: WRAP reports ~3x faster pretraining on C4; BeyondWeb (2025) reports up to 7.7x vs open web and finds rephraser returns
  flatten above ~3B parameters. REPORTED (both are vendor/author claims; the ratios are against much larger students than ours).

## Storage and compute at our vocab (HYPOTHESIS, arithmetic only)

- Dense fp16 teacher distribution: 8,192 x 2 B = 16 KB/token; 1B tokens = ~16 TB. Too big offline. Top-32 (idx 2 B + prob 2 B)
  = 128 B/token = ~128 GB per 1B tokens: feasible on the WRX80 NVMe. Online (teacher forward in the training loop) needs no
  storage.
- Teacher forward for a 400M-parameter teacher over 1B tokens is ~8e17 FLOPs ≈ 3-6 h on one 4090 at 40-70 TFLOP/s achieved.
- Training a 400M teacher on ~10B tokens (repeated data) is ~2.4e19 FLOPs ≈ 4-8 days on one 4090. That is the real cost, and by
  Busbridge's result it only pays off if the teacher is reused across students.

## Teacher options

| Option | Pros | Cons | Expected gain |
|---|---|---|---|
| (a) Own larger teacher, our tokenizer/corpus | Same tokenizer: exact logit KD, no alignment; reusable across all student arch variants (which we have many of) | Same 962M-token data ceiling; teacher is also data-limited; days of GPU | Peng-scale: ~1-2% avg for 1.9B/100B tokens (REPORTED); ours HYPOTHESIS: small but positive NLL gain, mostly from soft targets acting as regularization under 10x repetition |
| (b) Open model + ALM/tokenkit | Real knowledge outside our corpus | Cross-tokenizer; JAX stack; teacher-student gap huge at 10-80M, 128-token context; ledger already rejected bulk | Unknown at <=100M; HYPOTHESIS: below (a) per GPU-hour |
| (c) Teacher-rewritten text | Injects external knowledge, tokenizer-agnostic, already our adopted path | Needs generation throughput (3090 teacher allowed); style drift | WRAP/BeyondWeb scale claims REPORTED, not at our size |

Reuse existing assets first: if any already-trained checkpoint on our tokenizer is larger and clearly better than the student (check
the 650M-class run Fable's W4 note names, and the L231 base), it is a free teacher and (a) costs only forward passes.

## Open code

| Code | License | Maturity | Fit |
|---|---|---|---|
| TRL GKDTrainer (HF, v1.16 docs, now `trl.experimental.gkd`) | Apache-2.0 (TRL) | experimental namespace; wraps SFTTrainer; needs HF `PreTrainedModel`s + chat-ML data | Poor for our custom model; its on-policy `lmbda`/`beta` (JSD) semantics are worth copying for post-training |
| arcee-ai/DistillKit | Apache-2.0 | 1.1k stars, 42 commits, no releases; online + offline top-k logits, KL/JSD/TVD, hidden-state losses | HF-model oriented; copy its sparse-logit compression idea, not the trainer |
| thu-coai/MiniPLM | not verified (paper CC-BY only) | research code | Selection is data-only, tokenizer-free; reimplement difference sampling (a few lines) |
| bminixhofer/tokenkit | Apache-2.0 | 72 stars, 161 commits, JAX | Skip |

For `t64cs_hybrid.py` the practical route is ~30 lines: add a KD term next to the CE loss, KL(teacher || student) with teacher
probabilities supplied online or from a top-32 shard, α on a WSD schedule. No library needed.

## Architecture notes

- Looped blocks: REPORTED only a related result (LT2, 2026: KL summed over every loop iteration with a per-loop weight schedule when
  distilling a looped teacher). HYPOTHESIS: supervise intermediate loops with the same teacher at a small weight; test as an
  ablation, not the headline.
- MoE with prev-token routing: no source found. HYPOTHESIS: KD adds no routing-specific load-balance issue because routing is
  a deterministic function of the previous token; still watch expert utilization.
- Engram n-gram tables: no source. HYPOTHESIS: soft targets are less sharp, so table rows hit by rare n-grams get smoother
  gradients; KD may help the tables more than the dense core. Worth logging table-row update norms.
- INT4 QAT: self-distillation from the FP model is standard practice; cheap and tests the machinery with no new teacher.
  HYPOTHESIS: do this first as a free control for the KD plumbing.

## (b) Ranked experiments

**1. Self-distillation to INT4 QAT (plumbing and cheapest signal).**
Teacher: the FP checkpoint of the same architecture. Method: online KL + CE, α on WSD (high during the LR plateau, decaying to ~0.3 in the
cooldown), τ=1. Code: ~30 lines in `t64cs_hybrid.py`. Data: the continuation data already used. Compute: 1.3-1.5x of a normal QAT
run. Control: same QAT run with CE only, same seed and steps. Accept: held-out NLL improves by ≥0.02 and the new cloze
instrument does not drop; this checks the plumbing, not the large-teacher claim.

**2. Same-tokenizer logit KD from an existing or newly trained 3-8x larger teacher (Fable W4 test, tightened).**
Teacher: existing larger on-tokenizer checkpoint if one qualifies; otherwise train a ~300-400M dense model (4-8 days on a 4090,
reusable). Method: Peng recipe, offline top-32 shards (~128 GB/B tokens) or online if the teacher fits on the 3090; KL, τ=1, α WSD
schedule. Data: the standard mix, student at same token budget. Compute: student run + ~1.3x for teacher forward. Control: CE-only
at identical steps and an extra CE-only run at 1.3x steps (to rule out "just more compute"). Accept: dNLL ≤ -0.04 (Fable's bar),
at least 2 seeds, and the cloze metric moves in the same direction with its CI excluding zero. Reject if gain disappears at the
extra-compute control. Do not scale the teacher past ~8x the student before checking the capacity gap (Busbridge, Peng).

**3. Teacher-rewritten slice plus MiniPLM-style selection (extends the 10-17 plan).**
Teacher: the 3-8B instruct model on the 3090. Method: rewrite 5% of the corpus in grounded concise English (WRAP-style), score
documents with teacher vs small reference NLL and upsample high-difference documents (MiniPLM). Reused: existing rewrite
pipeline. Compute: teacher generation hours on the 3090, student unchanged. Control: same token budget of unrewritten, random
documents. Accept: dNLL on held-out *original-style* text does not worsen by more than 0.01, and cloze/factual probes improve.

## (c) What NOT to build

- Bulk cross-tokenizer logit KD (tokenkit/ALM/DSKD) from an open LLM: JAX stack, huge teacher-student gap at 10-80M, and nothing in the evidence reaches this size.
- A dense-logit offline store (16 TB per billion tokens).
- A new distillation framework or fork of TRL/DistillKit: our model is custom PyTorch; the loss is 30 lines.
- A teacher bigger than ~8x the student, or a teacher trained for a single student (Busbridge: supervised is generally better then).
- Hidden-state/attention-map matching: no support for it at this scale in the sources read, and it ties the teacher to our architecture.
- On-policy GKD/MiniLLM for pretraining; keep it for SFT/post-training only, where TRL's lmbda/beta semantics are the reference.

## Sources

| Source | URL | Version/date | License |
|---|---|---|---|
| Distillation Scaling Laws | https://arxiv.org/abs/2502.08606 | v2, 2025-07-25, ICML 2025 | arXiv |
| Pre-training Distillation for LLMs: design space | https://arxiv.org/abs/2410.16215 | 2024 | arXiv |
| Sparse Logit Sampling | https://arxiv.org/abs/2503.16870 | ACL 2025 | arXiv |
| MiniPLM | https://arxiv.org/abs/2410.17215 ; https://github.com/thu-coai/MiniPLM | v3, ICLR 2025 | paper CC BY 4.0; code not checked |
| ALM / tokenkit | https://arxiv.org/abs/2503.20083 ; https://github.com/bminixhofer/tokenkit | v4 | Apache-2.0 |
| DistillKit | https://github.com/arcee-ai/DistillKit | accessed 2026-10-19 | Apache-2.0 |
| TRL GKDTrainer | https://huggingface.co/docs/trl/gkd_trainer | TRL v1.16 docs | Apache-2.0 |
| GKD (Agarwal et al.) | https://arxiv.org/abs/2306.13649 | 2023 | arXiv |
| Baby Llama | https://arxiv.org/abs/2308.02019 | 2023 | arXiv |
| BabyLlama-2 | https://arxiv.org/abs/2409.17312 | 2024 | arXiv |
| WRAP | https://arxiv.org/abs/2401.16380 | 2024 | arXiv |
| BeyondWeb | https://arxiv.org/abs/2508.10975 | v2, 2025 | arXiv |
| LT2 (looped-model distillation) | https://arxiv.org/abs/2605.20670 | 2026 | arXiv |
| Gemma 2 report (not read; secondary only) | https://arxiv.org/abs/2408.00118 | 2024 | n/a |
