# Teacher-on-our-tokenizer workstream plan + 8K vs 16K protocol (2026-10-19 PDT, Sonnet medium)

Task for `t64-codesign`; brief: `2026-10-19_sonnet_task_teacher_transfer_workstream_v1.md`. No GPU, WRX80, console or paid-API use. Labels: REPORTED (read in a source), MEASURED-LOCAL (my CPU run this session; scripts in `/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/scripts/`), ANALYTIC (arithmetic), HYPOTHESIS (untested).
Limits: FineWeb-Edu sample is 3,800 train docs (18.1 MB) and 400 eval docs (1.92 MB) pulled from the HF datasets-server, plus 116 wikitext-103 test docs (88 KB). The Mac has no local copy of G1, so these are proxies. Paper bodies for ZeTT, ALM and Phan et al. were not read in full; only abstracts and the tokenkit README. I did not open ledger line 81.

## Verdict

1. **A "teacher on our tokenizer" is feasible and cheap to start.** MEASURED-LOCAL: 95.3% of our 8,192 tokens (7,803) are exact byte-level strings in Qwen3.5's 248K vocab (94.3% in Qwen3-4B, 95.2% in Olmo-3-7B, 95.4% in SmolLM3). Qwen3.5 ties input and output embeddings. Copying those rows gives a near-exact 8K embedding/head slice; only ~390 tokens need FVT-style init. This is much better than the generic "embedding heuristics are near chance" warning, because that warning concerns unrelated vocabularies.
2. **Whether quality is kept is unproven; this plan is the proof.** The expected loss comes mostly from non-canonical tokenization: the teacher has never seen text split our way (our tokenizer averages 3.89 B/token against Qwen's 4.56, a 17% longer sequence). I found no published result for 248K→8K. The closest are ALM Gemma2-2B→Qwen2 (~150K→150K, 58.0→55.1 average, REPORTED) and Phan et al. (arXiv 2512.14954), who report exact scoring when the student vocab is a subset of the teacher's.
3. **Run the transfer and the untouched-teacher cross-tokenizer KD as two arms** so the transfer's cost is visible.
4. **Do not move to 16K on current evidence** (Part B): +2% words/s at best, and it breaks the RDRAM fit.

## Part A.1 Candidate teachers (<= ~8B, permissive, license/params from HF API, 2026-10-19)

| Teacher | Params (total) | Vocab | Tied emb | License | Revision (sha) | Notes |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B-Base | ~0.9B | 248,320 | yes | Apache-2.0 | not pinned | 24 layers, d1024 |
| **Qwen3.5-2B-Base** | ~2.3B | 248,320 | yes | Apache-2.0 | not pinned (config read from instruct repo: d2048, 24 layers, 18 gated-DeltaNet + 6 full attention, MTP head) | Dense, Mar 2026 |
| Qwen3.5-4B-Base | 4.66B | 248,320 | yes | Apache-2.0 | instruct repo `851bf6e8…` | Same family |
| Qwen3.5-9B-Base | 9.7B | 248,320 | yes | Apache-2.0 | not pinned | Over the 8B cap; fp16 ~19 GB |
| Olmo-3-1025-7B | 7.30B | 100,278 | no | Apache-2.0 | `a81bae42…` | Plain transformer, d4096, 32 layers, fully open data/code |
| SmolLM3-3B | 3.08B | 128,256 | n/a | Apache-2.0 | `a07cc9a0…` | Sep 2025, older |
| Gemma-4-E4B | 8.0B (per-layer embeddings) | 262,144 | n/a | Apache-2.0 (HF tag) | `411aa17b…` | Non-byte-level tokenizer: only 30.7% of our strings match; skip |

Late-2026 coverage: searches found no verified Qwen4 or newer small dense release; Qwen3.5 (March 2026) remains the newest family I could confirm. REPORTED quality is from third-party blogs (e.g. Qwen3.5-9B MMLU-Pro 82.5, an instruct score), not model cards; not used for ranking. Base checkpoints exist for 0.8B/2B/4B/9B/35B-A3B (HF listing), which is what a KD teacher should be (calibrated LM, not a chat-tuned model).
Practical risk: Qwen3.5 uses gated-DeltaNet layers, which need `flash-linear-attention`/Triton kernels. WRX80 is Windows-native, where Triton is shaky, so first test is whether a 2B forward runs there (CPU step 0). Fallback: Olmo-3-7B (plain attention, runs anywhere) or run the teacher on the Mac Pro.

## Part A.2 Transfer methods

| Method | Open code | Reported evidence | Fit to our case |
|---|---|---|---|
| Subset-copy + FVT init | tokenkit FVT | init only | 95% of rows copied exactly; use as start for every arm |
| ALM chunk-likelihood matching (self-distillation into a new vocab, or teacher→student) | tokenkit (Apache-2.0, JAX, Python <=3.10, last news 2025-04, 161 commits); README points to a PyTorch notebook | NeurIPS 2025; Gemma2-2B→Qwen2 58.0→55.1; LoRA, 64x512 tokens x 20k steps (~655M tokens), 5-10 h on TPU (REPORTED) | Primary method; reimplement the loss in PyTorch (sibling survey reached the same conclusion) |
| ZeTT hypernetwork | training code not released per tokenkit README | NeurIPS 2024, near-original after <1B tokens | Not available; do not build |
| FOCUS / WECHSEL | not checked | embeddings-only heuristics; weak on decoders per ZeTT | Superseded by subset-copy here |
| BPE-recursive exact likelihood (Phan, Khisti, Ullrich) | code not checked | exact for subset vocab; Qwen2.5-1.5B memory -12%, tasks +4% (REPORTED) | Candidate zero-training scorer for the 95% subset; HYPOTHESIS that it handles our 5% remainder |
| Plain embedding re-init + continued pretraining | any | baseline | Control |

## Part A.3 Ranked shortlist (max 4), cost on our hardware

Throughput basis (ANALYTIC): 4090 about 45 TFLOP/s achieved bf16, 3090 about 30; transfer = 8N·D FLOPs (student fwd+bwd 6N plus frozen original-teacher fwd 2N, N = non-embedding params, D tokens). Real utilization with DeltaNet layers is unmeasured; treat hours as +/-2x.

| # | Teacher x method | Tokens | GPU-hours (4090-equiv) | Memory | Expected quality (HYPOTHESIS) |
|---|---|---|---|---|---|
| 1 | **Qwen3.5-0.8B-Base**, subset-copy init + ALM self-distill to 8K | 1B | ~30 (N~0.63B) | <16 GB, one 4090 | BPB +3-8% vs original. Cheap proof of concept and the gate for #2 |
| 2 | **Qwen3.5-2B-Base**, same | 500M | ~45 on one 4090; ~25 wall on 4090+4090 | LoRA r64 + trainable embeddings, ~20 GB per GPU | BPB +3-8%; most likely final teacher |
| 3 | Qwen3.5-2B-Base, **untouched**, direct ALM cross-tokenizer KD into the 8K student | n/a (inside pilot) | teacher fwd only: 2N x 555M teacher-tokens = ~7 | 6 GB bf16 | Control arm; no transfer loss, but alignment noise at chunk boundaries |
| 4 | **Qwen3.5-4B-Base** (or Olmo-3-7B if DeltaNet kernels fail) untouched, direct ALM KD | n/a | 4B: ~25 fwd on 650M student-token proxy (~35 on a 3090) | 4B bf16 ~9.3 GB | Capacity-gap probe: if no better than #3, stop scaling teachers (Busbridge/Peng: bigger is not always better) |

Transferring the 4B (~110 h) or 7B teachers is not worth running before #1/#2 pass the protocol.
Gap note (ANALYTIC): a 2B teacher is ~175x the student's 11.4M dense parameters; expect the capacity-gap effect in #4.

## Part A.4 Proof protocol and thresholds

All BPB = total NLL in bits / UTF-8 bytes, on identical byte strings; never per-token NLL. Windows: 1,024 bytes (full teacher use) and 128-student-token-equivalent windows (matches student context).
Sets: (a) `val_rescore_v1` text (seed 1996, n1024); (b) public held-out: FineWeb-Edu eval docs outside the tokenizer training ranges, wikitext-103 test, and the retro_eval fixtures stay out. Compute each with: original teacher on its own tokenizer, transferred teacher on 8K, the L255 student, and (reference) a tiny n-gram baseline.

| Check | Metric | Pass | Fail |
|---|---|---|---|
| BPB retention | transferred BPB / original BPB, both on (a) and (b) | <= 1.05 | > 1.10 (1.05-1.10: marginal, proceed only if the next row holds) |
| Teacher margin | transferred BPB / student BPB on (a) | <= 0.75 | > 0.90 (KD signal too weak regardless of retention) |
| Zero-shot tasks (HellaSwag, ARC-e/c, PIQA, WinoGrande, LAMBADA via lm-eval-harness, byte-normalised acc) | mean drop vs original | <= 3.0 points (ALM's reported cross-tokenizer loss was 2.9) | > 5 points |
| Byte-likelihood agreement | per-document BPB Pearson r transferred vs original; mean abs delta | r >= 0.98, delta <= 5% | r < 0.95 |
| KD usefulness | teacher top-32 mass in 8K vocab (mean over (a)); ECE on next-token top-1 | mass >= 0.95; ECE <= 0.03 | mass < 0.90 |
| Non-canonical drift (untransferred teacher fed 8K segmentation) | BPB ratio vs canonical | informational; if > 1.15 this is the main loss source, justify transfer | n/a |

Also report the teacher BPB on text *outside* G1/G2 to expose any leakage in either direction.

## Part A.5 KD pilot (after #1 or #2 passes)

- **Offline vs online.** Offline top-32 + tail mass at 8K: 650M tokens x 32 x 4 B (u16 idx + fp16 prob) = ~83 GB; top-64 ~166 GB (ANALYTIC), against F: 4.4 TB free. Dense fp16 would be ~10.6 TB: too big. Offline logits get re-used by every student variant (Peng et al.: offline from a fully trained teacher beats online). Sparse Logit Sampling (Anshumann et al.) warns top-K is biased; at 8K vocab the tail is small; store the tail mass and renormalise, and keep one ablation with sampled targets.
- **Recipe.** KL at tau=1; KD weight alpha on a WSD schedule alongside the LR (higher while LR is at max), per Peng et al. (REPORTED).
- **Arms** (same student, same 650M tokens, same seeds): L255 CE recipe (control); +KD from transferred teacher (#1/#2); +KD from untouched teacher via ALM (#3); sequence-level KD baseline from the existing verdict. Three seeds per arm or the existing L150 seed noise to get a CI.
- **Acceptance.** Val BPB beats control by more than the 95% CI; cloze instrument not worse; engram-touched-row fraction reported. Inside the CI = null. Also report the gain per extra GPU-hour so Busbridge's "teacher must be amortised" test is explicit.

## Staged run plan

| Stage | Where | Steps | Hours |
|---|---|---|---|
| 0 CPU | Mac | done here: bytes/token, subset overlap, merge nesting (below). Next: pin revisions + licenses; tokenize val/public sets for all tokenizers; build BPB harness; test 2B load/forward on WRX80 (Triton/fla on Windows?) | 0 GPU |
| 1 CPU | Mac | Phan-style exact scorer on the 95% subset against a 0.8B teacher on a few hundred docs (CPU/MPS) to size non-canonical drift | ~2 CPU h |
| 2 GPU | 4090 | baseline BPBs for original 0.8B/2B/4B (forward only, ~2 GPU h total on (a)+(b)) | ~2 |
| 3 GPU | 4090 | #1 transfer (0.8B) + protocol | ~30 + 1 |
| 4 GPU | 4090+4090 | #2 transfer (2B) in parallel with 3090 running #4 teacher forward | ~25 wall each |
| 5 GPU | 3090 | offline top-32 dump for passing teacher(s) | ~7-10 |
| 6 GPU | 4090 | KD pilot arms (student-run hours from the existing L255 proxy cost, not re-estimated here) | per ledger |

Mac Pro (large unified memory, Colibri) can hold 9B-class bf16 teachers for logit dumps if the MLX/PyTorch path supports DeltaNet; unverified.

## Part B: 8K vs 16K protocol

**Built compatibly.** MEASURED-LOCAL: with identical pre-tokenizer and corpus, training an 8,192 and a 16,384 byte-level BPE yields identical first 7,935 merges (`prefix_equal=True`), so a 16K tokenizer extending our 8K is just 8,192 more merges on the G1 mix; ids 0-8,191 stay identical, which lets the 16K student warm-start shared rows. Our tokenizer: BPE, byte-level (no byte fallback needed, all 256 bytes covered), no normalizer, ByteLevel pre-tokenizer with regex, `add_prefix_space` false, 8,192 vocab (`experiments/t64_quality/tokenizer.json`, trained by `experiments/t64_quality/tokenizer_data.py` on ~55% FineWeb-Edu / 35% TinyStories / 10% instruct turns).

**MEASURED-LOCAL, same FineWeb-Edu eval sample (400 docs; tokenizers trained on 3,800 separate docs):**

| Tokenizer | Vocab | B/token | wikitext B/token | Bigram eval-hit | Trigram eval-hit | Unique trigrams / train token |
|---|---|---|---|---|---|---|
| ours | 8,192 | 3.890 | 3.54 | 0.867 | 0.454 | 0.586 |
| same-sample 8K | 8,192 | 3.899 | 3.57 | 0.867 | 0.451 | 0.596 |
| same-sample 16K | 16,384 | 4.274 | 3.98 | 0.816 | 0.375 | 0.666 |
| same-sample 32K | 32,768 | 4.550 | 4.25 | 0.772 | 0.332 | 0.705 |
| Olmo-3 / SmolLM3 | 100K / 128K | 4.71 | 4.29-4.30 | 0.743 | 0.315 | 0.707 |
| Qwen3-4B | 151,665 | 4.611 | 4.08 | 0.753 | 0.341 | 0.679 |
| Qwen3.5 | 248,070 | 4.561 | 4.09 | 0.758 | 0.361 | 0.662 |
| Gemma-4 | 262,144 | 4.630 | 4.13 | 0.746 | 0.362 | 0.661 |

16K gives only +9.7% bytes/token (my earlier unmeasured guess was 10-20%). Hit rates come from an 18 MB sample, so absolute values are depressed; the ordering is the signal: Engram n-gram keys get sparser at 16K. A 128-token window covers ~498 B at 8K vs ~547 B at 16K (ANALYTIC from B/token). English averages 6.125 B per whitespace word in this sample.

**N64 cost (ANALYTIC; linear head scaling, d512, 34.4 ms measured at 8K; base 447.9 ms/token proxy from the budget sheet):**

| | 8K | 16K |
|---|---|---|
| Head ms/token | 34.4 (MEASURED-PHYS) | ~68.8 |
| ms/token total | 447.9 | ~482.3 |
| tok/s | 2.23 | 2.07 |
| words/s (x B/token / 6.125) | 1.42 | 1.45 (+2%) |
| INT4 head+tied embedding | ~2.1 MB | ~4.2 MB |
| RDRAM high-water | 6.5-6.6 MB | ~8.6 MB > 7.6 MB limit, does not fit as-is |

So 16K is a throughput wash and needs ~2 MB RDRAM freed or the head streamed; the input embedding would also have to be cart-resident and untied. 16K only wins if its BPB advantage is real and large.

**Training comparison.** Same G1 sample, same architecture (embedding/head size differs only), same optimizer and seeds; two budget arms: equal optimizer steps and equal bytes seen. Score only in BPB on identical val text (the val set must be re-tokenized per tokenizer, so `val_rescore_v1` needs a text-level form). Add Engram at equal deployed bytes, since 16K changes key sparsity. Decision rule: adopt 16K only if BPB improvement at the equal-bytes arm exceeds the 95% CI and exceeds the BPB the 8K would gain from spending the same extra ~35 ms on body compute (use the stage model, not the ledger guess). The teacher transfer must target the tokenizer we keep: do not start #2 transfer until the 8K-vs-16K decision is made, or build the 16K as a nested extension so the 8K-pass #1 teacher can be warm-started.

## Risks

- Non-canonical-tokenization drift could dominate the loss (Part A.4 informational row measures it before any training).
- DeltaNet kernels on Windows; tokenkit stack is JAX/Python <=3.10 (use a PyTorch reimplementation; extra work, not zero).
- Capacity gap: a 175x-larger teacher may help less than a 0.8B one.
- Qwen3.5 base-checkpoint revisions are unpinned; pin before any run.
- Proxy sample sizes in Part B are small; re-run bytes/token on 100 MB of G1 before deciding.

## What not to build

A new general tokenizer-transfer framework or hypernetwork (ZeTT code unavailable); our own teacher (owner decision); FOCUS/WECHSEL variants; a 32K+ tokenizer; transfers of 4B+ teachers before #1/#2 pass; dense fp16 logit dumps.

## Sources

| Item | URL | Date / version | License |
|---|---|---|---|
| tokenkit | https://github.com/bminixhofer/tokenkit | checked 2026-10-19; news to 2025-04-23 | Apache-2.0 |
| ALM | https://arxiv.org/abs/2503.20083 | v4, NeurIPS 2025 | arXiv |
| ZeTT | https://arxiv.org/abs/2405.07883 | NeurIPS 2024 | arXiv |
| Cross-tokenizer likelihood scoring | https://arxiv.org/abs/2512.14954 | v2 May 2026 | arXiv |
| Qwen3.5 family (base + instruct listing) | https://huggingface.co/api/models?author=Qwen&search=Qwen3.5 | 2026-10-19 | Apache-2.0 |
| Qwen3.5-4B | https://huggingface.co/api/models/Qwen/Qwen3.5-4B | sha 851bf6e8, 2026-03-02 | Apache-2.0 |
| Qwen3.5-2B config | https://huggingface.co/Qwen/Qwen3.5-2B | 2026-10-19 | Apache-2.0 (family) |
| Olmo-3-1025-7B | https://huggingface.co/allenai/Olmo-3-1025-7B | sha a81bae42, 2026-04-21 | Apache-2.0 |
| SmolLM3-3B | https://huggingface.co/HuggingFaceTB/SmolLM3-3B | sha a07cc9a0, 2025-09-10 | Apache-2.0 |
| Gemma-4-E4B | https://huggingface.co/google/gemma-4-E4B | sha 411aa17b, 2026-07-15 | Apache-2.0 (tag) |
| Distillation survey, Peng 2024, Busbridge 2025, Anshumann 2025 | `2026-10-19_distillation_upstream_survey_v1.md` | secondary | n/a |
| Tokenizer-transfer survey | `2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md` | same day | n/a |
| N64 budget sheet | `2026-10-19_n64_resource_budget_sheet_v1.md` | same day | n/a |
| Eval data | HF datasets-server: HuggingFaceFW/fineweb-edu sample-10BT, Salesforce/wikitext 103-raw | 2026-10-19 | ODC-By / CC-BY-SA |
